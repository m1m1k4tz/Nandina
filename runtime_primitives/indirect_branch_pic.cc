/*
 * Copyright (C) 2026 Project Nandina
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "berberis/runtime_primitives/indirect_branch_pic.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>

#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

namespace {

std::atomic<uint64_t> g_shadow_return_epoch{0};

bool IsCacheableTranslatedHostCode(HostCodeAddr host_code) {
  if (host_code == kNullHostCodeAddr) {
    return false;
  }
  return host_code != kEntryNotTranslated && host_code != kEntryTranslating &&
         host_code != kEntryInvalidating && host_code != kEntryNoExec &&
         host_code != kEntryInterpret && host_code != kEntryStop &&
         host_code != kEntryExitGeneratedCode && host_code != kEntryWrapping;
}

}  // namespace

IndirectBranchPicTable* IndirectBranchPicTable::GetInstance() {
  static IndirectBranchPicTable* instance = new IndirectBranchPicTable();
  return instance;
}

HostCodeAddr IndirectBranchPicTable::ResolveMiss(GuestAddr target_pc, uint32_t pic_index) {
  misses_.fetch_add(1, std::memory_order_relaxed);

  if ((target_pc & GuestAddr{0xffff'0000'0000'0000ULL}) != 0) {
    return kEntryNoExec;
  }

  HostCodeAddr host_code =
      TranslationCache::GetInstance()->GetHostCodePtr(target_pc)->load(std::memory_order_acquire);

  if (!IsCacheableTranslatedHostCode(host_code)) {
    return host_code;
  }

  const uint32_t idx = pic_index & kSiteMask;
  IndirectBranchPicSite& site = sites_[idx];
  std::lock_guard<std::mutex> lock(stripe_mutexes_[idx & (kNumLockStripes - 1)]);

  const uint64_t old_g0 = site.guest_pc_0.load(std::memory_order_relaxed);
  const uint64_t old_h0 = site.host_addr_0.load(std::memory_order_relaxed);
  const uint64_t old_g1 = site.guest_pc_1.load(std::memory_order_relaxed);
  const uint64_t target_u64 = static_cast<uint64_t>(target_pc);
  const uint64_t host_u64 = static_cast<uint64_t>(host_code);

  const uint64_t s = site.seq.load(std::memory_order_relaxed);
  site.seq.store(s + 1, std::memory_order_release);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  if (old_g0 == target_u64) {
    site.host_addr_0.store(host_u64, std::memory_order_relaxed);
  } else if (old_g1 == target_u64) {
    // Promote slot 1 -> slot 0, demote slot 0 -> slot 1.
    site.guest_pc_1.store(old_g0, std::memory_order_relaxed);
    site.host_addr_1.store(old_h0, std::memory_order_relaxed);
    site.guest_pc_0.store(target_u64, std::memory_order_relaxed);
    site.host_addr_0.store(host_u64, std::memory_order_relaxed);
  } else {
    // Rotate slot 0 -> slot 1 and install new target in slot 0.
    site.guest_pc_1.store(old_g0, std::memory_order_relaxed);
    site.host_addr_1.store(old_h0, std::memory_order_relaxed);
    site.guest_pc_0.store(target_u64, std::memory_order_relaxed);
    site.host_addr_0.store(host_u64, std::memory_order_relaxed);
  }

  std::atomic_thread_fence(std::memory_order_seq_cst);
  site.seq.store(s + 2, std::memory_order_release);

  has_entries_.store(true, std::memory_order_release);
  updates_.fetch_add(1, std::memory_order_relaxed);
  return host_code;
}

void IndirectBranchPicTable::InvalidateGuestRange(GuestAddr start, GuestAddr end) {
  if (start >= end || !has_entries_.load(std::memory_order_acquire)) {
    return;
  }

  const uint64_t start_u64 = static_cast<uint64_t>(start);
  const uint64_t end_u64 = static_cast<uint64_t>(end);
  uint64_t cleared = 0;

  for (uint32_t stripe = 0; stripe < kNumLockStripes; ++stripe) {
    std::lock_guard<std::mutex> lock(stripe_mutexes_[stripe]);
    for (uint32_t idx = stripe; idx < kNumSites; idx += kNumLockStripes) {
      IndirectBranchPicSite& site = sites_[idx];
      const uint64_t g0 = site.guest_pc_0.load(std::memory_order_relaxed);
      const uint64_t g1 = site.guest_pc_1.load(std::memory_order_relaxed);
      const bool hit0 = (g0 != 0 && g0 >= start_u64 && g0 < end_u64);
      const bool hit1 = (g1 != 0 && g1 >= start_u64 && g1 < end_u64);
      if (!hit0 && !hit1) {
        continue;
      }

      const uint64_t s = site.seq.load(std::memory_order_relaxed);
      site.seq.store(s + 1, std::memory_order_release);
      std::atomic_thread_fence(std::memory_order_seq_cst);

      if (hit0) {
        site.guest_pc_0.store(0, std::memory_order_relaxed);
        site.host_addr_0.store(0, std::memory_order_relaxed);
        ++cleared;
      }
      if (hit1) {
        site.guest_pc_1.store(0, std::memory_order_relaxed);
        site.host_addr_1.store(0, std::memory_order_relaxed);
        ++cleared;
      }

      std::atomic_thread_fence(std::memory_order_seq_cst);
      site.seq.store(s + 2, std::memory_order_release);
    }
  }

  if (cleared > 0) {
    invalidations_.fetch_add(cleared, std::memory_order_relaxed);
  }
}

void IndirectBranchPicTable::ResetForTesting() {
  for (uint32_t stripe = 0; stripe < kNumLockStripes; ++stripe) {
    std::lock_guard<std::mutex> lock(stripe_mutexes_[stripe]);
    for (uint32_t idx = stripe; idx < kNumSites; idx += kNumLockStripes) {
      IndirectBranchPicSite& site = sites_[idx];
      const uint64_t s = site.seq.load(std::memory_order_relaxed);
      site.seq.store(s + 1, std::memory_order_release);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      site.guest_pc_0.store(0, std::memory_order_relaxed);
      site.host_addr_0.store(0, std::memory_order_relaxed);
      site.guest_pc_1.store(0, std::memory_order_relaxed);
      site.host_addr_1.store(0, std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      site.seq.store(s + 2, std::memory_order_release);
    }
  }
  has_entries_.store(false, std::memory_order_release);
  misses_.store(0, std::memory_order_relaxed);
  updates_.store(0, std::memory_order_relaxed);
  invalidations_.store(0, std::memory_order_relaxed);
}

IndirectBranchPicTable::Stats IndirectBranchPicTable::GetStats() const {
  return Stats{
      .misses = misses_.load(std::memory_order_relaxed),
      .updates = updates_.load(std::memory_order_relaxed),
      .invalidations = invalidations_.load(std::memory_order_relaxed),
  };
}

IndirectBranchPicTable::SiteSnapshot IndirectBranchPicTable::InspectSite(uint32_t pic_index) const {
  const uint32_t idx = pic_index & kSiteMask;
  const IndirectBranchPicSite& site = sites_[idx];
  return SiteSnapshot{
      .guest_pc_0 = site.guest_pc_0.load(std::memory_order_acquire),
      .host_addr_0 = site.host_addr_0.load(std::memory_order_acquire),
      .guest_pc_1 = site.guest_pc_1.load(std::memory_order_acquire),
      .host_addr_1 = site.host_addr_1.load(std::memory_order_acquire),
  };
}

uint64_t GetShadowReturnEpoch() {
  return g_shadow_return_epoch.load(std::memory_order_acquire);
}

void BumpShadowReturnEpoch() {
  g_shadow_return_epoch.fetch_add(1, std::memory_order_acq_rel);
}

void SyncShadowReturnStack(ThreadState* state) {
#if defined(__riscv) && (__riscv_xlen == 64) && defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
  if (!state) {
    return;
  }
  const uint64_t epoch = g_shadow_return_epoch.load(std::memory_order_acquire);
  if (state->shadow_ret_epoch != epoch) {
    state->shadow_ret_top = 0;
    std::memset(state->shadow_ret_stack, 0, sizeof(state->shadow_ret_stack));
    state->shadow_ret_epoch = epoch;
  }
#else
  (void)state;
#endif
}

extern "C" __attribute__((used, __visibility__("hidden"))) HostCodeAddr
berberis_ResolveIndirectPicMiss(GuestAddr target_pc, uint32_t pic_index) {
  return IndirectBranchPicTable::GetInstance()->ResolveMiss(target_pc, pic_index);
}

}  // namespace berberis
