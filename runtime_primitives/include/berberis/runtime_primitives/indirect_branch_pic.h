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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_INDIRECT_BRANCH_PIC_H_
#define BERBERIS_RUNTIME_PRIMITIVES_INDIRECT_BRANCH_PIC_H_

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/host_code.h"

namespace berberis {

// W^X-compliant, thread-safe, seqlock-protected 2-entry polymorphic inline
// cache (PIC) table for indirect branches (BR Xn / BLR Xn).
//
// Mutable target pairs live exclusively in this RW data table — PROT_EXEC
// translated code pages are never modified in place. JIT code reads a site
// lock-free using the per-site seqlock `seq` (even = stable, odd = updating)
// and falls back to `berberis_ResolveIndirectPicMiss` on miss or contention.
struct alignas(64) IndirectBranchPicSite {
  std::atomic<uint64_t> seq{0};          // offset 0
  std::atomic<uint64_t> guest_pc_0{0};   // offset 8
  std::atomic<uint64_t> host_addr_0{0};  // offset 16
  std::atomic<uint64_t> guest_pc_1{0};   // offset 24
  std::atomic<uint64_t> host_addr_1{0};  // offset 32
  uint64_t padding[3]{0, 0, 0};          // pad to 64-byte cacheline
};

static_assert(sizeof(IndirectBranchPicSite) == 64);
static_assert(offsetof(IndirectBranchPicSite, seq) == 0);
static_assert(offsetof(IndirectBranchPicSite, guest_pc_0) == 8);
static_assert(offsetof(IndirectBranchPicSite, host_addr_0) == 16);
static_assert(offsetof(IndirectBranchPicSite, guest_pc_1) == 24);
static_assert(offsetof(IndirectBranchPicSite, host_addr_1) == 32);

class IndirectBranchPicTable {
 public:
  static constexpr uint32_t kNumSites = 4096;
  static constexpr uint32_t kSiteMask = kNumSites - 1;
  static constexpr uint32_t kNumLockStripes = 64;

  struct Stats {
    uint64_t misses = 0;
    uint64_t updates = 0;
    uint64_t invalidations = 0;
  };

  struct SiteSnapshot {
    uint64_t guest_pc_0 = 0;
    uint64_t host_addr_0 = 0;
    uint64_t guest_pc_1 = 0;
    uint64_t host_addr_1 = 0;
  };

  static IndirectBranchPicTable* GetInstance();

  static constexpr uint32_t SiteIndexForGuestPc(GuestAddr site_pc) {
    return static_cast<uint32_t>((static_cast<uint64_t>(site_pc) >> 2) * 2654435761u) & kSiteMask;
  }

  IndirectBranchPicSite* sites_ptr() { return sites_.data(); }
  const IndirectBranchPicSite* sites_ptr() const { return sites_.data(); }

  // Resolves `target_pc` via TranslationCache, updates/rotates the 2-entry
  // PIC site when the resolved entry is cacheable translated code, and returns
  // the HostCodeAddr to jump to.
  HostCodeAddr ResolveMiss(GuestAddr target_pc, uint32_t pic_index);

  // Clears any cached PIC entries whose guest target lies in [start, end).
  void InvalidateGuestRange(GuestAddr start, GuestAddr end);

  // Clears all PIC sites and resets statistics (for unit tests).
  void ResetForTesting();

  [[nodiscard]] Stats GetStats() const;
  [[nodiscard]] SiteSnapshot InspectSite(uint32_t pic_index) const;

 private:
  IndirectBranchPicTable() = default;

  alignas(64) std::array<IndirectBranchPicSite, kNumSites> sites_{};
  std::array<std::mutex, kNumLockStripes> stripe_mutexes_{};
  std::atomic<bool> has_entries_{false};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> updates_{0};
  std::atomic<uint64_t> invalidations_{0};
};

// Global SMC invalidation epoch for per-thread shadow BL/RET stacks.
uint64_t GetShadowReturnEpoch();
void BumpShadowReturnEpoch();
void SyncShadowReturnStack(ThreadState* state);

extern "C" HostCodeAddr berberis_ResolveIndirectPicMiss(GuestAddr target_pc, uint32_t pic_index);

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_INDIRECT_BRANCH_PIC_H_
