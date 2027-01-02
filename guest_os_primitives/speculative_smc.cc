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

#include "berberis/guest_os_primitives/speculative_smc.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "berberis/base/bit_util.h"
#include "berberis/base/config.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/tracing.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis {

namespace {

thread_local ThreadState* g_pending_deopt_state = nullptr;
thread_local GuestAddr g_pending_deopt_page = 0;

alignas(64) std::atomic<GuestAddr> g_protected_pages_storage[SpeculativeSmcTracker::kProtectedTableSize];
alignas(64) std::atomic<GuestAddr> g_pending_invalidations_storage[SpeculativeSmcTracker::kPendingRingSize];

bool ParseEnvEnabled() {
  const char* env = std::getenv("NANDINA_SPECULATIVE_SMC");
  if (!env || env[0] == '\0') {
    return true;
  }
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
           std::strcmp(env, "off") == 0);
}

}  // namespace

SpeculativeSmcTracker* SpeculativeSmcTracker::GetInstance() {
  static auto* g_instance = NewForever<SpeculativeSmcTracker>();
  return g_instance;
}

SpeculativeSmcTracker::SpeculativeSmcTracker()
    : protected_pages_(g_protected_pages_storage),
      pending_invalidations_(g_pending_invalidations_storage) {
  enabled_.store(ParseEnvEnabled(), std::memory_order_relaxed);
  for (size_t i = 0; i < kProtectedTableSize; ++i) {
    protected_pages_[i].store(kEmptySlot, std::memory_order_relaxed);
  }
  for (size_t i = 0; i < kPendingRingSize; ++i) {
    pending_invalidations_[i].store(0, std::memory_order_relaxed);
  }
}

size_t SpeculativeSmcTracker::PageSize() noexcept {
  static const size_t kPageSize = []() -> size_t {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<size_t>(ps) : config::kGuestPageSize;
  }();
  return kPageSize;
}

GuestAddr SpeculativeSmcTracker::AlignPageDown(GuestAddr addr) noexcept {
  const size_t ps = PageSize();
  return addr & ~(static_cast<GuestAddr>(ps) - 1u);
}

size_t SpeculativeSmcTracker::HashPage(GuestAddr page) noexcept {
  uint64_t x = static_cast<uint64_t>(page) >> 12;
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return static_cast<size_t>(x) & (kProtectedTableSize - 1u);
}

bool SpeculativeSmcTracker::ProbeHostPageWritable(GuestAddr page) {
  int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }
  char buf[4096];
  std::string carry;
  bool writable = false;
  bool found = false;
  while (!found) {
    ssize_t n = read(fd, buf, sizeof(buf));
    if (n <= 0) {
      break;
    }
    carry.append(buf, static_cast<size_t>(n));
    size_t pos = 0;
    while (true) {
      size_t nl = carry.find('\n', pos);
      if (nl == std::string::npos) {
        carry.erase(0, pos);
        break;
      }
      // Line format: "start-end rwxp ..."
      const char* line = carry.c_str() + pos;
      char* dash = nullptr;
      uint64_t start = std::strtoull(line, &dash, 16);
      if (dash && *dash == '-') {
        char* sp = nullptr;
        uint64_t end = std::strtoull(dash + 1, &sp, 16);
        if (sp && *sp == ' ' && page >= start && page < end) {
          const char* perms = sp + 1;
          writable = (perms[0] != '\0' && perms[1] == 'w');
          found = true;
          break;
        }
      }
      pos = nl + 1;
    }
  }
  close(fd);
  return writable;
}

bool SpeculativeSmcTracker::InsertProtectedPage(GuestAddr page) noexcept {
  if (page < PageSize()) {
    return false;
  }
  const size_t start_idx = HashPage(page);
  size_t first_tombstone = kProtectedTableSize;
  for (size_t probe = 0; probe < kProtectedTableSize; ++probe) {
    const size_t idx = (start_idx + probe) & (kProtectedTableSize - 1u);
    GuestAddr cur = protected_pages_[idx].load(std::memory_order_acquire);
    if (cur == page) {
      return false;  // Already tracked.
    }
    if (cur == kTombstoneSlot && first_tombstone == kProtectedTableSize) {
      first_tombstone = idx;
      continue;
    }
    if (cur == kEmptySlot) {
      const size_t target_idx =
          (first_tombstone != kProtectedTableSize) ? first_tombstone : idx;
      GuestAddr expected = (first_tombstone != kProtectedTableSize) ? kTombstoneSlot : kEmptySlot;
      if (protected_pages_[target_idx].compare_exchange_strong(
              expected, page, std::memory_order_acq_rel, std::memory_order_acquire)) {
        protected_page_count_.fetch_add(1, std::memory_order_relaxed);
        return true;
      }
      // Race: restart probe from current slot.
      --probe;
    }
  }
  return false;
}

bool SpeculativeSmcTracker::RemoveProtectedPage(GuestAddr page) noexcept {
  if (page < PageSize()) {
    return false;
  }
  const size_t start_idx = HashPage(page);
  for (size_t probe = 0; probe < kProtectedTableSize; ++probe) {
    const size_t idx = (start_idx + probe) & (kProtectedTableSize - 1u);
    GuestAddr cur = protected_pages_[idx].load(std::memory_order_acquire);
    if (cur == kEmptySlot) {
      return false;
    }
    if (cur == page) {
      if (protected_pages_[idx].compare_exchange_strong(
              cur, kTombstoneSlot, std::memory_order_acq_rel, std::memory_order_acquire)) {
        protected_page_count_.fetch_sub(1, std::memory_order_relaxed);
        return true;
      }
      return false;
    }
  }
  return false;
}

bool SpeculativeSmcTracker::IsPageProtected(GuestAddr addr) const noexcept {
  const GuestAddr page = AlignPageDown(addr);
  if (page < PageSize()) {
    return false;
  }
  const size_t start_idx = HashPage(page);
  for (size_t probe = 0; probe < kProtectedTableSize; ++probe) {
    const size_t idx = (start_idx + probe) & (kProtectedTableSize - 1u);
    GuestAddr cur = protected_pages_[idx].load(std::memory_order_acquire);
    if (cur == kEmptySlot) {
      return false;
    }
    if (cur == page) {
      return true;
    }
  }
  return false;
}

void SpeculativeSmcTracker::OnGuestMmap(GuestAddr addr, size_t len, int guest_prot) {
  if (len == 0 || !IsEnabled()) {
    return;
  }
  const bool has_protected = (protected_page_count_.load(std::memory_order_relaxed) != 0);
  const bool is_exec = (guest_prot & PROT_EXEC) != 0;
  // Fast path: non-executable data/stack/heap mappings do not need eager
  // per-page hashtable tracking. If a guest ever translates from a writable
  // non-PROT_EXEC mapping, ProtectTranslatedRange lazily probes /proc/self/maps.
  if (!has_protected && !is_exec &&
      tracked_page_count_.load(std::memory_order_relaxed) == 0) {
    return;
  }
  const size_t ps = PageSize();
  const GuestAddr start = AlignPageDown(addr);
  const GuestAddr end = AlignUp(addr + len, ps);
  std::lock_guard<std::mutex> lock(meta_mutex_);
  for (GuestAddr p = start; p < end; p += ps) {
    if (has_protected) {
      RemoveProtectedPage(p);
    }
    if (is_exec) {
      if (guest_prot & PROT_WRITE) {
        guest_writable_pages_.insert(p);
        guest_readonly_pages_.erase(p);
      } else {
        guest_writable_pages_.erase(p);
        guest_readonly_pages_.insert(p);
      }
    } else if (tracked_page_count_.load(std::memory_order_relaxed) != 0) {
      // If a previously tracked page is remapped without PROT_EXEC, drop it.
      guest_writable_pages_.erase(p);
      guest_readonly_pages_.erase(p);
    }
  }
  tracked_page_count_.store(
      static_cast<uint64_t>(guest_writable_pages_.size() + guest_readonly_pages_.size()),
      std::memory_order_relaxed);
}

void SpeculativeSmcTracker::OnGuestMprotect(GuestAddr addr, size_t len, int guest_prot) {
  if (len == 0 || !IsEnabled()) {
    return;
  }
  const bool has_protected = (protected_page_count_.load(std::memory_order_relaxed) != 0);
  const bool is_exec = (guest_prot & PROT_EXEC) != 0;
  if (!has_protected && !is_exec &&
      tracked_page_count_.load(std::memory_order_relaxed) == 0) {
    return;
  }
  const size_t ps = PageSize();
  const GuestAddr start = AlignPageDown(addr);
  const GuestAddr end = AlignUp(addr + len, ps);
  std::lock_guard<std::mutex> lock(meta_mutex_);
  for (GuestAddr p = start; p < end; p += ps) {
    if (has_protected) {
      RemoveProtectedPage(p);
    }
    const bool already_tracked =
        (guest_writable_pages_.count(p) != 0) || (guest_readonly_pages_.count(p) != 0);
    if (!is_exec && !already_tracked) {
      continue;
    }
    if (guest_prot & PROT_WRITE) {
      guest_writable_pages_.insert(p);
      guest_readonly_pages_.erase(p);
    } else {
      guest_writable_pages_.erase(p);
      guest_readonly_pages_.insert(p);
    }
  }
  tracked_page_count_.store(
      static_cast<uint64_t>(guest_writable_pages_.size() + guest_readonly_pages_.size()),
      std::memory_order_relaxed);
}

void SpeculativeSmcTracker::OnGuestMunmap(GuestAddr addr, size_t len) {
  if (len == 0) {
    return;
  }
  const bool has_protected = (protected_page_count_.load(std::memory_order_relaxed) != 0);
  if (!has_protected && tracked_page_count_.load(std::memory_order_relaxed) == 0) {
    return;
  }
  const size_t ps = PageSize();
  const GuestAddr start = AlignPageDown(addr);
  const GuestAddr end = AlignUp(addr + len, ps);
  std::lock_guard<std::mutex> lock(meta_mutex_);
  for (GuestAddr p = start; p < end; p += ps) {
    if (has_protected) {
      RemoveProtectedPage(p);
    }
    guest_writable_pages_.erase(p);
    guest_readonly_pages_.erase(p);
  }
  tracked_page_count_.store(
      static_cast<uint64_t>(guest_writable_pages_.size() + guest_readonly_pages_.size()),
      std::memory_order_relaxed);
}

void SpeculativeSmcTracker::OnGuestMremap(GuestAddr old_addr,
                                          size_t old_len,
                                          GuestAddr new_addr,
                                          size_t new_len) {
  OnGuestMunmap(old_addr, old_len);
  // New pages will be lazily probed on first translation.
  OnGuestMunmap(new_addr, new_len);
}

void SpeculativeSmcTracker::ProtectTranslatedRange(GuestAddr start, GuestAddr end) {
  if (!IsEnabled() || end <= start) {
    return;
  }
  const size_t ps = PageSize();
  const GuestAddr first_page = AlignPageDown(start);
  const GuestAddr last_page = AlignUp(end, ps);
  for (GuestAddr page = first_page; page < last_page; page += ps) {
    if (IsPageProtected(page)) {
      continue;
    }
    bool should_protect = false;
    {
      std::lock_guard<std::mutex> lock(meta_mutex_);
      if (guest_writable_pages_.count(page) != 0) {
        should_protect = true;
      } else if (guest_readonly_pages_.count(page) == 0) {
        // First time seeing a page not allocated through MmapForGuest (e.g., raw mmap in tests).
        if (ProbeHostPageWritable(page)) {
          guest_writable_pages_.insert(page);
          should_protect = true;
        } else {
          guest_readonly_pages_.insert(page);
        }
        tracked_page_count_.store(
            static_cast<uint64_t>(guest_writable_pages_.size() + guest_readonly_pages_.size()),
            std::memory_order_relaxed);
      }
    }
    if (!should_protect) {
      continue;
    }
    // Insert into the lock-free signal table BEFORE mprotect(PROT_READ) so a
    // concurrent store on another thread can never fault before the entry is visible.
    if (InsertProtectedPage(page)) {
      if (mprotect(ToHostAddr<void>(page), ps, PROT_READ) != 0) {
        RemoveProtectedPage(page);
      } else {
        TRACE("SpeculativeSmcTracker: write-protected translated guest page 0x%zx",
              static_cast<size_t>(page));
      }
    }
  }
}

bool SpeculativeSmcTracker::TryHandleSmcWriteFaultInSignal(GuestAddr fault_addr,
                                                           GuestAddr* out_fault_page) noexcept {
  const GuestAddr page = AlignPageDown(fault_addr);
  if (!IsPageProtected(page)) {
    return false;
  }
  // Restore host write permissions BEFORE removing from `protected_pages_` so
  // `ProtectTranslatedRange` cannot race to re-protect the page mid-fault.
  const size_t ps = PageSize();
  (void)mprotect(ToHostAddr<void>(page), ps, PROT_READ | PROT_WRITE);
  (void)RemoveProtectedPage(page);
  smc_write_faults_.fetch_add(1, std::memory_order_relaxed);
  if (out_fault_page) {
    *out_fault_page = page;
  }
  return true;
}

void SpeculativeSmcTracker::RecordPendingThreadDeopt(ThreadState* state,
                                                     GuestAddr fault_page) noexcept {
  g_pending_deopt_state = state;
  g_pending_deopt_page = fault_page;
  GetInstance()->pending_deopt_count_.fetch_add(1, std::memory_order_release);
}

bool SpeculativeSmcTracker::ConsumePendingThreadDeopt(ThreadState* state,
                                                      GuestAddr* out_fault_page) noexcept {
  if (GetInstance()->pending_deopt_count_.load(std::memory_order_relaxed) == 0) {
    return false;
  }
  if (g_pending_deopt_page == 0 || g_pending_deopt_state != state) {
    return false;
  }
  if (out_fault_page) {
    *out_fault_page = g_pending_deopt_page;
  }
  g_pending_deopt_state = nullptr;
  g_pending_deopt_page = 0;
  GetInstance()->pending_deopt_count_.fetch_sub(1, std::memory_order_release);
  return true;
}

void SpeculativeSmcTracker::RecordGlobalPendingInvalidation(GuestAddr fault_page) noexcept {
  const uint32_t idx =
      pending_write_idx_.fetch_add(1, std::memory_order_acq_rel) & (kPendingRingSize - 1u);
  pending_invalidations_[idx].store(fault_page, std::memory_order_release);
}

void SpeculativeSmcTracker::DrainGlobalPendingInvalidations() {
  const size_t ps = PageSize();
  while (true) {
    uint32_t r = pending_read_idx_.load(std::memory_order_acquire);
    const uint32_t w = pending_write_idx_.load(std::memory_order_acquire);
    if (r == w) {
      break;
    }
    const uint32_t slot = r & (kPendingRingSize - 1u);
    const GuestAddr page = pending_invalidations_[slot].exchange(0, std::memory_order_acq_rel);
    pending_read_idx_.compare_exchange_strong(
        r, r + 1, std::memory_order_acq_rel, std::memory_order_relaxed);
    if (page != 0) {
      InvalidateGuestRange(page, page + ps);
    }
  }
}

}  // namespace berberis
