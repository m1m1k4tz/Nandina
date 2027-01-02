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

#ifndef BERBERIS_GUEST_OS_PRIMITIVES_SPECULATIVE_SMC_H_
#define BERBERIS_GUEST_OS_PRIMITIVES_SPECULATIVE_SMC_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_set>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {

struct ThreadState;

// Signal-driven speculative self-modifying code (SMC) guard for RV64 host.
//
// Translated guest code pages that are logically guest-writable (e.g. RWX JIT
// buffers) are write-protected on the host via `mprotect(..., PROT_READ)`.
// Translated RV64 blocks therefore emit zero inline SMC checks on stores.
//
// If a guest store later writes to a protected guest code page:
//   1. The SIGSEGV/SIGBUS handler checks the lock-free, async-signal-safe
//      `protected_pages_` hash table via `TryHandleSmcWriteFaultInSignal`.
//   2. On hit, the signal handler atomically removes the page from the table,
//      restores host `PROT_READ | PROT_WRITE`, reconstructs exact AArch64
//      `NZCV` + GPR state via the block's recovery stub, and records a pending
//      deopt for `ExecuteGuest`.
//   3. Outside signal context, `ExecuteGuest` steps the faulting guest store
//      instruction once via the Tier-0 interpreter and invalidates all affected
//      translated blocks, PIC entries, disk cache entries, and shadow return
//      stack entries on that page.
class SpeculativeSmcTracker {
 public:
  static constexpr size_t kProtectedTableSize = 8192;  // Power of two.
  static constexpr size_t kPendingRingSize = 256;      // Power of two.

  [[nodiscard]] static SpeculativeSmcTracker* GetInstance();

  SpeculativeSmcTracker();
  SpeculativeSmcTracker(const SpeculativeSmcTracker&) = delete;
  SpeculativeSmcTracker& operator=(const SpeculativeSmcTracker&) = delete;

  [[nodiscard]] bool IsEnabled() const { return enabled_.load(std::memory_order_acquire); }
  void SetEnabledForTesting(bool enabled) { enabled_.store(enabled, std::memory_order_release); }

  // Guest mmap/mprotect/munmap/mremap notifications so we distinguish genuine
  // guest-writable JIT pages from truly read-only (.text) pages.
  void OnGuestMmap(GuestAddr addr, size_t len, int guest_prot);
  void OnGuestMprotect(GuestAddr addr, size_t len, int guest_prot);
  void OnGuestMunmap(GuestAddr addr, size_t len);
  void OnGuestMremap(GuestAddr old_addr, size_t old_len, GuestAddr new_addr, size_t new_len);

  // Protects any guest-writable pages intersecting `[start, end)` as host
  // `PROT_READ` after their code has been translated.
  void ProtectTranslatedRange(GuestAddr start, GuestAddr end);

  // Async-signal-safe, lock-free handler invoked from SIGSEGV/SIGBUS.
  // Returns true iff `fault_addr` lies on a speculatively write-protected
  // translated guest code page (in which case host `PROT_READ | PROT_WRITE`
  // has been restored and `*out_fault_page` is set to the page base).
  bool TryHandleSmcWriteFaultInSignal(GuestAddr fault_addr, GuestAddr* out_fault_page) noexcept;

  // Per-thread pending deopt handoff between signal handler and ExecuteGuest.
  static void RecordPendingThreadDeopt(ThreadState* state, GuestAddr fault_page) noexcept;
  static bool ConsumePendingThreadDeopt(ThreadState* state, GuestAddr* out_fault_page) noexcept;

  // Lock-free global invalidation queue for SMC write faults that occurred
  // outside generated code (e.g., interpreter FaultyStore or host writes).
  void RecordGlobalPendingInvalidation(GuestAddr fault_page) noexcept;
  void DrainGlobalPendingInvalidations();

  // Diagnostics & test inspection.
  [[nodiscard]] bool IsPageProtected(GuestAddr addr) const noexcept;
  [[nodiscard]] uint64_t GetSmcWriteFaultCount() const noexcept {
    return smc_write_faults_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] uint64_t GetProtectedPageCount() const noexcept {
    return protected_page_count_.load(std::memory_order_relaxed);
  }
  void ResetStatsForTesting() { smc_write_faults_.store(0, std::memory_order_relaxed); }

 private:
  static constexpr GuestAddr kEmptySlot = 0;
  static constexpr GuestAddr kTombstoneSlot = 1;

  [[nodiscard]] static size_t PageSize() noexcept;
  [[nodiscard]] static GuestAddr AlignPageDown(GuestAddr addr) noexcept;
  [[nodiscard]] static size_t HashPage(GuestAddr page) noexcept;
  [[nodiscard]] static bool ProbeHostPageWritable(GuestAddr page);

  bool InsertProtectedPage(GuestAddr page) noexcept;
  bool RemoveProtectedPage(GuestAddr page) noexcept;

  std::atomic<bool> enabled_{true};
  std::atomic<uint64_t> smc_write_faults_{0};
  std::atomic<uint64_t> protected_page_count_{0};
  std::atomic<uint64_t> tracked_page_count_{0};
  std::atomic<uint32_t> pending_deopt_count_{0};

  // Lock-free open-addressed hash table of currently mprotect(PROT_READ) pages,
  // backed by static BSS storage so SpeculativeSmcTracker fits in NewForever (<4KB).
  std::atomic<GuestAddr>* protected_pages_ = nullptr;

  // Lock-free ring buffer of pages awaiting InvalidateGuestRange outside signal.
  std::atomic<GuestAddr>* pending_invalidations_ = nullptr;
  std::atomic<uint32_t> pending_write_idx_{0};
  std::atomic<uint32_t> pending_read_idx_{0};

  // Mutex-protected metadata used only outside signal handlers.
  std::mutex meta_mutex_;
  std::unordered_set<GuestAddr> guest_writable_pages_;
  std::unordered_set<GuestAddr> guest_readonly_pages_;
};

}  // namespace berberis

#endif  // BERBERIS_GUEST_OS_PRIMITIVES_SPECULATIVE_SMC_H_
