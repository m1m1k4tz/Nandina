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

#ifndef BERBERIS_RUNTIME_TIER2_WORKER_H_
#define BERBERIS_RUNTIME_TIER2_WORKER_H_

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_set>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {

// Asynchronous Tier-2 recompilation worker for Nandina RV64 traces.
//
// Tier-1 traces increment a low-overhead indexed hotness counter table
// (`counters_[CounterSlotForPc(pc)]`). Upon crossing `GetHotnessThreshold()`
// (default 10,000 hits), the guest thread enqueues `pc` (non-blocking, bounded
// queue) to a background worker thread and immediately continues executing
// Tier-1 code without stalling.
//
// The background worker compiles an optimized Tier-2 RV64 trace (aggressive
// cross-block dead-flag elimination, 128-insn BigBlock merging, Zba/Zbb/Zicond
// combining, RVV 1.0 lowering, hybrid Ssdtso/FSM fence elision), installs and
// flushes icache, atomically publishes (`std::memory_order_release`) into
// TranslationCache, and persists to DiskTranslationCache for PGO startup reuse.
class Tier2Worker {
 public:
  static constexpr uint32_t kDefaultHotnessThreshold = 10000;
  static constexpr size_t kMaxQueueSize = 256;
  static constexpr uint32_t kNumCounterSlots = 4096;
  static constexpr uint32_t kCounterSlotMask = kNumCounterSlots - 1;

  struct Stats {
    uint64_t enqueued = 0;
    uint64_t compiled = 0;
    uint64_t published = 0;
    uint64_t disk_hits = 0;
    uint64_t dropped = 0;
    uint64_t stale_aborted = 0;
  };

  static Tier2Worker* GetInstance();

  static constexpr uint32_t CounterSlotForPc(GuestAddr pc) {
    return static_cast<uint32_t>((static_cast<uint64_t>(pc) >> 2) * 2654435761u) &
           kCounterSlotMask;
  }

  uint32_t* counters_ptr() { return counters_.data(); }
  void ResetCounter(GuestAddr pc);

  [[nodiscard]] bool IsEnabled() const;
  [[nodiscard]] uint32_t GetHotnessThreshold() const;

  // Non-blocking bounded enqueue of a hot guest entry PC. Returns true if
  // enqueued, false if disabled, already queued/in-flight, or queue full.
  bool Enqueue(GuestAddr pc);

  // Lifecycle hooks for Android NativeBridge fork (PreZygoteFork) and process
  // shutdown: cleanly drains/stops and joins the background thread.
  void PreZygoteForkUnsafe();
  void Shutdown();

  // Testing controls.
  void WaitUntilIdleForTesting();
  void SetThresholdForTesting(uint32_t threshold);
  void ResetForTesting();
  [[nodiscard]] Stats GetStats() const;

 private:
  Tier2Worker();
  ~Tier2Worker();

  void WorkerLoop();
  void CompileAndPublish(GuestAddr pc);

  alignas(64) std::array<uint32_t, kNumCounterSlots> counters_{};

  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  std::deque<GuestAddr> queue_;
  std::unordered_set<GuestAddr> queued_or_active_;
  std::thread worker_thread_;
  bool thread_started_ = false;
  bool stop_requested_ = false;
  size_t active_jobs_ = 0;

  std::atomic<bool> enabled_{true};
  std::atomic<uint32_t> threshold_{kDefaultHotnessThreshold};

  std::atomic<uint64_t> enqueued_{0};
  std::atomic<uint64_t> compiled_{0};
  std::atomic<uint64_t> published_{0};
  std::atomic<uint64_t> disk_hits_{0};
  std::atomic<uint64_t> dropped_{0};
  std::atomic<uint64_t> stale_aborted_{0};
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_TIER2_WORKER_H_
