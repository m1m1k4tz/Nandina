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

#ifndef BERBERIS_BASE_BOOT_PROFILER_H_
#define BERBERIS_BASE_BOOT_PROFILER_H_

#include <atomic>
#include <cstdint>
#include <ctime>

namespace berberis {

// Property/env-gated boot-time profiler for Project Nandina.
//
// Enabled when `NANDINA_BOOT_PROFILE=1` or Android system property
// `persist.nandina.boot_profile=1`. Tracks wall-clock microseconds across:
//   (a) NativeBridge::initialize
//   (b) ELF loading & symbol/thunk binding
//   (c) DynaRec compilation vs. block execution / interpreter fallback
//   (d) mmap / mprotect syscalls
// plus cold-start / disk-cache counters, and emits a single summary line when
// `sys.boot_completed` transitions to `1`.
class BootProfiler {
 public:
  enum class Metric {
    kInitialize,
    kElfLoad,
    kSymbolBind,
    kDynarecCompile,
    kBlockExec,
    kInterpExec,
    kMmap,
    kMprotect,
  };

  struct Snapshot {
    uint64_t initialize_us = 0;
    uint64_t elf_load_us = 0;
    uint64_t symbol_bind_us = 0;
    uint64_t dynarec_compile_us = 0;
    uint64_t block_exec_us = 0;
    uint64_t interp_exec_us = 0;
    uint64_t mmap_us = 0;
    uint64_t mprotect_us = 0;
    uint64_t mmap_calls = 0;
    uint64_t mprotect_calls = 0;
    uint64_t cold_interp_blocks = 0;
    uint64_t jit_compiled_blocks = 0;
    uint64_t disk_cache_hits = 0;
    uint64_t disk_cache_mmap_hits = 0;
    uint64_t memfd_arena_allocs = 0;
    bool summary_emitted = false;
  };

  static BootProfiler* GetInstance();

  [[nodiscard]] bool IsEnabled() const {
    return enabled_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] static uint64_t NowMicros() {
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL +
           static_cast<uint64_t>(ts.tv_nsec) / 1000ULL;
  }

  void AddDurationUs(Metric metric, uint64_t us);
  void AddMmapCall(uint64_t us);
  void AddMprotectCall(uint64_t us);
  void AddColdInterpBlock();
  void AddJitCompiledBlock();
  void AddDiskCacheHit(bool mmap_restored);
  void AddMemfdArenaAlloc();

  // Returns true once Android `sys.boot_completed` is "1" (or overridden for
  // testing).
  [[nodiscard]] bool IsBootCompleted() const;

  // Checks `sys.boot_completed` and emits a single summary log line on the
  // transition to `1` when profiling is enabled.
  void MaybeFlushOnBootCompleted();

  // Emits the summary log line unconditionally (used by tests / diagnostics).
  void EmitSummary();

  [[nodiscard]] Snapshot GetSnapshot() const;

  // Testing / dynamic config helpers.
  void RefreshConfigForTesting();
  void SetEnabledForTesting(bool enabled);
  void SetBootCompletedOverrideForTesting(int8_t completed);  // -1 clears
  void ResetForTesting();

 private:
  BootProfiler();

  void ReloadConfig();
  [[nodiscard]] bool QueryBootCompleted() const;

  std::atomic<bool> enabled_{false};
  std::atomic<bool> summary_emitted_{false};
  std::atomic<int8_t> boot_completed_override_{-1};
  mutable std::atomic<bool> cached_boot_completed_{false};

  std::atomic<uint64_t> initialize_us_{0};
  std::atomic<uint64_t> elf_load_us_{0};
  std::atomic<uint64_t> symbol_bind_us_{0};
  std::atomic<uint64_t> dynarec_compile_us_{0};
  std::atomic<uint64_t> block_exec_us_{0};
  std::atomic<uint64_t> interp_exec_us_{0};
  std::atomic<uint64_t> mmap_us_{0};
  std::atomic<uint64_t> mprotect_us_{0};

  std::atomic<uint64_t> mmap_calls_{0};
  std::atomic<uint64_t> mprotect_calls_{0};
  std::atomic<uint64_t> cold_interp_blocks_{0};
  std::atomic<uint64_t> jit_compiled_blocks_{0};
  std::atomic<uint64_t> disk_cache_hits_{0};
  std::atomic<uint64_t> disk_cache_mmap_hits_{0};
  std::atomic<uint64_t> memfd_arena_allocs_{0};
};

// Zero-syscall RAII wall-clock timer when BootProfiler is disabled.
class ScopedBootTimer {
 public:
  explicit ScopedBootTimer(BootProfiler::Metric metric)
      : metric_(metric), profiler_(BootProfiler::GetInstance()) {
    if (profiler_->IsEnabled()) {
      start_us_ = BootProfiler::NowMicros();
      active_ = true;
    }
  }

  ~ScopedBootTimer() {
    if (active_) {
      uint64_t end_us = BootProfiler::NowMicros();
      uint64_t elapsed = (end_us >= start_us_) ? (end_us - start_us_) : 0;
      profiler_->AddDurationUs(metric_, elapsed);
    }
  }

  ScopedBootTimer(const ScopedBootTimer&) = delete;
  ScopedBootTimer& operator=(const ScopedBootTimer&) = delete;

 private:
  BootProfiler::Metric metric_;
  BootProfiler* profiler_;
  uint64_t start_us_ = 0;
  bool active_ = false;
};

}  // namespace berberis

#endif  // BERBERIS_BASE_BOOT_PROFILER_H_
