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

#include "berberis/base/boot_profiler.h"

#if defined(__BIONIC__)
#include <sys/system_properties.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "berberis/base/tracing.h"

namespace berberis {

namespace {

bool ReadBoolConfig(const char* env_name, [[maybe_unused]] const char* prop_name) {
  if (const char* env = std::getenv(env_name); env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
           std::strcmp(env, "on") == 0;
  }
#if defined(__BIONIC__)
  char val[PROP_VALUE_MAX] = {};
  if (__system_property_get(prop_name, val) > 0) {
    return std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 ||
           std::strcmp(val, "on") == 0;
  }
#endif
  return false;
}

}  // namespace

BootProfiler* BootProfiler::GetInstance() {
  static BootProfiler* instance = new BootProfiler();
  return instance;
}

BootProfiler::BootProfiler() {
  ReloadConfig();
}

void BootProfiler::ReloadConfig() {
  enabled_.store(ReadBoolConfig("NANDINA_BOOT_PROFILE", "persist.nandina.boot_profile"),
                 std::memory_order_relaxed);
}

void BootProfiler::RefreshConfigForTesting() {
  ReloadConfig();
}

void BootProfiler::SetEnabledForTesting(bool enabled) {
  enabled_.store(enabled, std::memory_order_relaxed);
}

void BootProfiler::SetBootCompletedOverrideForTesting(int8_t completed) {
  boot_completed_override_.store(completed, std::memory_order_relaxed);
  if (completed == 1) {
    cached_boot_completed_.store(true, std::memory_order_relaxed);
  } else {
    cached_boot_completed_.store(false, std::memory_order_relaxed);
  }
}

void BootProfiler::ResetForTesting() {
  initialize_us_.store(0, std::memory_order_relaxed);
  elf_load_us_.store(0, std::memory_order_relaxed);
  symbol_bind_us_.store(0, std::memory_order_relaxed);
  dynarec_compile_us_.store(0, std::memory_order_relaxed);
  block_exec_us_.store(0, std::memory_order_relaxed);
  interp_exec_us_.store(0, std::memory_order_relaxed);
  mmap_us_.store(0, std::memory_order_relaxed);
  mprotect_us_.store(0, std::memory_order_relaxed);
  mmap_calls_.store(0, std::memory_order_relaxed);
  mprotect_calls_.store(0, std::memory_order_relaxed);
  cold_interp_blocks_.store(0, std::memory_order_relaxed);
  jit_compiled_blocks_.store(0, std::memory_order_relaxed);
  disk_cache_hits_.store(0, std::memory_order_relaxed);
  disk_cache_mmap_hits_.store(0, std::memory_order_relaxed);
  memfd_arena_allocs_.store(0, std::memory_order_relaxed);
  summary_emitted_.store(false, std::memory_order_relaxed);
  boot_completed_override_.store(-1, std::memory_order_relaxed);
  cached_boot_completed_.store(false, std::memory_order_relaxed);
}

void BootProfiler::AddDurationUs(Metric metric, uint64_t us) {
  if (!IsEnabled()) {
    return;
  }
  switch (metric) {
    case Metric::kInitialize:
      initialize_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kElfLoad:
      elf_load_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kSymbolBind:
      symbol_bind_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kDynarecCompile:
      dynarec_compile_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kBlockExec:
      block_exec_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kInterpExec:
      interp_exec_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kMmap:
      mmap_us_.fetch_add(us, std::memory_order_relaxed);
      break;
    case Metric::kMprotect:
      mprotect_us_.fetch_add(us, std::memory_order_relaxed);
      break;
  }
}

void BootProfiler::AddMmapCall(uint64_t us) {
  if (!IsEnabled()) {
    return;
  }
  mmap_calls_.fetch_add(1, std::memory_order_relaxed);
  mmap_us_.fetch_add(us, std::memory_order_relaxed);
}

void BootProfiler::AddMprotectCall(uint64_t us) {
  if (!IsEnabled()) {
    return;
  }
  mprotect_calls_.fetch_add(1, std::memory_order_relaxed);
  mprotect_us_.fetch_add(us, std::memory_order_relaxed);
}

void BootProfiler::AddColdInterpBlock() {
  if (!IsEnabled()) {
    return;
  }
  cold_interp_blocks_.fetch_add(1, std::memory_order_relaxed);
}

void BootProfiler::AddJitCompiledBlock() {
  if (!IsEnabled()) {
    return;
  }
  jit_compiled_blocks_.fetch_add(1, std::memory_order_relaxed);
}

void BootProfiler::AddDiskCacheHit(bool mmap_restored) {
  if (!IsEnabled()) {
    return;
  }
  disk_cache_hits_.fetch_add(1, std::memory_order_relaxed);
  if (mmap_restored) {
    disk_cache_mmap_hits_.fetch_add(1, std::memory_order_relaxed);
  }
}

void BootProfiler::AddMemfdArenaAlloc() {
  if (!IsEnabled()) {
    return;
  }
  memfd_arena_allocs_.fetch_add(1, std::memory_order_relaxed);
}

bool BootProfiler::QueryBootCompleted() const {
  const int8_t ov = boot_completed_override_.load(std::memory_order_relaxed);
  if (ov >= 0) {
    return ov != 0;
  }
  if (const char* env = std::getenv("NANDINA_BOOT_COMPLETED"); env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "1") == 0;
  }
#if defined(__BIONIC__)
  char val[PROP_VALUE_MAX] = {};
  if (__system_property_get("sys.boot_completed", val) > 0) {
    return std::strcmp(val, "1") == 0;
  }
#endif
  return false;
}

bool BootProfiler::IsBootCompleted() const {
  if (cached_boot_completed_.load(std::memory_order_relaxed)) {
    return true;
  }
  if (QueryBootCompleted()) {
    cached_boot_completed_.store(true, std::memory_order_relaxed);
    return true;
  }
  return false;
}

void BootProfiler::MaybeFlushOnBootCompleted() {
  if (!IsEnabled() || summary_emitted_.load(std::memory_order_relaxed)) {
    return;
  }
  if (!IsBootCompleted()) {
    return;
  }
  bool expected = false;
  if (summary_emitted_.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
    EmitSummary();
  }
}

void BootProfiler::EmitSummary() {
  const Snapshot s = GetSnapshot();
  TRACE_AND_ALOGI(
      "NANDINA_BOOT_PROFILE init_us=%llu elf_load_us=%llu sym_bind_us=%llu "
      "dynarec_compile_us=%llu block_exec_us=%llu interp_exec_us=%llu "
      "mmap_us=%llu(%llu) mprotect_us=%llu(%llu) cold_blocks=%llu jit_blocks=%llu "
      "disk_hits=%llu(mmap=%llu) memfd_arenas=%llu",
      static_cast<unsigned long long>(s.initialize_us),
      static_cast<unsigned long long>(s.elf_load_us),
      static_cast<unsigned long long>(s.symbol_bind_us),
      static_cast<unsigned long long>(s.dynarec_compile_us),
      static_cast<unsigned long long>(s.block_exec_us),
      static_cast<unsigned long long>(s.interp_exec_us),
      static_cast<unsigned long long>(s.mmap_us),
      static_cast<unsigned long long>(s.mmap_calls),
      static_cast<unsigned long long>(s.mprotect_us),
      static_cast<unsigned long long>(s.mprotect_calls),
      static_cast<unsigned long long>(s.cold_interp_blocks),
      static_cast<unsigned long long>(s.jit_compiled_blocks),
      static_cast<unsigned long long>(s.disk_cache_hits),
      static_cast<unsigned long long>(s.disk_cache_mmap_hits),
      static_cast<unsigned long long>(s.memfd_arena_allocs));
}

BootProfiler::Snapshot BootProfiler::GetSnapshot() const {
  return Snapshot{
      .initialize_us = initialize_us_.load(std::memory_order_relaxed),
      .elf_load_us = elf_load_us_.load(std::memory_order_relaxed),
      .symbol_bind_us = symbol_bind_us_.load(std::memory_order_relaxed),
      .dynarec_compile_us = dynarec_compile_us_.load(std::memory_order_relaxed),
      .block_exec_us = block_exec_us_.load(std::memory_order_relaxed),
      .interp_exec_us = interp_exec_us_.load(std::memory_order_relaxed),
      .mmap_us = mmap_us_.load(std::memory_order_relaxed),
      .mprotect_us = mprotect_us_.load(std::memory_order_relaxed),
      .mmap_calls = mmap_calls_.load(std::memory_order_relaxed),
      .mprotect_calls = mprotect_calls_.load(std::memory_order_relaxed),
      .cold_interp_blocks = cold_interp_blocks_.load(std::memory_order_relaxed),
      .jit_compiled_blocks = jit_compiled_blocks_.load(std::memory_order_relaxed),
      .disk_cache_hits = disk_cache_hits_.load(std::memory_order_relaxed),
      .disk_cache_mmap_hits = disk_cache_mmap_hits_.load(std::memory_order_relaxed),
      .memfd_arena_allocs = memfd_arena_allocs_.load(std::memory_order_relaxed),
      .summary_emitted = summary_emitted_.load(std::memory_order_relaxed),
  };
}

}  // namespace berberis
