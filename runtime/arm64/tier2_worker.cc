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

#include "berberis/runtime/tier2_worker.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/config_globals.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/disk_translation_cache.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/indirect_branch_pic.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

namespace {

uint32_t ParseInitialThreshold() {
  if (const char* env = std::getenv("NANDINA_TIER2_THRESHOLD"); env != nullptr && env[0] != '\0') {
    char* end_ptr = nullptr;
    errno = 0;
    unsigned long val = std::strtoul(env, &end_ptr, 10);
    if (errno == 0 && end_ptr != env && *end_ptr == '\0' && val >= 1) {
      return static_cast<uint32_t>(val);
    }
  }
  return Tier2Worker::kDefaultHotnessThreshold;
}

bool ParseInitialEnabled() {
  if (const char* env = std::getenv("NANDINA_TIER2"); env != nullptr && env[0] != '\0') {
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "off") != 0;
  }
  return !IsConfigFlagSet(kDisableHeavyOptimizations);
}

}  // namespace

Tier2Worker* Tier2Worker::GetInstance() {
  static Tier2Worker* instance = []() {
    auto* w = new Tier2Worker();
    std::atexit([]() { Tier2Worker::GetInstance()->Shutdown(); });
    return w;
  }();
  return instance;
}

Tier2Worker::Tier2Worker()
    : enabled_(ParseInitialEnabled()), threshold_(ParseInitialThreshold()) {}

Tier2Worker::~Tier2Worker() {
  Shutdown();
}

void Tier2Worker::ResetCounter(GuestAddr pc) {
  counters_[CounterSlotForPc(pc)] = 0;
}

bool Tier2Worker::IsEnabled() const {
  return enabled_.load(std::memory_order_relaxed);
}

uint32_t Tier2Worker::GetHotnessThreshold() const {
  return threshold_.load(std::memory_order_relaxed);
}

bool Tier2Worker::Enqueue(GuestAddr pc) {
  if (!IsEnabled()) {
    return false;
  }

  // Reset the hotness counter immediately so the hot guest thread does not
  // repeatedly re-trap while Tier-2 compiles asynchronously.
  ResetCounter(pc);

  std::lock_guard<std::mutex> lock(mutex_);
  if (stop_requested_) {
    return false;
  }
  if (queued_or_active_.find(pc) != queued_or_active_.end()) {
    return false;
  }
  if (queue_.size() >= kMaxQueueSize) {
    dropped_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }

  if (!thread_started_) {
    thread_started_ = true;
    worker_thread_ = std::thread(&Tier2Worker::WorkerLoop, this);
  }

  queue_.push_back(pc);
  queued_or_active_.insert(pc);
  enqueued_.fetch_add(1, std::memory_order_relaxed);
  cv_.notify_one();
  return true;
}

void Tier2Worker::PreZygoteForkUnsafe() {
  Shutdown();
  // Allow clean lazy worker restart in the post-fork child process.
  std::lock_guard<std::mutex> lock(mutex_);
  stop_requested_ = false;
}

void Tier2Worker::Shutdown() {
  std::thread to_join;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_requested_ = true;
    queue_.clear();
    if (thread_started_ && worker_thread_.joinable()) {
      to_join = std::move(worker_thread_);
    }
    thread_started_ = false;
  }
  cv_.notify_all();
  if (to_join.joinable()) {
    to_join.join();
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queued_or_active_.clear();
    active_jobs_ = 0;
  }
  idle_cv_.notify_all();
}

void Tier2Worker::WaitUntilIdleForTesting() {
  std::unique_lock<std::mutex> lock(mutex_);
  idle_cv_.wait(lock, [this]() { return queue_.empty() && active_jobs_ == 0; });
}

void Tier2Worker::SetThresholdForTesting(uint32_t threshold) {
  threshold_.store(threshold > 0 ? threshold : kDefaultHotnessThreshold,
                   std::memory_order_relaxed);
}

void Tier2Worker::ResetForTesting() {
  WaitUntilIdleForTesting();
  counters_.fill(0);
  enqueued_.store(0, std::memory_order_relaxed);
  compiled_.store(0, std::memory_order_relaxed);
  published_.store(0, std::memory_order_relaxed);
  disk_hits_.store(0, std::memory_order_relaxed);
  dropped_.store(0, std::memory_order_relaxed);
  stale_aborted_.store(0, std::memory_order_relaxed);
}

Tier2Worker::Stats Tier2Worker::GetStats() const {
  return Stats{
      .enqueued = enqueued_.load(std::memory_order_relaxed),
      .compiled = compiled_.load(std::memory_order_relaxed),
      .published = published_.load(std::memory_order_relaxed),
      .disk_hits = disk_hits_.load(std::memory_order_relaxed),
      .dropped = dropped_.load(std::memory_order_relaxed),
      .stale_aborted = stale_aborted_.load(std::memory_order_relaxed),
  };
}

void Tier2Worker::WorkerLoop() {
  for (;;) {
    GuestAddr pc = 0;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
      if (stop_requested_) {
        return;
      }
      pc = queue_.front();
      queue_.pop_front();
      ++active_jobs_;
    }

    CompileAndPublish(pc);

    {
      std::lock_guard<std::mutex> lock(mutex_);
      queued_or_active_.erase(pc);
      --active_jobs_;
      if (queue_.empty() && active_jobs_ == 0) {
        idle_cv_.notify_all();
      }
    }
  }
}

void Tier2Worker::CompileAndPublish(GuestAddr pc) {
  TranslationCache* tc = TranslationCache::GetInstance();
  const uint64_t expected_epoch = tc->GetInvalidationEpoch();

  // Verify guest memory is still executable before translating.
  if (!GuestMapShadow::GetInstance()->IsExecutable(pc, 4)) {
    stale_aborted_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  const bool enable_reg_mapping = !IsConfigFlagSet(kDisableRegMap);
  constexpr bool kAllowDispatch = true;

  MachineCode mc;
  uint32_t guest_size = 0;
  auto* disk_cache = DiskTranslationCache::GetInstance();
  bool loaded_from_disk =
      disk_cache->TryLoadTier(pc, enable_reg_mapping, kAllowDispatch, /*is_tier2=*/true, &mc,
                              &guest_size);
  if (loaded_from_disk) {
    disk_hits_.fetch_add(1, std::memory_order_relaxed);
  } else {
    LiteTranslateParams tier2_params;
    tier2_params.enable_reg_mapping = enable_reg_mapping;
    tier2_params.allow_dispatch = kAllowDispatch;
    tier2_params.enable_self_profiling = false;
    tier2_params.enable_trace_merging = true;
    tier2_params.max_trace_insns = 128;
    tier2_params.flag_liveness_mode = FlagLivenessMode::kAggressive;

    auto [ok, stop_pc] = TryLiteTranslateRegion(pc, &mc, tier2_params);
    if (!ok || stop_pc <= pc) {
      stale_aborted_.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    guest_size = static_cast<uint32_t>(stop_pc - pc);
    compiled_.fetch_add(1, std::memory_order_relaxed);
  }

  // Install into PROT_EXEC code pool (which also invokes __riscv_flush_icache).
  HostCodeAddr host_code = GetDefaultCodePoolInstance()->Add(&mc);
  if (host_code == kNullHostCodeAddr) {
    stale_aborted_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  // Atomically publish (`std::memory_order_release`) into TranslationCache.
  if (!tc->PublishGearUpTranslation(
          pc, guest_size, HostCodePiece{host_code, mc.install_size()}, expected_epoch)) {
    stale_aborted_.fetch_add(1, std::memory_order_relaxed);
    return;
  }

  published_.fetch_add(1, std::memory_order_relaxed);

  // Invalidate any stale PIC entries pointing to the old Tier-1 address for `pc`.
  IndirectBranchPicTable::GetInstance()->InvalidateGuestRange(pc, pc + 4);

  // Persist verified Tier-2 machine code for PGO startup reuse on next launch.
  if (!loaded_from_disk) {
    disk_cache->Store(pc, guest_size, enable_reg_mapping, kAllowDispatch, mc, /*is_tier2=*/true);
  }
}

}  // namespace berberis
