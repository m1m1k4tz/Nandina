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

#include "gtest/gtest.h"

#include <dirent.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/boot_profiler.h"
#include "berberis/base/config_globals.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/disk_translation_cache.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/exec_region_anonymous.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

namespace {

void EnsureInit() {
  static bool inited = []() {
    InitBerberis();
    return true;
  }();
  (void)inited;
}

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      had_old_ = true;
      old_value_ = old;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }
  ~ScopedEnv() {
    if (had_old_) {
      setenv(name_.c_str(), old_value_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

class ScopedTempDir {
 public:
  ScopedTempDir() {
    char tmpl[] = "/tmp/nandina_boot_opt_test_XXXXXX";
    if (char* res = mkdtemp(tmpl)) {
      path_ = res;
    }
  }
  ~ScopedTempDir() {
    if (path_.empty()) {
      return;
    }
    if (DIR* dir = opendir(path_.c_str())) {
      while (struct dirent* ent = readdir(dir)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
          continue;
        }
        std::string full = path_ + "/" + ent->d_name;
        unlink(full.c_str());
      }
      closedir(dir);
    }
    rmdir(path_.c_str());
  }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

class ScopedBootProfilerReset {
 public:
  ScopedBootProfilerReset() {
    BootProfiler::GetInstance()->ResetForTesting();
    SetJitThresholdOverrideForTesting(-1);
  }
  ~ScopedBootProfilerReset() {
    BootProfiler::GetInstance()->ResetForTesting();
    BootProfiler::GetInstance()->RefreshConfigForTesting();
    SetJitThresholdOverrideForTesting(-1);
  }
};

TEST(NandinaBootOptimizationsTest, BootProfilerTracksMetricsAndEmitsOnce) {
  ScopedBootProfilerReset guard;
  BootProfiler* profiler = BootProfiler::GetInstance();

  profiler->SetEnabledForTesting(false);
  {
    ScopedBootTimer t(BootProfiler::Metric::kInitialize);
    profiler->AddColdInterpBlock();
  }
  EXPECT_EQ(profiler->GetSnapshot().initialize_us, 0u);
  EXPECT_EQ(profiler->GetSnapshot().cold_interp_blocks, 0u);

  profiler->SetEnabledForTesting(true);
  profiler->SetBootCompletedOverrideForTesting(0);
  {
    ScopedBootTimer t(BootProfiler::Metric::kInitialize);
    usleep(50);
  }
  profiler->AddDurationUs(BootProfiler::Metric::kElfLoad, 123);
  profiler->AddDurationUs(BootProfiler::Metric::kSymbolBind, 456);
  profiler->AddDurationUs(BootProfiler::Metric::kDynarecCompile, 789);
  profiler->AddDurationUs(BootProfiler::Metric::kBlockExec, 321);
  profiler->AddMmapCall(11);
  profiler->AddMprotectCall(22);
  profiler->AddColdInterpBlock();
  profiler->AddJitCompiledBlock();
  profiler->AddDiskCacheHit(/*mmap_restored=*/true);
  profiler->AddMemfdArenaAlloc();

  profiler->MaybeFlushOnBootCompleted();
  EXPECT_FALSE(profiler->GetSnapshot().summary_emitted);

  profiler->SetBootCompletedOverrideForTesting(1);
  profiler->MaybeFlushOnBootCompleted();
  const auto snap = profiler->GetSnapshot();
  EXPECT_TRUE(snap.summary_emitted);
  EXPECT_EQ(snap.elf_load_us, 123u);
  EXPECT_EQ(snap.symbol_bind_us, 456u);
  EXPECT_EQ(snap.dynarec_compile_us, 789u);
  EXPECT_EQ(snap.block_exec_us, 321u);
  EXPECT_EQ(snap.mmap_us, 11u);
  EXPECT_EQ(snap.mmap_calls, 1u);
  EXPECT_EQ(snap.mprotect_us, 22u);
  EXPECT_EQ(snap.mprotect_calls, 1u);
  EXPECT_EQ(snap.cold_interp_blocks, 1u);
  EXPECT_EQ(snap.jit_compiled_blocks, 1u);
  EXPECT_EQ(snap.disk_cache_hits, 1u);
  EXPECT_EQ(snap.disk_cache_mmap_hits, 1u);
  EXPECT_EQ(snap.memfd_arena_allocs, 1u);
}

TEST(NandinaBootOptimizationsTest, ColdStartThresholdDefaultsAndOverrides) {
  ScopedBootProfilerReset guard;
  ScopedEnv env_clear("NANDINA_JIT_THRESHOLD", nullptr);
  EXPECT_EQ(GetColdStartJitThreshold(/*is_boot_completed=*/false), 64u);
  EXPECT_EQ(GetColdStartJitThreshold(/*is_boot_completed=*/true), 16u);

  {
    ScopedEnv env_set("NANDINA_JIT_THRESHOLD", "8");
    EXPECT_EQ(GetColdStartJitThreshold(/*is_boot_completed=*/false), 8u);
    EXPECT_EQ(GetColdStartJitThreshold(/*is_boot_completed=*/true), 8u);
  }

  SetJitThresholdOverrideForTesting(3);
  EXPECT_EQ(GetColdStartJitThreshold(/*is_boot_completed=*/false), 3u);
  SetJitThresholdOverrideForTesting(-1);
  EXPECT_EQ(GetColdStartJitThreshold(/*is_boot_completed=*/false), 64u);
}

TEST(NandinaBootOptimizationsTest, ColdBlockInterpretsUntilThresholdThenCompiles) {
  EnsureInit();
  ScopedBootProfilerReset guard;
  BootProfiler* profiler = BootProfiler::GetInstance();
  profiler->SetEnabledForTesting(true);
  SetJitThresholdOverrideForTesting(3);

  // Allocate an executable guest page with:
  //   add x0, x0, #1   (0x91000400)
  //   ret              (0xd65f03c0)
  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  const uint32_t insns[] = {0x91000400u, 0xd65f03c0u};
  std::memcpy(page, insns, sizeof(insns));
  ASSERT_EQ(mprotect(page, 4096, PROT_READ | PROT_EXEC), 0);

  const GuestAddr pc = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(pc, 4096);
  TranslationCache* tc = TranslationCache::GetInstance();
  tc->InvalidateGuestRange(pc, pc + 4096);

  ThreadState state{};
  state.cpu.x[30] = 0;

  // Hits 0, 1, 2 stay in the fast interpreter path (no DynaRec compile yet).
  for (int i = 0; i < 3; ++i) {
    state.cpu.insn_addr = pc;
    state.cpu.x[0] = 10 + i;
    berberis_RunGeneratedCode(&state, AsHostCode(kEntryNotTranslated));
    EXPECT_EQ(state.cpu.x[0], static_cast<uint64_t>(11 + i));
    EXPECT_EQ(tc->GetHostCodePtr(pc)->load(), kEntryNotTranslated);
  }
  EXPECT_EQ(profiler->GetSnapshot().cold_interp_blocks, 3u);
  EXPECT_EQ(profiler->GetSnapshot().jit_compiled_blocks, 0u);

  // Hit 3 crosses threshold and triggers DynaRec compilation.
  state.cpu.insn_addr = pc;
  berberis_RunGeneratedCode(&state, AsHostCode(kEntryNotTranslated));
  auto* entry = tc->LookupGuestCodeEntryUnsafeForTesting(pc);
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->kind, GuestCodeEntry::Kind::kLiteTranslated);
  EXPECT_EQ(profiler->GetSnapshot().jit_compiled_blocks, 1u);

  tc->InvalidateGuestRange(pc, pc + 4096);
  GuestMapShadow::GetInstance()->ClearExecutable(pc, 4096);
  munmap(page, 4096);
}

TEST(NandinaBootOptimizationsTest, CodePoolIsLazyAndDualMappedWithoutPerBlockMprotect) {
  ScopedBootProfilerReset guard;
  BootProfiler* profiler = BootProfiler::GetInstance();
  profiler->SetEnabledForTesting(true);

  CodePool<ExecRegionAnonymousFactory> pool;
  EXPECT_FALSE(pool.IsArenaAllocated());
  EXPECT_EQ(pool.GetTotalSize(), 0u);
  EXPECT_EQ(profiler->GetSnapshot().memfd_arena_allocs, 0u);

  // Install 16 blocks; expect exactly 1 dual-mapped memfd arena allocation and
  // zero mprotect calls inside CodePool::Add.
  const uint32_t rv64_nop = 0x00000013u;
  for (int i = 0; i < 16; ++i) {
    MachineCode mc;
    mc.AddSequence(reinterpret_cast<const uint8_t*>(&rv64_nop), sizeof(rv64_nop));
    HostCodeAddr addr = pool.Add(&mc);
    ASSERT_NE(addr, kNullHostCodeAddr);
  }
  EXPECT_TRUE(pool.IsArenaAllocated());
  EXPECT_EQ(profiler->GetSnapshot().memfd_arena_allocs, 1u);
  EXPECT_EQ(profiler->GetSnapshot().mprotect_calls, 0u);
  EXPECT_GT(pool.GetTotalSize(), 0u);
}

TEST(NandinaBootOptimizationsTest, DiskCacheUsesMmapRestoreAndHasAndroidDefaultPath) {
  EXPECT_STREQ(DiskTranslationCache::kDefaultAndroidCacheDir, "/data/misc/nandina/cache");

  EnsureInit();
  ScopedBootProfilerReset guard;
  BootProfiler* profiler = BootProfiler::GetInstance();
  profiler->SetEnabledForTesting(true);

  ScopedTempDir tmp;
  ASSERT_FALSE(tmp.path().empty());
  ScopedEnv cache_dir("NANDINA_CACHE_DIR", tmp.path().c_str());
  ScopedEnv cache_on("NANDINA_DISK_CACHE", "1");

  DiskTranslationCache* disk_cache = DiskTranslationCache::GetInstance();
  disk_cache->RefreshConfigForTesting();
  disk_cache->ResetStatsForTesting();
  ASSERT_TRUE(disk_cache->IsEnabled());

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  const uint32_t guest_insns[] = {0xd65f03c0u};  // ret
  std::memcpy(page, guest_insns, sizeof(guest_insns));
  ASSERT_EQ(mprotect(page, 4096, PROT_READ | PROT_EXEC), 0);

  const GuestAddr pc = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(pc, 4096);

  const uint32_t rv64_ret = 0x00008067u;
  MachineCode store_mc;
  store_mc.AddSequence(reinterpret_cast<const uint8_t*>(&rv64_ret), sizeof(rv64_ret));
  store_mc.set_disk_cacheable(true);
  ASSERT_TRUE(disk_cache->Store(pc, 4, true, false, store_mc, /*is_tier2=*/false));

  MachineCode loaded_mc;
  uint32_t loaded_size = 0;
  bool is_tier2 = true;
  ASSERT_TRUE(disk_cache->TryLoad(pc, true, false, &loaded_mc, &loaded_size, &is_tier2));
  EXPECT_EQ(loaded_size, 4u);
  EXPECT_FALSE(is_tier2);
  EXPECT_EQ(disk_cache->GetStats().mmap_restores, 1u);
  EXPECT_EQ(profiler->GetSnapshot().disk_cache_mmap_hits, 1u);

  GuestMapShadow::GetInstance()->ClearExecutable(pc, 4096);
  munmap(page, 4096);
  disk_cache->RefreshConfigForTesting();
}

}  // namespace

}  // namespace berberis
