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
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/host_rva23_caps.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/disk_translation_cache.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis {

namespace {

bool g_disk_cache_test_init = false;

struct ScopedJitThreshold {
  ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
  ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
};

void EnsureBerberisInit() {
  if (!g_disk_cache_test_init) {
    InitBerberis();
    g_disk_cache_test_init = true;
  }
}

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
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
  ~ScopedEnvVar() {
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
    char tmpl[] = "/tmp/nandina_disk_cache_test_XXXXXX";
    char* res = mkdtemp(tmpl);
    if (res != nullptr) {
      path_ = res;
    }
  }
  ~ScopedTempDir() {
    if (path_.empty()) {
      return;
    }
    DIR* dir = opendir(path_.c_str());
    if (dir != nullptr) {
      while (struct dirent* ent = readdir(dir)) {
        if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
          continue;
        }
        std::string child = path_ + "/" + ent->d_name;
        unlink(child.c_str());
      }
      closedir(dir);
    }
    rmdir(path_.c_str());
  }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

std::vector<uint8_t> ReadFileBytes(const std::string& path) {
  std::vector<uint8_t> data;
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    return data;
  }
  struct stat st {};
  if (fstat(fd, &st) == 0 && st.st_size > 0) {
    data.resize(static_cast<size_t>(st.st_size));
    ssize_t n = read(fd, data.data(), data.size());
    if (n != st.st_size) {
      data.clear();
    }
  }
  close(fd);
  return data;
}

bool WriteFileBytes(const std::string& path, const std::vector<uint8_t>& data) {
  int fd = open(path.c_str(), O_WRONLY | O_TRUNC | O_CREAT, 0600);
  if (fd < 0) {
    return false;
  }
  ssize_t n = write(fd, data.data(), data.size());
  close(fd);
  return n == static_cast<ssize_t>(data.size());
}

bool ContainsU64(const std::vector<uint8_t>& buf, uint64_t needle) {
  if (buf.size() < sizeof(needle)) {
    return false;
  }
  for (size_t i = 0; i + sizeof(needle) <= buf.size(); ++i) {
    uint64_t val = 0;
    std::memcpy(&val, buf.data() + i, sizeof(val));
    if (val == needle) {
      return true;
    }
  }
  return false;
}

TEST(Phase6DiskCacheTest, DisabledWhenUnsetOrZero) {
  auto* disk_cache = DiskTranslationCache::GetInstance();
  {
    ScopedEnvVar dir("NANDINA_CACHE_DIR", nullptr);
    ScopedEnvVar en("NANDINA_DISK_CACHE", nullptr);
    disk_cache->RefreshConfigForTesting();
    EXPECT_FALSE(disk_cache->IsEnabled());
  }
  {
    ScopedTempDir tmp;
    ASSERT_FALSE(tmp.path().empty());
    ScopedEnvVar dir("NANDINA_CACHE_DIR", tmp.path().c_str());
    ScopedEnvVar en("NANDINA_DISK_CACHE", "0");
    disk_cache->RefreshConfigForTesting();
    EXPECT_FALSE(disk_cache->IsEnabled());
  }
  disk_cache->RefreshConfigForTesting();
}

#if defined(__riscv) && (__riscv_xlen == 64)

TEST(Phase6DiskCacheTest, ColdPopulateToWarmAslrShiftedReloadParity) {
  EnsureBerberisInit();
  ScopedTempDir tmp;
  ASSERT_FALSE(tmp.path().empty());

  ScopedEnvVar dir("NANDINA_CACHE_DIR", tmp.path().c_str());
  ScopedEnvVar en("NANDINA_DISK_CACHE", "1");
  auto* disk_cache = DiskTranslationCache::GetInstance();
  disk_cache->RefreshConfigForTesting();
  disk_cache->ResetStatsForTesting();
  ASSERT_TRUE(disk_cache->IsEnabled());

  // Allocate two distinct guest pages at different virtual addresses to
  // simulate an ASLR shift between cold populate and warm reload.
  void* page_a = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  void* page_b = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page_a, MAP_FAILED);
  ASSERT_NE(page_b, MAP_FAILED);
  ASSERT_NE((reinterpret_cast<uintptr_t>(page_a) & ~uintptr_t{0xfff}),
            (reinterpret_cast<uintptr_t>(page_b) & ~uintptr_t{0xfff}));

  // Guest A64 function:
  //   0x00: adrp x2, #4096       (0xb0000002) -> (PC & ~0xfff) + 0x1000
  //   0x04: adr  x3, #16         (0x10000083) -> (PC + 16)
  //   0x08: add  x0, x0, x1      (0x8b010000)
  //   0x0c: add  x0, x0, x2      (0x8b020000)
  //   0x10: add  x0, x0, x3      (0x8b030000)
  //   0x14: ret                  (0xd65f03c0)
  const uint32_t kGuestFn[] = {
      0xb0000002u,
      0x10000083u,
      0x8b010000u,
      0x8b020000u,
      0x8b030000u,
      0xd65f03c0u,
  };
  std::memcpy(page_a, kGuestFn, sizeof(kGuestFn));
  std::memcpy(page_b, kGuestFn, sizeof(kGuestFn));

  GuestAddr pc_a = ToGuestAddr(page_a);
  GuestAddr pc_b = ToGuestAddr(page_b);
  GuestMapShadow::GetInstance()->SetExecutable(pc_a, 4096);
  GuestMapShadow::GetInstance()->SetExecutable(pc_b, 4096);

  // Cold run at page_a: must miss disk cache, translate, and persist to disk.
  ScopedJitThreshold jit_threshold_guard;
  auto fn_a = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t, uint64_t)>(pc_a), "disk_fn_a");
  ASSERT_NE(fn_a, nullptr);
  const uint64_t expected_a =
      100u + 23u + ((pc_a & ~uint64_t{0xfff}) + 0x1000u) + (pc_a + 4u + 16u);
  EXPECT_EQ(fn_a(100u, 23u), expected_a);

  auto stats_after_cold = disk_cache->GetStats();
  EXPECT_GE(stats_after_cold.stores, 1u);
  EXPECT_EQ(stats_after_cold.hits, 0u);

  // Confirm zero raw ASLR guest address leaked into the on-disk file.
  std::string entry_path = disk_cache->ComputeEntryPathForTesting(pc_a, true, true);
  auto disk_bytes = ReadFileBytes(entry_path);
  ASSERT_GT(disk_bytes.size(), 64u);
  EXPECT_FALSE(ContainsU64(disk_bytes, static_cast<uint64_t>(pc_a)));
  EXPECT_FALSE(ContainsU64(disk_bytes, static_cast<uint64_t>((pc_a & ~uint64_t{0xfff}) + 0x1000u)));

  // Warm ASLR-shifted run at page_b: must hit disk cache, relocate ADRP/ADR
  // slots to page_b, and compute the exact page_b result.
  auto fn_b = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t, uint64_t)>(pc_b), "disk_fn_b");
  ASSERT_NE(fn_b, nullptr);
  const uint64_t expected_b =
      100u + 23u + ((pc_b & ~uint64_t{0xfff}) + 0x1000u) + (pc_b + 4u + 16u);
  EXPECT_NE(expected_a, expected_b);
  EXPECT_EQ(fn_b(100u, 23u), expected_b);

  auto stats_after_warm = disk_cache->GetStats();
  EXPECT_GE(stats_after_warm.hits, 1u);

  InvalidateGuestRange(pc_a, pc_a + 4096);
  InvalidateGuestRange(pc_b, pc_b + 4096);
  munmap(page_a, 4096);
  munmap(page_b, 4096);
  disk_cache->RefreshConfigForTesting();
}

TEST(Phase6DiskCacheTest, RejectsCorruptCacheFileAndFallsBackSafely) {
  EnsureBerberisInit();
  ScopedTempDir tmp;
  ASSERT_FALSE(tmp.path().empty());

  ScopedEnvVar dir("NANDINA_CACHE_DIR", tmp.path().c_str());
  ScopedEnvVar en("NANDINA_DISK_CACHE", "1");
  auto* disk_cache = DiskTranslationCache::GetInstance();
  disk_cache->RefreshConfigForTesting();
  disk_cache->ResetStatsForTesting();

  void* page_a = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  void* page_b = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page_a, MAP_FAILED);
  ASSERT_NE(page_b, MAP_FAILED);

  // add x0, x0, #77; ret
  const uint32_t kAdd77[] = {0x91013400u, 0xd65f03c0u};
  std::memcpy(page_a, kAdd77, sizeof(kAdd77));
  std::memcpy(page_b, kAdd77, sizeof(kAdd77));

  GuestAddr pc_a = ToGuestAddr(page_a);
  GuestAddr pc_b = ToGuestAddr(page_b);
  GuestMapShadow::GetInstance()->SetExecutable(pc_a, 4096);
  GuestMapShadow::GetInstance()->SetExecutable(pc_b, 4096);

  ScopedJitThreshold jit_threshold_guard;
  auto fn_a = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t)>(pc_a), "corrupt_a");
  ASSERT_EQ(fn_a(10u), 87u);

  std::string entry_path = disk_cache->ComputeEntryPathForTesting(pc_a, true, true);
  auto bytes = ReadFileBytes(entry_path);
  ASSERT_GT(bytes.size(), 64u);

  // Flip a byte inside the serialized RV64 code payload.
  bytes[64] ^= 0x5au;
  ASSERT_TRUE(WriteFileBytes(entry_path, bytes));

  MachineCode mc;
  uint32_t guest_size = 0;
  EXPECT_FALSE(disk_cache->TryLoad(pc_b, true, true, &mc, &guest_size));
  EXPECT_GE(disk_cache->GetStats().rejections, 1u);

  // Runtime execution must still succeed cleanly by re-translating.
  auto fn_b = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t)>(pc_b), "corrupt_b");
  EXPECT_EQ(fn_b(10u), 87u);

  InvalidateGuestRange(pc_a, pc_a + 4096);
  InvalidateGuestRange(pc_b, pc_b + 4096);
  munmap(page_a, 4096);
  munmap(page_b, 4096);
  disk_cache->RefreshConfigForTesting();
}

TEST(Phase6DiskCacheTest, RejectsMismatchedRva23CapsHeaderAndTracksFlagChanges) {
  EnsureBerberisInit();
  ScopedTempDir tmp;
  ASSERT_FALSE(tmp.path().empty());

  ScopedEnvVar dir("NANDINA_CACHE_DIR", tmp.path().c_str());
  ScopedEnvVar en("NANDINA_DISK_CACHE", "1");
  auto* disk_cache = DiskTranslationCache::GetInstance();
  disk_cache->RefreshConfigForTesting();
  disk_cache->ResetStatsForTesting();

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);

  // add x0, x0, #19; ret
  const uint32_t kAdd19[] = {0x91004c00u, 0xd65f03c0u};
  std::memcpy(page, kAdd19, sizeof(kAdd19));
  GuestAddr pc = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(pc, 4096);

  std::string path_rva23_off;
  std::string path_rva23_on;
  uint32_t mask_off = 0;
  uint32_t mask_on = 0;

  {
    ScopedEnvVar rva23("NANDINA_RVA23", "0");
    RefreshHostRva23CapsForTesting();
    mask_off = HostRva23Caps().ToBitmask();
    EXPECT_EQ(mask_off, 0u);
    path_rva23_off = disk_cache->ComputeEntryPathForTesting(pc, true, true);

    ScopedJitThreshold jit_threshold_guard;
    auto fn = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t)>(pc), "rva23_off_fn");
    EXPECT_EQ(fn(2u), 21u);
  }

  {
    ScopedEnvVar rva23("NANDINA_RVA23", "1");
    RefreshHostRva23CapsForTesting();
    mask_on = HostRva23Caps().ToBitmask();
    path_rva23_on = disk_cache->ComputeEntryPathForTesting(pc, true, true);

    if (mask_on != mask_off) {
      // Cache key must differ when RVA23 capability bitmask changes.
      EXPECT_NE(path_rva23_off, path_rva23_on);
      // Even if a stale RVA23=0 file is placed at the RVA23=1 key path,
      // TryLoad must reject it due to rva23_caps_mask mismatch.
      auto stale_bytes = ReadFileBytes(path_rva23_off);
      ASSERT_GT(stale_bytes.size(), 64u);
      ASSERT_TRUE(WriteFileBytes(path_rva23_on, stale_bytes));

      MachineCode mc;
      uint32_t guest_size = 0;
      EXPECT_FALSE(disk_cache->TryLoad(pc, true, true, &mc, &guest_size));
      EXPECT_GE(disk_cache->GetStats().rejections, 1u);
    } else {
      // On hosts with no RVA23 extensions, mutate the header's rva23_caps_mask
      // field (offset 8) directly and verify TryLoad rejects the mismatch.
      auto bytes = ReadFileBytes(path_rva23_off);
      ASSERT_GT(bytes.size(), 64u);
      uint32_t fake_mask = mask_off ^ 0x15u;
      std::memcpy(bytes.data() + 8, &fake_mask, sizeof(fake_mask));
      ASSERT_TRUE(WriteFileBytes(path_rva23_off, bytes));

      MachineCode mc;
      uint32_t guest_size = 0;
      EXPECT_FALSE(disk_cache->TryLoad(pc, true, true, &mc, &guest_size));
      EXPECT_GE(disk_cache->GetStats().rejections, 1u);
    }
  }

  RefreshHostRva23CapsForTesting();
  InvalidateGuestRange(pc, pc + 4096);
  munmap(page, 4096);
  disk_cache->RefreshConfigForTesting();
}

TEST(Phase6DiskCacheTest, InvalidateGuestRangeUnlinksCachedEntry) {
  EnsureBerberisInit();
  ScopedTempDir tmp;
  ASSERT_FALSE(tmp.path().empty());

  ScopedEnvVar dir("NANDINA_CACHE_DIR", tmp.path().c_str());
  ScopedEnvVar en("NANDINA_DISK_CACHE", "1");
  auto* disk_cache = DiskTranslationCache::GetInstance();
  disk_cache->RefreshConfigForTesting();
  disk_cache->ResetStatsForTesting();

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);

  // add x0, x0, #5; ret
  const uint32_t kAdd5[] = {0x91001400u, 0xd65f03c0u};
  std::memcpy(page, kAdd5, sizeof(kAdd5));
  GuestAddr pc = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(pc, 4096);

  ScopedJitThreshold jit_threshold_guard;
  auto fn1 = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t)>(pc), "smc_inv_1");
  EXPECT_EQ(fn1(10u), 15u);

  std::string entry_path = disk_cache->ComputeEntryPathForTesting(pc, true, true);
  struct stat st {};
  EXPECT_EQ(stat(entry_path.c_str(), &st), 0);

  // Invalidate range (as IC IVAU / mprotect does) and verify on-disk file is
  // removed and updated guest instructions execute cleanly.
  InvalidateGuestRange(pc, pc + 64);
  EXPECT_NE(stat(entry_path.c_str(), &st), 0);
  EXPECT_GE(disk_cache->GetStats().invalidations, 1u);

  // Rewrite guest code in-place to: add x0, x0, #99; ret
  const uint32_t kAdd99[] = {0x91018c00u, 0xd65f03c0u};
  std::memcpy(page, kAdd99, sizeof(kAdd99));

  auto fn2 = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t)>(pc), "smc_inv_2");
  EXPECT_EQ(fn2(10u), 109u);

  InvalidateGuestRange(pc, pc + 4096);
  munmap(page, 4096);
  disk_cache->RefreshConfigForTesting();
}

#endif  // defined(__riscv) && (__riscv_xlen == 64)

}  // namespace
}  // namespace berberis
