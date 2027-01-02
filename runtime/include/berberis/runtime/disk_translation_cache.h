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

#ifndef BERBERIS_RUNTIME_DISK_TRANSLATION_CACHE_H_
#define BERBERIS_RUNTIME_DISK_TRANSLATION_CACHE_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_state/guest_addr.h"

namespace berberis {

// Persistent on-disk JIT translation cache for Nandina RV64 translated blocks.
// Enabled when NANDINA_CACHE_DIR is set to a non-empty directory path and
// NANDINA_DISK_CACHE is not "0".
//
// Cache entries are keyed by:
//   (guest_module_hash, guest_rel_offset, nandina_abi_version,
//    HostRva23Caps().ToBitmask(), rvv_enabled, enable_reg_mapping, allow_dispatch)
// and store position-independent RV64 machine code with symbolic DiskRelocation
// descriptors (zero raw ASLR pointers on disk), verified with a 64-bit FNV-1a
// payload checksum and live guest-byte hash before hydration.
class DiskTranslationCache {
 public:
  static constexpr uint32_t kNandinaDiskCacheAbiVersion = 0x00030002u;
  static constexpr const char* kDefaultAndroidCacheDir = "/data/misc/nandina/cache";

  struct Stats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t stores = 0;
    uint64_t rejections = 0;
    uint64_t invalidations = 0;
    uint64_t tier2_hits = 0;
    uint64_t tier2_stores = 0;
    uint64_t mmap_restores = 0;
  };

  static DiskTranslationCache* GetInstance();

  // Extracts ELF64 PT_NOTE NT_GNU_BUILD_ID bytes from `path` if present.
  static bool TryReadElfBuildId(const std::string& path, std::vector<uint8_t>* out_build_id);

  bool IsEnabled() const;
  std::string CacheDir() const;

  // Attempt to load and relocate a cached RV64 translation for `start_pc`.
  // Prefers pre-optimized Tier-2 PGO entries at startup when available,
  // falling back to Tier-1 entries. Sets `*out_is_tier2` when non-null.
  bool TryLoad(GuestAddr start_pc,
               bool enable_reg_mapping,
               bool allow_dispatch,
               MachineCode* out_mc,
               uint32_t* out_guest_size,
               bool* out_is_tier2 = nullptr);

  // Attempt to load a specific tier (`is_tier2 = true` for Tier-2 PGO, `false` for Tier-1).
  bool TryLoadTier(GuestAddr start_pc,
                   bool enable_reg_mapping,
                   bool allow_dispatch,
                   bool is_tier2,
                   MachineCode* out_mc,
                   uint32_t* out_guest_size);

  // Atomically serialize and store a disk-cacheable RV64 translation for
  // `[start_pc, start_pc + guest_size)`.
  bool Store(GuestAddr start_pc,
             uint32_t guest_size,
             bool enable_reg_mapping,
             bool allow_dispatch,
             const MachineCode& mc,
             bool is_tier2 = false);

  // Invalidate any cached disk entries overlapping `[start, end)` (called on
  // IC IVAU / mprotect SMC invalidation).
  void InvalidateGuestRange(GuestAddr start, GuestAddr end);

  // Helper returning the exact cache file path for a given guest PC under the
  // current environment configuration (primarily for diagnostics and tests).
  std::string ComputeEntryPathForTesting(GuestAddr start_pc,
                                         bool enable_reg_mapping,
                                         bool allow_dispatch,
                                         bool is_tier2 = false);

  Stats GetStats() const;
  void ResetStatsForTesting();
  void RefreshConfigForTesting();

 private:
  struct VmaInfo {
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t file_offset = 0;
    uint64_t module_hash = 0;
    bool file_backed = false;
  };

  struct TrackedRange {
    GuestAddr start = 0;
    GuestAddr end = 0;
    std::string file_path;
  };

  struct CacheKey {
    uint64_t module_hash = 0;
    uint64_t rel_offset = 0;
    uint32_t abi_version = 0;
    uint32_t rva23_caps_mask = 0;
    uint32_t flags = 0;
  };

  DiskTranslationCache();

  void ReloadConfigLocked();
  void RefreshVmaCacheLocked();
  bool LookupFileBackedVmaLocked(GuestAddr pc, VmaInfo* out_vma);
  uint64_t ComputeFileModuleHashLocked(const std::string& path);
  CacheKey BuildCacheKeyLocked(GuestAddr start_pc,
                               bool enable_reg_mapping,
                               bool allow_dispatch,
                               bool is_tier2);
  std::string BuildEntryPathLocked(const CacheKey& key) const;
  void TrackEntryLocked(GuestAddr start_pc, uint32_t guest_size, const std::string& path);

  mutable std::mutex mutex_;
  bool enabled_ = false;
  std::string cache_dir_;
  bool vma_cache_loaded_ = false;
  std::vector<VmaInfo> vmas_;
  std::unordered_map<std::string, uint64_t> file_hash_cache_;
  std::vector<TrackedRange> tracked_ranges_;
  std::atomic<uint64_t> temp_seq_{0};

  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> stores_{0};
  std::atomic<uint64_t> rejections_{0};
  std::atomic<uint64_t> invalidations_{0};
  std::atomic<uint64_t> tier2_hits_{0};
  std::atomic<uint64_t> tier2_stores_{0};
  std::atomic<uint64_t> mmap_restores_{0};
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_DISK_TRANSLATION_CACHE_H_
