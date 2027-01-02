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

#include "berberis/runtime/disk_translation_cache.h"

#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/boot_profiler.h"
#include "berberis/base/checks.h"
#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/intrinsics/crypto_intrinsics.h"
#include "berberis/runtime/tier2_worker.h"
#include "berberis/runtime_primitives/indirect_branch_pic.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

extern "C" void berberis_InterpretSingleInsn(berberis::ThreadState* state);
extern "C" void berberis_InvalidateGuestCacheLine(berberis::GuestAddr addr);
extern "C" void berberis_InvalidateAllGuestCode();

namespace berberis {

namespace {

constexpr uint8_t kDiskCacheMagic[4] = {'N', 'D', 'C', '6'};
constexpr size_t kMaxCacheFileBytes = 256 * 1024;
constexpr uint32_t kMaxCachedGuestBytes = 4096;

constexpr uint32_t kFlagRvvEnabled = 1u << 0;
constexpr uint32_t kFlagEnableRegMapping = 1u << 1;
constexpr uint32_t kFlagAllowDispatch = 1u << 2;
constexpr uint32_t kFlagTier2Optimized = 1u << 3;
constexpr uint32_t kFlagSsdtsoActive = 1u << 4;

struct DiskCacheHeader {
  uint8_t magic[4];
  uint32_t abi_version;
  uint32_t rva23_caps_mask;
  uint32_t flags;
  uint64_t guest_module_hash;
  uint64_t guest_rel_offset;
  uint32_t guest_size;
  uint32_t code_size;
  uint32_t disk_reloc_count;
  uint32_t recovery_count;
  uint64_t guest_code_hash;
  uint64_t payload_checksum;
};
static_assert(sizeof(DiskCacheHeader) == 64);

struct DiskCacheRelocEntry {
  uint32_t slot_offset;
  uint8_t kind;
  uint8_t reserved0;
  uint16_t reserved1;
  uint32_t symbol_or_aux;
  uint32_t reserved2;
  int64_t addend;
};
static_assert(sizeof(DiskCacheRelocEntry) == 24);

struct DiskCacheRecoveryEntry {
  uint32_t fault_pc;
  uint32_t recovery_pc;
};
static_assert(sizeof(DiskCacheRecoveryEntry) == 8);

constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

uint64_t Fnv1aUpdate(uint64_t hash, const void* data, size_t size) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < size; ++i) {
    hash ^= static_cast<uint64_t>(bytes[i]);
    hash *= kFnv1aPrime;
  }
  return hash;
}

uint64_t Fnv1aBytes(const void* data, size_t size) {
  return Fnv1aUpdate(kFnv1aOffsetBasis, data, size);
}

bool IsHostRvv128Enabled() {
  return device_arch_info::GetRiscv64Capabilities().SupportsRvv128();
}

bool IsA64ControlFlowTerminator(uint32_t insn) {
  // Unconditional branch (B / BL): op[30:26] == 00101
  if ((insn & 0x7c000000u) == 0x14000000u) {
    return true;
  }
  // Conditional branch (B.cond): op[31:24] == 01010100
  if ((insn & 0xff000000u) == 0x54000000u) {
    return true;
  }
  // Compare & branch (CBZ / CBNZ): op[30:25] == 011010
  if ((insn & 0x7e000000u) == 0x34000000u) {
    return true;
  }
  // Test & branch (TBZ / TBNZ): op[30:25] == 011011
  if ((insn & 0x7e000000u) == 0x36000000u) {
    return true;
  }
  // Unconditional branch register (BR / BLR / RET / ERET / DRPS):
  // op[31:25] == 1101011
  if ((insn & 0xfe000000u) == 0xd6000000u) {
    return true;
  }
  // Exception generation (SVC / HVC / SMC / BRK / HLT):
  // op[31:24] == 11010100
  if ((insn & 0xff000000u) == 0xd4000000u) {
    return true;
  }
  return false;
}

uint64_t HashAnonymousGuestBlockPrefix(GuestAddr start_pc) {
  // Hash up to 16 A64 instructions (64 bytes) starting at start_pc, stopping
  // after the first control-flow terminator or at the end of the current 4 KiB
  // page so short anonymous code buffers (e.g. unit tests) never read past
  // their allocation and yield identical keys across ASLR shifts.
  constexpr uint32_t kMaxPrefixInsns = 16;
  const GuestAddr page_end = (start_pc & ~GuestAddr{0xfff}) + GuestAddr{0x1000};
  uint64_t hash = Fnv1aUpdate(kFnv1aOffsetBasis, "anon-a64", 8);
  GuestAddr cur = start_pc;
  for (uint32_t i = 0; i < kMaxPrefixInsns; ++i) {
    if (cur + 4 > page_end) {
      break;
    }
    uint32_t insn = 0;
    std::memcpy(&insn, ToHostAddr<const void>(cur), sizeof(insn));
    hash = Fnv1aUpdate(hash, &insn, sizeof(insn));
    cur += 4;
    if (IsA64ControlFlowTerminator(insn)) {
      break;
    }
  }
  return hash;
}

bool EnsureDirectoryExists(const std::string& path) {
  if (path.empty()) {
    return false;
  }
  struct stat st {};
  if (stat(path.c_str(), &st) == 0) {
    return S_ISDIR(st.st_mode);
  }
  // Recursively create parent directories.
  std::string current;
  size_t pos = 0;
  if (path[0] == '/') {
    current = "/";
    pos = 1;
  }
  while (pos <= path.size()) {
    size_t slash = path.find('/', pos);
    std::string part =
        (slash == std::string::npos) ? path.substr(pos) : path.substr(pos, slash - pos);
    if (!part.empty()) {
      if (!current.empty() && current.back() != '/') {
        current.push_back('/');
      }
      current += part;
      if (mkdir(current.c_str(), 0700) != 0 && errno != EEXIST) {
        return false;
      }
    }
    if (slash == std::string::npos) {
      break;
    }
    pos = slash + 1;
  }
  if (stat(path.c_str(), &st) != 0) {
    return false;
  }
  return S_ISDIR(st.st_mode);
}

bool WriteAll(int fd, const void* data, size_t size) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t written = 0;
  while (written < size) {
    ssize_t n = write(fd, ptr + written, size - written);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    written += static_cast<size_t>(n);
  }
  return true;
}

class ScopedMappedFile {
 public:
  ScopedMappedFile() = default;
  ~ScopedMappedFile() { Reset(); }

  ScopedMappedFile(const ScopedMappedFile&) = delete;
  ScopedMappedFile& operator=(const ScopedMappedFile&) = delete;

  bool OpenReadOnly(const std::string& path) {
    Reset();
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        static_cast<size_t>(st.st_size) > kMaxCacheFileBytes) {
      close(fd);
      return false;
    }
    const size_t size = static_cast<size_t>(st.st_size);
    void* addr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (addr == MAP_FAILED) {
      return false;
    }
    data_ = static_cast<const uint8_t*>(addr);
    size_ = size;
    return true;
  }

  void Reset() {
    if (data_ != nullptr && size_ > 0) {
      munmap(const_cast<uint8_t*>(data_), size_);
    }
    data_ = nullptr;
    size_ = 0;
  }

  [[nodiscard]] const uint8_t* data() const { return data_; }
  [[nodiscard]] size_t size() const { return size_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

bool ResolveHostSymbol(DiskRelocSymbol sym, uint64_t* out_addr) {
  switch (sym) {
    case DiskRelocSymbol::kEntryExitGeneratedCode:
      *out_addr = static_cast<uint64_t>(kEntryExitGeneratedCode);
      return true;
    case DiskRelocSymbol::kTranslationCacheMainTablePtr:
      *out_addr = reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->main_table_ptr());
      return true;
    case DiskRelocSymbol::kInterpretSingleInsn:
      *out_addr = reinterpret_cast<uint64_t>(&berberis_InterpretSingleInsn);
      return true;
    case DiskRelocSymbol::kInvalidateGuestCacheLine:
      *out_addr = reinterpret_cast<uint64_t>(&berberis_InvalidateGuestCacheLine);
      return true;
    case DiskRelocSymbol::kInvalidateAllGuestCode:
      *out_addr = reinterpret_cast<uint64_t>(&berberis_InvalidateAllGuestCode);
      return true;
    case DiskRelocSymbol::kCryptoAese:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAese);
      return true;
    case DiskRelocSymbol::kCryptoAesd:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAesd);
      return true;
    case DiskRelocSymbol::kCryptoAesmc:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAesmc);
      return true;
    case DiskRelocSymbol::kCryptoAesimc:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAesimc);
      return true;
    case DiskRelocSymbol::kCryptoPmull8:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoPmull8);
      return true;
    case DiskRelocSymbol::kCryptoPmull64:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoPmull64);
      return true;
    case DiskRelocSymbol::kCryptoSha256H:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256H);
      return true;
    case DiskRelocSymbol::kCryptoSha256H2:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256H2);
      return true;
    case DiskRelocSymbol::kCryptoSha256Su0:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256Su0);
      return true;
    case DiskRelocSymbol::kCryptoSha256Su1:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256Su1);
      return true;
    case DiskRelocSymbol::kCryptoSha1C:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1C);
      return true;
    case DiskRelocSymbol::kCryptoSha1P:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1P);
      return true;
    case DiskRelocSymbol::kCryptoSha1M:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1M);
      return true;
    case DiskRelocSymbol::kCryptoSha1Su0:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1Su0);
      return true;
    case DiskRelocSymbol::kCryptoSha1H:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1H);
      return true;
    case DiskRelocSymbol::kCryptoSha1Su1:
      *out_addr = reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1Su1);
      return true;
    case DiskRelocSymbol::kIndirectPicTablePtr:
      *out_addr = reinterpret_cast<uint64_t>(IndirectBranchPicTable::GetInstance()->sites_ptr());
      return true;
    case DiskRelocSymbol::kResolveIndirectPicMiss:
      *out_addr = reinterpret_cast<uint64_t>(&berberis_ResolveIndirectPicMiss);
      return true;
    case DiskRelocSymbol::kTier2CounterTablePtr:
      *out_addr = reinterpret_cast<uint64_t>(Tier2Worker::GetInstance()->counters_ptr());
      return true;
    case DiskRelocSymbol::kEntryHandleLiteCounterThresholdReached:
      *out_addr = reinterpret_cast<uint64_t>(&berberis_entry_HandleLiteCounterThresholdReached);
      return true;
    case DiskRelocSymbol::kNone:
      return false;
  }
  return false;
}

uint64_t ComputePayloadChecksum(const DiskCacheHeader& hdr,
                                const uint8_t* code,
                                size_t code_size,
                                const DiskCacheRelocEntry* relocs,
                                size_t reloc_count,
                                const DiskCacheRecoveryEntry* recoveries,
                                size_t recovery_count) {
  DiskCacheHeader copy = hdr;
  copy.payload_checksum = 0;
  uint64_t h = Fnv1aUpdate(kFnv1aOffsetBasis, &copy, sizeof(copy));
  h = Fnv1aUpdate(h, code, code_size);
  if (reloc_count > 0) {
    h = Fnv1aUpdate(h, relocs, reloc_count * sizeof(DiskCacheRelocEntry));
  }
  if (recovery_count > 0) {
    h = Fnv1aUpdate(h, recoveries, recovery_count * sizeof(DiskCacheRecoveryEntry));
  }
  return h;
}

}  // namespace

DiskTranslationCache* DiskTranslationCache::GetInstance() {
  static DiskTranslationCache* instance = new DiskTranslationCache();
  return instance;
}

DiskTranslationCache::DiskTranslationCache() {
  ReloadConfigLocked();
}

void DiskTranslationCache::ReloadConfigLocked() {
  enabled_ = false;
  cache_dir_.clear();
  vma_cache_loaded_ = false;
  vmas_.clear();
  file_hash_cache_.clear();
  tracked_ranges_.clear();

  const char* disable = std::getenv("NANDINA_DISK_CACHE");
  if (disable != nullptr && std::strcmp(disable, "0") == 0) {
    return;
  }
  const char* dir = std::getenv("NANDINA_CACHE_DIR");
#if defined(__BIONIC__)
  if (dir == nullptr || dir[0] == '\0') {
    dir = kDefaultAndroidCacheDir;
  }
#endif
  if (dir == nullptr || dir[0] == '\0') {
    return;
  }
  if (!EnsureDirectoryExists(dir)) {
    return;
  }
  cache_dir_ = dir;
  while (cache_dir_.size() > 1 && cache_dir_.back() == '/') {
    cache_dir_.pop_back();
  }
  enabled_ = true;
}

bool DiskTranslationCache::IsEnabled() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return enabled_;
}

std::string DiskTranslationCache::CacheDir() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return cache_dir_;
}

void DiskTranslationCache::RefreshConfigForTesting() {
  std::lock_guard<std::mutex> lock(mutex_);
  ReloadConfigLocked();
}

DiskTranslationCache::Stats DiskTranslationCache::GetStats() const {
  return Stats{
      .hits = hits_.load(std::memory_order_relaxed),
      .misses = misses_.load(std::memory_order_relaxed),
      .stores = stores_.load(std::memory_order_relaxed),
      .rejections = rejections_.load(std::memory_order_relaxed),
      .invalidations = invalidations_.load(std::memory_order_relaxed),
      .tier2_hits = tier2_hits_.load(std::memory_order_relaxed),
      .tier2_stores = tier2_stores_.load(std::memory_order_relaxed),
      .mmap_restores = mmap_restores_.load(std::memory_order_relaxed),
  };
}

void DiskTranslationCache::ResetStatsForTesting() {
  hits_.store(0, std::memory_order_relaxed);
  misses_.store(0, std::memory_order_relaxed);
  stores_.store(0, std::memory_order_relaxed);
  rejections_.store(0, std::memory_order_relaxed);
  invalidations_.store(0, std::memory_order_relaxed);
  tier2_hits_.store(0, std::memory_order_relaxed);
  tier2_stores_.store(0, std::memory_order_relaxed);
  mmap_restores_.store(0, std::memory_order_relaxed);
}

bool DiskTranslationCache::TryReadElfBuildId(const std::string& path,
                                             std::vector<uint8_t>* out_build_id) {
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }
  Elf64_Ehdr ehdr{};
  if (pread(fd, &ehdr, sizeof(ehdr), 0) != static_cast<ssize_t>(sizeof(ehdr)) ||
      std::memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0 ||
      ehdr.e_ident[EI_CLASS] != ELFCLASS64 ||
      ehdr.e_phentsize < sizeof(Elf64_Phdr) || ehdr.e_phnum == 0 || ehdr.e_phnum > 64) {
    close(fd);
    return false;
  }

  for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
    Elf64_Phdr phdr{};
    const off_t ph_off =
        static_cast<off_t>(ehdr.e_phoff + static_cast<uint64_t>(i) * ehdr.e_phentsize);
    if (pread(fd, &phdr, sizeof(phdr), ph_off) != static_cast<ssize_t>(sizeof(phdr))) {
      continue;
    }
    if (phdr.p_type != PT_NOTE || phdr.p_filesz < sizeof(Elf64_Nhdr) || phdr.p_filesz > 65536) {
      continue;
    }
    std::vector<uint8_t> note_buf(static_cast<size_t>(phdr.p_filesz));
    if (pread(fd, note_buf.data(), note_buf.size(), static_cast<off_t>(phdr.p_offset)) !=
        static_cast<ssize_t>(note_buf.size())) {
      continue;
    }
    size_t pos = 0;
    while (pos + sizeof(Elf64_Nhdr) <= note_buf.size()) {
      Elf64_Nhdr nhdr{};
      std::memcpy(&nhdr, note_buf.data() + pos, sizeof(nhdr));
      pos += sizeof(nhdr);
      const size_t name_aligned = (static_cast<size_t>(nhdr.n_namesz) + 3u) & ~size_t{3u};
      const size_t desc_aligned = (static_cast<size_t>(nhdr.n_descsz) + 3u) & ~size_t{3u};
      if (pos + name_aligned + desc_aligned > note_buf.size()) {
        break;
      }
      if (nhdr.n_type == NT_GNU_BUILD_ID && nhdr.n_namesz == 4 && nhdr.n_descsz > 0 &&
          std::memcmp(note_buf.data() + pos, "GNU\0", 4) == 0) {
        if (out_build_id != nullptr) {
          const uint8_t* desc = note_buf.data() + pos + name_aligned;
          out_build_id->assign(desc, desc + nhdr.n_descsz);
        }
        close(fd);
        return true;
      }
      pos += name_aligned + desc_aligned;
    }
  }

  close(fd);
  return false;
}

uint64_t DiskTranslationCache::ComputeFileModuleHashLocked(const std::string& path) {
  auto it = file_hash_cache_.find(path);
  if (it != file_hash_cache_.end()) {
    return it->second;
  }
  // Prefer guest ELF NT_GNU_BUILD_ID as the canonical module key so identical
  // builds share PGO caches regardless of installation path or mtime.
  std::vector<uint8_t> build_id;
  if (TryReadElfBuildId(path, &build_id) && !build_id.empty()) {
    uint64_t h = Fnv1aUpdate(kFnv1aOffsetBasis, "elf-build-id", 12);
    h = Fnv1aUpdate(h, build_id.data(), build_id.size());
    file_hash_cache_[path] = h;
    return h;
  }

  uint64_t h = Fnv1aUpdate(kFnv1aOffsetBasis, path.data(), path.size());
  struct stat st {};
  if (stat(path.c_str(), &st) == 0) {
    uint64_t meta[4] = {
        static_cast<uint64_t>(st.st_size),
        static_cast<uint64_t>(st.st_ino),
        static_cast<uint64_t>(st.st_mtim.tv_sec),
        static_cast<uint64_t>(st.st_mtim.tv_nsec),
    };
    h = Fnv1aUpdate(h, meta, sizeof(meta));
  }
  int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    uint8_t buf[4096];
    ssize_t n = read(fd, buf, sizeof(buf));
    if (n > 0) {
      h = Fnv1aUpdate(h, buf, static_cast<size_t>(n));
    }
    close(fd);
  }
  file_hash_cache_[path] = h;
  return h;
}

void DiskTranslationCache::RefreshVmaCacheLocked() {
  vmas_.clear();
  vma_cache_loaded_ = true;

  FILE* fp = std::fopen("/proc/self/maps", "r");
  if (!fp) {
    return;
  }
  char line[1024];
  while (std::fgets(line, sizeof(line), fp) != nullptr) {
    unsigned long long start = 0;
    unsigned long long end = 0;
    unsigned long long offset = 0;
    char perms[8] = {};
    int path_pos = 0;
    if (std::sscanf(line,
                    "%llx-%llx %7s %llx %*x:%*x %*u %n",
                    &start,
                    &end,
                    perms,
                    &offset,
                    &path_pos) < 4) {
      continue;
    }
    if (path_pos <= 0) {
      continue;
    }
    const char* raw_path = line + path_pos;
    while (*raw_path == ' ' || *raw_path == '\t') {
      ++raw_path;
    }
    if (raw_path[0] != '/') {
      continue;
    }
    std::string path(raw_path);
    while (!path.empty() && (path.back() == '\n' || path.back() == '\r')) {
      path.pop_back();
    }
    if (path.empty()) {
      continue;
    }
    // Skip deleted mappings and memfd mappings.
    if (path.find(" (deleted)") != std::string::npos ||
        path.rfind("/memfd:", 0) == 0) {
      continue;
    }
    VmaInfo vma;
    vma.start = static_cast<uint64_t>(start);
    vma.end = static_cast<uint64_t>(end);
    vma.file_offset = static_cast<uint64_t>(offset);
    vma.module_hash = ComputeFileModuleHashLocked(path);
    vma.file_backed = true;
    vmas_.push_back(vma);
  }
  std::fclose(fp);
}

bool DiskTranslationCache::LookupFileBackedVmaLocked(GuestAddr pc, VmaInfo* out_vma) {
  auto find_in_vmas = [this, pc, out_vma]() -> bool {
    const uint64_t addr = static_cast<uint64_t>(pc);
    for (const auto& vma : vmas_) {
      if (addr >= vma.start && addr < vma.end) {
        *out_vma = vma;
        return true;
      }
    }
    return false;
  };
  if (!vma_cache_loaded_) {
    RefreshVmaCacheLocked();
  }
  if (find_in_vmas()) {
    return true;
  }
  // Refresh once on miss in case a shared library or executable was just mapped.
  RefreshVmaCacheLocked();
  return find_in_vmas();
}

DiskTranslationCache::CacheKey DiskTranslationCache::BuildCacheKeyLocked(
    GuestAddr start_pc, bool enable_reg_mapping, bool allow_dispatch, bool is_tier2) {
  const auto& caps = device_arch_info::GetRiscv64Capabilities();
  CacheKey key;
  key.abi_version = kNandinaDiskCacheAbiVersion;
  key.rva23_caps_mask = caps.ToBitmask();
  key.flags = 0;
  if (IsHostRvv128Enabled()) {
    key.flags |= kFlagRvvEnabled;
  }
  if (enable_reg_mapping) {
    key.flags |= kFlagEnableRegMapping;
  }
  if (allow_dispatch) {
    key.flags |= kFlagAllowDispatch;
  }
  if (is_tier2) {
    key.flags |= kFlagTier2Optimized;
  }
  if (caps.SupportsTso()) {
    key.flags |= kFlagSsdtsoActive;
  }

  VmaInfo vma;
  if (LookupFileBackedVmaLocked(start_pc, &vma) && vma.file_backed) {
    key.module_hash = vma.module_hash;
    key.rel_offset = (static_cast<uint64_t>(start_pc) - vma.start) + vma.file_offset;
  } else {
    key.module_hash = HashAnonymousGuestBlockPrefix(start_pc);
    key.rel_offset = 0;
  }
  return key;
}

std::string DiskTranslationCache::BuildEntryPathLocked(const CacheKey& key) const {
  uint64_t fields[5] = {
      key.module_hash,
      key.rel_offset,
      static_cast<uint64_t>(key.abi_version),
      static_cast<uint64_t>(key.rva23_caps_mask),
      static_cast<uint64_t>(key.flags),
  };
  uint64_t digest_a = Fnv1aBytes(fields, sizeof(fields));
  uint64_t digest_b = Fnv1aUpdate(digest_a ^ 0x9e3779b97f4a7c15ULL, fields, sizeof(fields));
  char name[64];
  std::snprintf(name,
                sizeof(name),
                "/%016llx_%016llx.njit",
                static_cast<unsigned long long>(digest_a),
                static_cast<unsigned long long>(digest_b));
  return cache_dir_ + name;
}

void DiskTranslationCache::TrackEntryLocked(GuestAddr start_pc,
                                            uint32_t guest_size,
                                            const std::string& path) {
  const GuestAddr end_pc = start_pc + guest_size;
  for (auto& r : tracked_ranges_) {
    if (r.start == start_pc && r.end == end_pc && r.file_path == path) {
      return;
    }
  }
  tracked_ranges_.push_back(TrackedRange{start_pc, end_pc, path});
}

std::string DiskTranslationCache::ComputeEntryPathForTesting(GuestAddr start_pc,
                                                             bool enable_reg_mapping,
                                                             bool allow_dispatch,
                                                             bool is_tier2) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!enabled_) {
    return "";
  }
  CacheKey key = BuildCacheKeyLocked(start_pc, enable_reg_mapping, allow_dispatch, is_tier2);
  return BuildEntryPathLocked(key);
}

bool DiskTranslationCache::TryLoad(GuestAddr start_pc,
                                   bool enable_reg_mapping,
                                   bool allow_dispatch,
                                   MachineCode* out_mc,
                                   uint32_t* out_guest_size,
                                   bool* out_is_tier2) {
  // Prefer pre-optimized Tier-2 PGO entry at startup when present.
  if (TryLoadTier(start_pc, enable_reg_mapping, allow_dispatch, /*is_tier2=*/true, out_mc,
                  out_guest_size)) {
    if (out_is_tier2 != nullptr) {
      *out_is_tier2 = true;
    }
    return true;
  }
  if (TryLoadTier(start_pc, enable_reg_mapping, allow_dispatch, /*is_tier2=*/false, out_mc,
                  out_guest_size)) {
    if (out_is_tier2 != nullptr) {
      *out_is_tier2 = false;
    }
    return true;
  }
  if (out_is_tier2 != nullptr) {
    *out_is_tier2 = false;
  }
  return false;
}

bool DiskTranslationCache::TryLoadTier(GuestAddr start_pc,
                                       bool enable_reg_mapping,
                                       bool allow_dispatch,
                                       bool is_tier2,
                                       MachineCode* out_mc,
                                       uint32_t* out_guest_size) {
  CacheKey key;
  std::string path;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) {
      return false;
    }
    key = BuildCacheKeyLocked(start_pc, enable_reg_mapping, allow_dispatch, is_tier2);
    path = BuildEntryPathLocked(key);
  }

  ScopedMappedFile mapped;
  if (!mapped.OpenReadOnly(path)) {
    if (!is_tier2) {
      misses_.fetch_add(1, std::memory_order_relaxed);
    }
    return false;
  }

  auto reject = [&]() -> bool {
    rejections_.fetch_add(1, std::memory_order_relaxed);
    return false;
  };

  if (mapped.size() < sizeof(DiskCacheHeader)) {
    return reject();
  }

  DiskCacheHeader hdr {};
  std::memcpy(&hdr, mapped.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, kDiskCacheMagic, sizeof(kDiskCacheMagic)) != 0 ||
      hdr.abi_version != key.abi_version ||
      hdr.rva23_caps_mask != key.rva23_caps_mask ||
      hdr.flags != key.flags ||
      hdr.guest_module_hash != key.module_hash ||
      hdr.guest_rel_offset != key.rel_offset) {
    return reject();
  }

  if (hdr.guest_size == 0 || (hdr.guest_size % 4) != 0 || hdr.guest_size > kMaxCachedGuestBytes ||
      hdr.code_size == 0 || (hdr.code_size % 4) != 0) {
    return reject();
  }

  const size_t relocs_bytes =
      static_cast<size_t>(hdr.disk_reloc_count) * sizeof(DiskCacheRelocEntry);
  const size_t recoveries_bytes =
      static_cast<size_t>(hdr.recovery_count) * sizeof(DiskCacheRecoveryEntry);
  if (relocs_bytes / sizeof(DiskCacheRelocEntry) != hdr.disk_reloc_count ||
      recoveries_bytes / sizeof(DiskCacheRecoveryEntry) != hdr.recovery_count) {
    return reject();
  }

  const size_t expected_size =
      sizeof(DiskCacheHeader) + static_cast<size_t>(hdr.code_size) + relocs_bytes + recoveries_bytes;
  if (mapped.size() != expected_size) {
    return reject();
  }

  const uint8_t* code_ptr = mapped.data() + sizeof(DiskCacheHeader);
  const auto* relocs_ptr =
      reinterpret_cast<const DiskCacheRelocEntry*>(code_ptr + hdr.code_size);
  const auto* recoveries_ptr =
      reinterpret_cast<const DiskCacheRecoveryEntry*>(code_ptr + hdr.code_size + relocs_bytes);

  const uint64_t expected_checksum = ComputePayloadChecksum(hdr,
                                                            code_ptr,
                                                            hdr.code_size,
                                                            relocs_ptr,
                                                            hdr.disk_reloc_count,
                                                            recoveries_ptr,
                                                            hdr.recovery_count);
  if (expected_checksum != hdr.payload_checksum) {
    return reject();
  }

  // Verify the live guest instruction bytes at [start_pc, start_pc + guest_size)
  // match the cached guest_code_hash before hydrating.
  GuestMapShadow* shadow = GuestMapShadow::GetInstance();
  for (uint32_t off = 0; off < hdr.guest_size; off += 4) {
    if (!shadow->IsExecutable(start_pc + off, 4)) {
      return reject();
    }
  }
  const uint64_t live_guest_hash =
      Fnv1aBytes(ToHostAddr<const void>(start_pc), hdr.guest_size);
  if (live_guest_hash != hdr.guest_code_hash) {
    return reject();
  }

  // Copy machine code into a local buffer and apply all symbolic relocations
  // for this process / ASLR base.
  std::vector<uint8_t> patched_code(code_ptr, code_ptr + hdr.code_size);
  for (uint32_t i = 0; i < hdr.disk_reloc_count; ++i) {
    DiskCacheRelocEntry rel {};
    std::memcpy(&rel, relocs_ptr + i, sizeof(rel));
    if ((rel.slot_offset % 8) != 0 ||
        static_cast<size_t>(rel.slot_offset) + sizeof(uint64_t) > patched_code.size()) {
      return reject();
    }

    uint64_t target_value = 0;
    switch (static_cast<DiskRelocKind>(rel.kind)) {
      case DiskRelocKind::kHostSymbol: {
        uint64_t sym_addr = 0;
        if (!ResolveHostSymbol(static_cast<DiskRelocSymbol>(rel.symbol_or_aux), &sym_addr)) {
          return reject();
        }
        target_value = sym_addr + static_cast<uint64_t>(rel.addend);
        break;
      }
      case DiskRelocKind::kGuestAddr: {
        target_value = static_cast<uint64_t>(start_pc) + static_cast<uint64_t>(rel.addend);
        break;
      }
      case DiskRelocKind::kGuestPageAddr: {
        const uint64_t insn_pc =
            static_cast<uint64_t>(start_pc) + static_cast<uint64_t>(rel.symbol_or_aux);
        target_value = (insn_pc & ~uint64_t{0xfff}) + static_cast<uint64_t>(rel.addend);
        break;
      }
      case DiskRelocKind::kTranslationCacheSlot: {
        const GuestAddr target_pc = static_cast<GuestAddr>(
            static_cast<uint64_t>(start_pc) + static_cast<uint64_t>(rel.addend));
        if ((target_pc & GuestAddr{0xffff'0000'0000'0000U}) != 0) {
          return reject();
        }
        target_value =
            reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->GetHostCodePtr(target_pc));
        break;
      }
      default:
        return reject();
    }

    std::memcpy(patched_code.data() + rel.slot_offset, &target_value, sizeof(target_value));
  }

  for (uint32_t i = 0; i < hdr.recovery_count; ++i) {
    DiskCacheRecoveryEntry rec {};
    std::memcpy(&rec, recoveries_ptr + i, sizeof(rec));
    if (rec.fault_pc >= hdr.code_size || rec.recovery_pc >= hdr.code_size) {
      return reject();
    }
  }

  out_mc->AddSequence(patched_code.data(), static_cast<uint32_t>(patched_code.size()));
  for (uint32_t i = 0; i < hdr.recovery_count; ++i) {
    DiskCacheRecoveryEntry rec {};
    std::memcpy(&rec, recoveries_ptr + i, sizeof(rec));
    out_mc->AddRelocation(
        0, RelocationType::RelocRecoveryPoint, rec.fault_pc, static_cast<intptr_t>(rec.recovery_pc));
  }
  out_mc->set_disk_cacheable(true);

  if (out_guest_size != nullptr) {
    *out_guest_size = hdr.guest_size;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    TrackEntryLocked(start_pc, hdr.guest_size, path);
  }
  hits_.fetch_add(1, std::memory_order_relaxed);
  mmap_restores_.fetch_add(1, std::memory_order_relaxed);
  BootProfiler::GetInstance()->AddDiskCacheHit(/*mmap_restored=*/true);
  if (is_tier2) {
    tier2_hits_.fetch_add(1, std::memory_order_relaxed);
  }
  return true;
}

bool DiskTranslationCache::Store(GuestAddr start_pc,
                                 uint32_t guest_size,
                                 bool enable_reg_mapping,
                                 bool allow_dispatch,
                                 const MachineCode& mc,
                                 bool is_tier2) {
  if (!mc.disk_cacheable() || guest_size == 0 || (guest_size % 4) != 0 ||
      guest_size > kMaxCachedGuestBytes || mc.install_size() == 0 ||
      (mc.install_size() % 4) != 0) {
    return false;
  }

  CacheKey key;
  std::string final_path;
  std::string dir;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) {
      return false;
    }
    key = BuildCacheKeyLocked(start_pc, enable_reg_mapping, allow_dispatch, is_tier2);
    final_path = BuildEntryPathLocked(key);
    dir = cache_dir_;
  }

  // Only cache regions whose MachineCode relocations are exclusively
  // position-independent RelocRecoveryPoint records.
  std::vector<DiskCacheRecoveryEntry> recoveries;
  recoveries.reserve(mc.relocations().size());
  for (const auto& rel : mc.relocations()) {
    if (rel.type != RelocationType::RelocRecoveryPoint) {
      return false;
    }
    if (rel.pc >= mc.install_size() || rel.data < 0 ||
        static_cast<uint64_t>(rel.data) >= mc.install_size()) {
      return false;
    }
    recoveries.push_back(DiskCacheRecoveryEntry{
        rel.pc,
        static_cast<uint32_t>(rel.data),
    });
  }

  // Copy machine code and scrub every relocation literal slot to zero so zero
  // raw ASLR host or guest pointers are ever persisted to disk.
  std::vector<uint8_t> scrubbed_code(mc.code_data(), mc.code_data() + mc.install_size());
  std::vector<DiskCacheRelocEntry> disk_relocs;
  disk_relocs.reserve(mc.disk_relocations().size());
  for (const auto& rel : mc.disk_relocations()) {
    if ((rel.slot_offset % 8) != 0 ||
        static_cast<size_t>(rel.slot_offset) + sizeof(uint64_t) > scrubbed_code.size()) {
      return false;
    }
    uint64_t zero = 0;
    std::memcpy(scrubbed_code.data() + rel.slot_offset, &zero, sizeof(zero));
    disk_relocs.push_back(DiskCacheRelocEntry{
        rel.slot_offset,
        static_cast<uint8_t>(rel.kind),
        0,
        0,
        rel.symbol_or_aux,
        0,
        rel.addend,
    });
  }

  DiskCacheHeader hdr {};
  std::memcpy(hdr.magic, kDiskCacheMagic, sizeof(kDiskCacheMagic));
  hdr.abi_version = key.abi_version;
  hdr.rva23_caps_mask = key.rva23_caps_mask;
  hdr.flags = key.flags;
  hdr.guest_module_hash = key.module_hash;
  hdr.guest_rel_offset = key.rel_offset;
  hdr.guest_size = guest_size;
  hdr.code_size = static_cast<uint32_t>(scrubbed_code.size());
  hdr.disk_reloc_count = static_cast<uint32_t>(disk_relocs.size());
  hdr.recovery_count = static_cast<uint32_t>(recoveries.size());
  hdr.guest_code_hash = Fnv1aBytes(ToHostAddr<const void>(start_pc), guest_size);
  hdr.payload_checksum = ComputePayloadChecksum(hdr,
                                                scrubbed_code.data(),
                                                scrubbed_code.size(),
                                                disk_relocs.data(),
                                                disk_relocs.size(),
                                                recoveries.data(),
                                                recoveries.size());

  const uint64_t seq = temp_seq_.fetch_add(1, std::memory_order_relaxed);
  char tmp_name[96];
  std::snprintf(tmp_name,
                sizeof(tmp_name),
                "/.tmp.%ld.%llu",
                static_cast<long>(getpid()),
                static_cast<unsigned long long>(seq));
  const std::string tmp_path = dir + tmp_name;

  int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0) {
    return false;
  }

  bool ok = WriteAll(fd, &hdr, sizeof(hdr)) &&
            WriteAll(fd, scrubbed_code.data(), scrubbed_code.size()) &&
            (disk_relocs.empty() ||
             WriteAll(fd, disk_relocs.data(), disk_relocs.size() * sizeof(DiskCacheRelocEntry))) &&
            (recoveries.empty() ||
             WriteAll(fd, recoveries.data(), recoveries.size() * sizeof(DiskCacheRecoveryEntry)));
  if (close(fd) != 0) {
    ok = false;
  }

  if (!ok || rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    unlink(tmp_path.c_str());
    return false;
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    TrackEntryLocked(start_pc, guest_size, final_path);
  }
  stores_.fetch_add(1, std::memory_order_relaxed);
  if (is_tier2) {
    tier2_stores_.fetch_add(1, std::memory_order_relaxed);
  }
  return true;
}

void DiskTranslationCache::InvalidateGuestRange(GuestAddr start, GuestAddr end) {
  std::vector<std::string> to_unlink;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!enabled_) {
      return;
    }
    // Refresh VMA mapping metadata on next lookup since mprotect/munmap may
    // have changed guest mappings.
    vma_cache_loaded_ = false;
    auto it = tracked_ranges_.begin();
    while (it != tracked_ranges_.end()) {
      if (it->start < end && start < it->end) {
        to_unlink.push_back(it->file_path);
        it = tracked_ranges_.erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto& path : to_unlink) {
    if (unlink(path.c_str()) == 0) {
      invalidations_.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

}  // namespace berberis
