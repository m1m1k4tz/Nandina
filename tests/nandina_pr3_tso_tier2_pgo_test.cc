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
#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/config_globals.h"
#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/disk_translation_cache.h"
#include "berberis/runtime/tier2_worker.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "lite_translator/arm64_to_riscv64/stack_frame_fsm.h"

namespace berberis {

namespace {

#if defined(__riscv) && (__riscv_xlen == 64)

constexpr uint32_t kArm64Ret = 0xd65f'03c0u;
constexpr uint32_t kArm64DmbSy = 0xd503'3fbfu;

constexpr uint32_t EncAddSubImm64(bool is_sub, bool set_flags, uint32_t imm12, uint8_t rn,
                                  uint8_t rd) {
  return (1u << 31) | (uint32_t{is_sub} << 30) | (uint32_t{set_flags} << 29) |
         (0b100010u << 23) | ((imm12 & 0xfffu) << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncAddShifted64(uint8_t rm, uint8_t imm6, uint8_t rn, uint8_t rd) {
  return (1u << 31) | (0b01011u << 24) | (uint32_t{rm} << 16) | ((imm6 & 0x3fu) << 10) |
         (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncLdar64(uint8_t rt, uint8_t rn) {
  return 0xc8df'fc00u | (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncStlr64(uint8_t rt, uint8_t rn) {
  return 0xc89f'fc00u | (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncStrUoff64(uint8_t rt, uint8_t rn, uint32_t uimm12) {
  return 0xf900'0000u | ((uimm12 & 0xfffu) << 10) | (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncBranchCond(uint8_t cond, int32_t insn_offset) {
  return 0x5400'0000u | ((static_cast<uint32_t>(insn_offset) & 0x7ffffu) << 5) | (cond & 0xfu);
}

constexpr uint32_t EncBl(int32_t insn_offset) {
  return 0x9400'0000u | (static_cast<uint32_t>(insn_offset) & 0x03ff'ffffu);
}

// Counts RV64 `fence` instructions (opcode 0b0001111, funct3 == 0) in MachineCode.
size_t CountRv64FenceInsns(const MachineCode& mc) {
  size_t count = 0;
  const uint8_t* data = mc.code_data();
  for (uint32_t off = 0; off + 4 <= mc.install_size(); off += 4) {
    uint32_t w = 0;
    std::memcpy(&w, data + off, sizeof(w));
    if ((w & 0x0000'707fu) == 0x0000'000fu) {
      ++count;
    }
  }
  return count;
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
    char tmpl[] = "/tmp/nandina_pr3_pgo_test_XXXXXX";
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
        unlink((path_ + "/" + ent->d_name).c_str());
      }
      closedir(dir);
    }
    rmdir(path_.c_str());
  }
  const std::string& path() const { return path_; }

 private:
  std::string path_;
};

// Writes a minimal valid ELF64 file with a PT_NOTE NT_GNU_BUILD_ID segment and
// a page-aligned code page at offset 4096 containing `guest_code`.
bool WriteMinimalElfWithBuildId(const std::string& path,
                                const std::vector<uint8_t>& build_id,
                                const std::vector<uint32_t>& guest_code) {
  std::vector<uint8_t> image(8192, 0);

  Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, ELFMAG, SELFMAG);
  ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  ehdr.e_ident[EI_DATA] = ELFDATA2LSB;
  ehdr.e_ident[EI_VERSION] = EV_CURRENT;
  ehdr.e_type = ET_DYN;
  ehdr.e_machine = EM_AARCH64;
  ehdr.e_version = EV_CURRENT;
  ehdr.e_phoff = sizeof(Elf64_Ehdr);
  ehdr.e_ehsize = sizeof(Elf64_Ehdr);
  ehdr.e_phentsize = sizeof(Elf64_Phdr);
  ehdr.e_phnum = 2;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));

  const size_t note_off = 256;
  Elf64_Nhdr nhdr{};
  nhdr.n_namesz = 4;
  nhdr.n_descsz = static_cast<Elf64_Word>(build_id.size());
  nhdr.n_type = NT_GNU_BUILD_ID;
  std::memcpy(image.data() + note_off, &nhdr, sizeof(nhdr));
  std::memcpy(image.data() + note_off + sizeof(nhdr), "GNU\0", 4);
  std::memcpy(image.data() + note_off + sizeof(nhdr) + 4, build_id.data(), build_id.size());
  const size_t note_total = sizeof(nhdr) + 4 + ((build_id.size() + 3u) & ~size_t{3u});

  Elf64_Phdr ph_note{};
  ph_note.p_type = PT_NOTE;
  ph_note.p_flags = PF_R;
  ph_note.p_offset = note_off;
  ph_note.p_vaddr = note_off;
  ph_note.p_paddr = note_off;
  ph_note.p_filesz = note_total;
  ph_note.p_memsz = note_total;
  ph_note.p_align = 4;

  Elf64_Phdr ph_code{};
  ph_code.p_type = PT_LOAD;
  ph_code.p_flags = PF_R | PF_X;
  ph_code.p_offset = 4096;
  ph_code.p_vaddr = 4096;
  ph_code.p_paddr = 4096;
  ph_code.p_filesz = 4096;
  ph_code.p_memsz = 4096;
  ph_code.p_align = 4096;

  std::memcpy(image.data() + ehdr.e_phoff, &ph_note, sizeof(ph_note));
  std::memcpy(image.data() + ehdr.e_phoff + sizeof(Elf64_Phdr), &ph_code, sizeof(ph_code));
  std::memcpy(image.data() + 4096, guest_code.data(), guest_code.size() * sizeof(uint32_t));

  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0700);
  if (fd < 0) {
    return false;
  }
  ssize_t n = write(fd, image.data(), image.size());
  close(fd);
  return n == static_cast<ssize_t>(image.size());
}

TEST(NandinaPr3TsoTier2PgoTest, HybridSsdtsoVsRvwmoPrivateStackAndEscapeFsm) {
  InitBerberis();

  // 1) RVWMO (!has_ssdtso) with non-escaping private SP/FP stack frame:
  //    SUB SP, SP, #32
  //    ADD X29, SP, #0
  //    STLR X0, [SP]
  //    LDAR X1, [X29]
  //    ADD SP, SP, #32
  //    RET
  std::vector<uint32_t> private_stack_code = {
      EncAddSubImm64(/*is_sub=*/true, false, 32, 31, 31),
      EncAddSubImm64(/*is_sub=*/false, false, 0, 31, 29),
      EncStlr64(0, 31),
      EncLdar64(1, 29),
      EncAddSubImm64(/*is_sub=*/false, false, 32, 31, 31),
      kArm64Ret,
  };
  {
    auto fsm = AnalyzeTraceStackFrameFsm(private_stack_code, /*use_hardware_tso=*/false);
    EXPECT_TRUE(fsm.frame_allocated);
    EXPECT_FALSE(fsm.frame_escaped);
    EXPECT_EQ(fsm.max_frame_size, 32);
    EXPECT_EQ(fsm.ordering_tags[2], MemOrderingTag::kNoFence);
    EXPECT_EQ(fsm.ordering_tags[3], MemOrderingTag::kNoFence);

    auto caps = device_arch_info::GetRiscv64Capabilities();
    caps.has_ssdtso = false;
    caps.has_ztso = false;
    caps.has_zalasr = false;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps);

    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(private_stack_code.data()), &mc, params);
    ASSERT_TRUE(ok);
    EXPECT_EQ(CountRv64FenceInsns(mc), 0u);
  }

  // 2) RVWMO (!has_ssdtso) with escaping stack pointer stored to heap (X10):
  //    SUB SP, SP, #32
  //    ADD X2, SP, #8
  //    STR X2, [X10]     <-- interior stack pointer escapes to heap!
  //    STLR X0, [SP]
  //    LDAR X1, [SP]
  //    ADD SP, SP, #32
  //    RET
  std::vector<uint32_t> escaped_heap_code = {
      EncAddSubImm64(true, false, 32, 31, 31),
      EncAddSubImm64(false, false, 8, 31, 2),
      EncStrUoff64(2, 10, 0),
      EncStlr64(0, 31),
      EncLdar64(1, 31),
      EncAddSubImm64(false, false, 32, 31, 31),
      kArm64Ret,
  };
  {
    auto fsm = AnalyzeTraceStackFrameFsm(escaped_heap_code, /*use_hardware_tso=*/false);
    EXPECT_TRUE(fsm.frame_escaped);
    EXPECT_EQ(fsm.ordering_tags[3], MemOrderingTag::kShared);
    EXPECT_EQ(fsm.ordering_tags[4], MemOrderingTag::kShared);

    auto caps = device_arch_info::GetRiscv64Capabilities();
    caps.has_ssdtso = false;
    caps.has_ztso = false;
    caps.has_zalasr = false;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps);

    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(escaped_heap_code.data()), &mc, params);
    ASSERT_TRUE(ok);
    // STLR emits 2 fences + LDAR emits 1 fence = 3 fences preserved on escaped stack.
    EXPECT_EQ(CountRv64FenceInsns(mc), 3u);
  }

  // 3) RVWMO (!has_ssdtso) with escaping stack pointer passed in call arg X0 to BL:
  std::vector<uint32_t> escaped_call_code = {
      EncAddSubImm64(true, false, 32, 31, 31),
      EncAddSubImm64(false, false, 0, 31, 0),  // X0 = SP (call arg)
      EncStlr64(1, 31),
      EncBl(4),
  };
  {
    auto fsm = AnalyzeTraceStackFrameFsm(escaped_call_code, /*use_hardware_tso=*/false);
    EXPECT_TRUE(fsm.frame_escaped);
    EXPECT_EQ(fsm.ordering_tags[2], MemOrderingTag::kShared);
  }

  // 4) Hardware TSO (`has_ssdtso=true`) vs RVWMO (`has_ssdtso=false`) on shared heap pointer X10
  //    with explicit DMB SY:
  //    LDAR X1, [X10]
  //    STLR X2, [X10]
  //    DMB SY
  //    RET
  std::vector<uint32_t> shared_dmb_code = {
      EncLdar64(1, 10),
      EncStlr64(2, 10),
      kArm64DmbSy,
      kArm64Ret,
  };
  {
    auto caps_rvwmo = device_arch_info::GetRiscv64Capabilities();
    caps_rvwmo.has_ssdtso = false;
    caps_rvwmo.has_ztso = false;
    caps_rvwmo.has_zalasr = false;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard_rvwmo(caps_rvwmo);

    MachineCode mc_rvwmo;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(shared_dmb_code.data()), &mc_rvwmo, params);
    ASSERT_TRUE(ok);
    // LDAR (1) + STLR (2) + DMB SY (1) = 4 fences in RVWMO.
    EXPECT_EQ(CountRv64FenceInsns(mc_rvwmo), 4u);
  }
  {
    auto caps_tso = device_arch_info::GetRiscv64Capabilities();
    caps_tso.has_ssdtso = true;
    caps_tso.has_ztso = false;
    caps_tso.has_zalasr = false;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard_tso(caps_tso);

    MachineCode mc_tso;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(shared_dmb_code.data()), &mc_tso, params);
    ASSERT_TRUE(ok);
    // Under Ssdtso: LDAR (0) + STLR trailing RCsc (1) + explicit DMB SY (1) = 2 fences.
    EXPECT_EQ(CountRv64FenceInsns(mc_tso), 2u);
  }
}

TEST(NandinaPr3TsoTier2PgoTest, MultithreadedConcurrentTier2AtomicHotSwap) {
  InitBerberis();
  struct ScopedJitThreshold {
    ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
    ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
  } jit_threshold_guard;

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  GuestAddr base = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(base, 4096);

  // Hot guest function `compute(n=x0, step=x1)`:
  //   0: ADD X2, XZR, #0          (acc = 0)
  //   1: ADD X2, X2, X1, LSL #2   (loop: acc += step * 4; exercises Zba sh2add!)
  //   2: SUBS X0, X0, #1
  //   3: B.NE -2 (idx 1)
  //   4: ADD X0, X2, #0
  //   5: RET
  const uint32_t kProg[] = {
      EncAddSubImm64(false, false, 0, 31, 2),  // wait: rn=31 is SP; use X2=0 via SUB X2, X2, X2?
      0xeb02'0042u,                            // SUBS X2, X2, X2 (X2 = 0)
      EncAddShifted64(1, 2, 2, 2),             // ADD X2, X2, X1, LSL #2
      EncAddSubImm64(true, true, 1, 0, 0),     // SUBS X0, X0, #1
      EncBranchCond(1 /*NE*/, -2),             // B.NE -> idx 2
      EncAddSubImm64(false, false, 0, 2, 0),   // ADD X0, X2, #0
      kArm64Ret,
  };
  std::memcpy(page, kProg, sizeof(kProg));

  // Entry point at idx 1 (X2 = 0, then loop at idx 2).
  const GuestAddr fn_pc = base + 4;
  const GuestAddr loop_pc = base + 8;

  auto* worker = Tier2Worker::GetInstance();
  const uint32_t prev_threshold = worker->GetHotnessThreshold();
  worker->ResetForTesting();
  worker->SetThresholdForTesting(40);

  auto fn = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t, uint64_t)>(fn_pc), "tier2_hot_fn");
  ASSERT_NE(fn, nullptr);

  // Run 4 concurrent threads executing the hot loop while Tier2Worker compiles
  // and atomically hot-swaps the loop entry from kLiteTranslated -> kHeavyOptimized.
  constexpr int kNumThreads = 4;
  constexpr int kCallsPerThread = 15;
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int t = 0; t < kNumThreads; ++t) {
    threads.emplace_back([&, t]() {
      const uint64_t step = static_cast<uint64_t>(t + 1);
      const uint64_t n = 120;
      const uint64_t expected = n * step * 4;
      for (int c = 0; c < kCallsPerThread; ++c) {
        if (fn(n, step) != expected) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(failures.load(), 0);

  worker->WaitUntilIdleForTesting();
  const auto stats = worker->GetStats();
  EXPECT_GE(stats.enqueued, 1u);
  EXPECT_GE(stats.published, 1u);

  auto* loop_entry = TranslationCache::GetInstance()->LookupGuestCodeEntryUnsafeForTesting(loop_pc);
  ASSERT_NE(loop_entry, nullptr);
  EXPECT_EQ(loop_entry->kind, GuestCodeEntry::Kind::kHeavyOptimized);

  // Verify post-hot-swap execution still produces exact results.
  EXPECT_EQ(fn(250, 3), 3000u);

  // Exercise PreZygoteForkUnsafe lifecycle hook (clean join & re-arm).
  worker->PreZygoteForkUnsafe();
  worker->SetThresholdForTesting(prev_threshold);

  InvalidateGuestRange(base, base + 4096);
  munmap(page, 4096);
}

TEST(NandinaPr3TsoTier2PgoTest, PersistentPgoDiskCacheElfBuildIdAndCapabilityMismatch) {
  InitBerberis();
  struct ScopedJitThreshold {
    ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
    ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
  } jit_threshold_guard;

  ScopedTempDir tmp;
  ASSERT_FALSE(tmp.path().empty());
  ScopedEnvVar cache_dir("NANDINA_CACHE_DIR", tmp.path().c_str());
  ScopedEnvVar cache_en("NANDINA_DISK_CACHE", "1");

  auto* disk_cache = DiskTranslationCache::GetInstance();
  disk_cache->RefreshConfigForTesting();
  disk_cache->ResetStatsForTesting();
  ASSERT_TRUE(disk_cache->IsEnabled());

  // Create a real minimal ELF64 binary with NT_GNU_BUILD_ID and map its code page.
  const std::string elf_path = tmp.path() + "/guest_pgo_test.so";
  const std::vector<uint8_t> kBuildId = {
      0xde, 0xad, 0xbe, 0xef, 0x11, 0x22, 0x33, 0x44,
      0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc,
  };
  const std::vector<uint32_t> kGuestCode = {
      EncAddShifted64(1, 2, 0, 0),  // ADD X0, X0, X1, LSL #2
      kArm64Ret,
  };
  ASSERT_TRUE(WriteMinimalElfWithBuildId(elf_path, kBuildId, kGuestCode));

  // Verify ELF PT_NOTE NT_GNU_BUILD_ID extraction.
  std::vector<uint8_t> parsed_build_id;
  ASSERT_TRUE(DiskTranslationCache::TryReadElfBuildId(elf_path, &parsed_build_id));
  EXPECT_EQ(parsed_build_id, kBuildId);

  int fd = open(elf_path.c_str(), O_RDONLY);
  ASSERT_GE(fd, 0);
  void* mapped = mmap(nullptr, 4096, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 4096);
  close(fd);
  ASSERT_NE(mapped, MAP_FAILED);

  const GuestAddr fn_pc = ToGuestAddr(mapped);
  GuestMapShadow::GetInstance()->SetExecutable(fn_pc, 4096);

  auto* worker = Tier2Worker::GetInstance();
  const uint32_t prev_threshold = worker->GetHotnessThreshold();
  worker->ResetForTesting();
  worker->SetThresholdForTesting(5);

  auto fn = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t, uint64_t)>(fn_pc), "pgo_elf_fn");
  ASSERT_NE(fn, nullptr);

  // Phase 1: Cold execution -> crosses Tier-2 threshold -> worker compiles & persists Tier-2 PGO.
  for (int i = 0; i < 12; ++i) {
    EXPECT_EQ(fn(10, 5), 30u);
  }
  worker->WaitUntilIdleForTesting();
  auto stats_after_cold = disk_cache->GetStats();
  EXPECT_GE(stats_after_cold.tier2_stores, 1u);

  // Phase 2: Simulate fresh startup by clearing ONLY the in-memory TranslationCache
  // (leaving the persistent PGO files on disk intact). Next call must hydrate
  // directly as kHeavyOptimized with zero Tier-1 warmup!
  TranslationCache::GetInstance()->InvalidateGuestRange(fn_pc, fn_pc + 4096);
  EXPECT_EQ(fn(100, 7), 128u);

  auto stats_after_warm = disk_cache->GetStats();
  EXPECT_GE(stats_after_warm.tier2_hits, 1u);
  auto* warm_entry = TranslationCache::GetInstance()->LookupGuestCodeEntryUnsafeForTesting(fn_pc);
  ASSERT_NE(warm_entry, nullptr);
  EXPECT_EQ(warm_entry->kind, GuestCodeEntry::Kind::kHeavyOptimized);

  // Phase 3: Capability-fingerprint mismatch invalidation:
  // Changing vlen_bits or has_ssdtso MUST miss the cached Tier-2 PGO entry.
  {
    auto caps_vlen = device_arch_info::GetRiscv64Capabilities();
    caps_vlen.has_v = true;
    caps_vlen.vlen_bits = (caps_vlen.vlen_bits == 256u) ? 128u : 256u;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps_vlen);

    MachineCode mc;
    uint32_t gsize = 0;
    EXPECT_FALSE(disk_cache->TryLoadTier(fn_pc, true, true, /*is_tier2=*/true, &mc, &gsize));
  }
  {
    auto caps_tso = device_arch_info::GetRiscv64Capabilities();
    caps_tso.has_ssdtso = !caps_tso.has_ssdtso;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps_tso);

    MachineCode mc;
    uint32_t gsize = 0;
    EXPECT_FALSE(disk_cache->TryLoadTier(fn_pc, true, true, /*is_tier2=*/true, &mc, &gsize));
  }

  worker->SetThresholdForTesting(prev_threshold);
  InvalidateGuestRange(fn_pc, fn_pc + 4096);
  munmap(mapped, 4096);
  disk_cache->RefreshConfigForTesting();
}

#endif  // defined(__riscv) && (__riscv_xlen == 64)

}  // namespace

}  // namespace berberis
