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

#include <elf.h>
#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "berberis/base/config_globals.h"
#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_os_primitives/speculative_smc.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/intrinsics/all_to_riscv64/vla_rvv_hooks.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/elf_signature_scanner.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

namespace {

constexpr uint32_t kArm64Ret = 0xd65f03c0u;  // ret x30
constexpr uint32_t kArm64Nop = 0xd503201fu;

constexpr uint32_t EncodeMovz64(uint8_t rd, uint16_t imm16) {
  return 0xd2800000u | (static_cast<uint32_t>(imm16) << 5) | (rd & 0x1fu);
}

constexpr uint32_t EncodeSubs64(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0xeb000000u | ((static_cast<uint32_t>(rm) & 0x1fu) << 16) |
         ((static_cast<uint32_t>(rn) & 0x1fu) << 5) | (rd & 0x1fu);
}

constexpr uint32_t EncodeStr32Imm(uint8_t rt, uint8_t rn, uint16_t imm12_words = 0) {
  return 0xb9000000u | ((static_cast<uint32_t>(imm12_words) & 0xfffu) << 10) |
         ((static_cast<uint32_t>(rn) & 0x1fu) << 5) | (rt & 0x1fu);
}

constexpr uint32_t EncodeBlr(uint8_t rn) {
  return 0xd63f0000u | ((static_cast<uint32_t>(rn) & 0x1fu) << 5);
}

constexpr uint32_t EncodeBCond(uint8_t cond, int32_t insn_offset) {
  uint32_t imm19 = static_cast<uint32_t>(insn_offset) & 0x7ffffu;
  return 0x54000000u | (imm19 << 5) | (cond & 0xfu);
}

// NIST FIPS-197 Appendix C.1 AES-128 test vector:
// Plaintext:  00112233445566778899aabbccddeeff
// Key:        000102030405060708090a0b0c0d0e0f
// Ciphertext: 69c4e0d86a7b0430d8cdb78070b4c55a
void BuildFips197Aes128RoundKeys(uint8_t rk[176]) {
  static constexpr uint8_t kSbox[256] = {
      0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab,
      0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4,
      0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71,
      0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2,
      0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6,
      0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb,
      0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf, 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45,
      0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
      0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44,
      0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a,
      0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49,
      0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d,
      0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08, 0xba, 0x78, 0x25,
      0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e,
      0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1,
      0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
      0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb,
      0x16};
  static constexpr uint8_t kRcon[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36};
  for (int i = 0; i < 16; ++i) {
    rk[i] = static_cast<uint8_t>(i);
  }
  for (int r = 1; r <= 10; ++r) {
    const uint8_t* prev = rk + (r - 1) * 16;
    uint8_t* cur = rk + r * 16;
    uint8_t t[4] = {
        static_cast<uint8_t>(kSbox[prev[13]] ^ kRcon[r - 1]),
        kSbox[prev[14]],
        kSbox[prev[15]],
        kSbox[prev[12]],
    };
    for (int i = 0; i < 4; ++i) cur[i] = static_cast<uint8_t>(prev[i] ^ t[i]);
    for (int i = 4; i < 16; ++i) cur[i] = static_cast<uint8_t>(prev[i] ^ cur[i - 4]);
  }
}

void ExecuteGuestProgram(GuestAddr entry_pc,
                         GuestAddr stop_pc,
                         ThreadState* state,
                         const std::array<uint64_t, 31>& init_x) {
  auto* cache = TranslationCache::GetInstance();
  ASSERT_TRUE(cache->SetStop(stop_pc));
  for (size_t i = 0; i < 31; ++i) {
    state->cpu.x[i] = init_x[i];
  }
  state->cpu.x[30] = stop_pc;
  state->cpu.insn_addr = entry_pc;
  ExecuteGuest(state);
  cache->TestingClearStop(stop_pc);
}

TEST(NandinaPr4SmcDeoptVlaHooksTest, SpeculativeSmcWriteFaultDeoptReconstructsRegsAndNzcv) {
  InitBerberis();
  GuestThread* thread = GetCurrentGuestThread();
  ASSERT_NE(thread, nullptr);
  ThreadState* state = thread->state();
  auto* smc = SpeculativeSmcTracker::GetInstance();
  const bool prev_enabled = smc->IsEnabled();
  smc->SetEnabledForTesting(true);
  smc->ResetStatsForTesting();

  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  void* mem = mmap(nullptr, page_size * 2, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mem, MAP_FAILED);

  struct ScopedJitThreshold {
    ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
    ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
  } jit_threshold_guard;

  // Page 0: driver code. Page 1: self-modified JIT target page.
  auto* driver = reinterpret_cast<uint32_t*>(mem);
  auto* target = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(mem) + page_size);

  // Target function initially returns 111.
  target[0] = EncodeMovz64(/*rd=*/0, /*imm16=*/111);
  target[1] = kArm64Ret;

  // Driver function:
  //   0: mov  x19, x30            // Preserve stop_pc across BLR calls!
  //   1: blr  x13                 // Call target() -> x0 = 111 (translates & write-protects Page 1)
  //   2: mov  x14, x0             // Save first result (111) in x14
  //   3: subs xzr, x10, x11       // Set live lazy NZCV: 0x1234 - 0x5678 => LT (N=1, Z=0, C=0, V=0)
  //   4: str  w12, [x13]          // Overwrite target[0] WITHOUT mprotect/IC IVAU! Triggers SIGSEGV!
  //   5: b.ge +4 (to fail)        // Consumes reconstructed NZCV; must NOT branch!
  //   6: blr  x13                 // Call modified target() via PIC -> must return 777!
  //   7: mov  x30, x19            // Restore stop_pc
  //   8: ret  x30                 // Return to stop_pc
  //   9: movz x0, #0xdead         // Fail marker if NZCV was corrupted
  //  10: mov  x30, x19
  //  11: ret  x30
  driver[0] = 0xaa1e03f3u;  // mov x19, x30
  driver[1] = EncodeBlr(13);
  driver[2] = 0xaa0003eeu;  // mov x14, x0
  driver[3] = EncodeSubs64(/*rd=*/31, /*rn=*/10, /*rm=*/11);
  driver[4] = EncodeStr32Imm(/*rt=*/12, /*rn=*/13, /*imm12=*/0);
  driver[5] = EncodeBCond(/*GE=*/0xa, /*+4 insns -> driver[9]*/ 4);
  driver[6] = EncodeBlr(13);
  driver[7] = 0xaa1303feu;  // mov x30, x19
  driver[8] = kArm64Ret;
  driver[9] = EncodeMovz64(/*rd=*/0, /*imm16=*/0xdead);
  driver[10] = 0xaa1303feu;  // mov x30, x19
  driver[11] = kArm64Ret;

  const GuestAddr driver_pc = ToGuestAddr(driver);
  const GuestAddr target_pc = ToGuestAddr(target);
  const GuestAddr stop_pc = driver_pc + 64 * sizeof(uint32_t);
  driver[64] = kArm64Nop;

  GuestMapShadow::GetInstance()->SetExecutable(driver_pc, page_size * 2);

  std::array<uint64_t, 31> init_x{};
  init_x[10] = 0x1234;
  init_x[11] = 0x5678;
  init_x[12] = EncodeMovz64(/*rd=*/0, /*imm16=*/777);
  init_x[13] = target_pc;

  ExecuteGuestProgram(driver_pc, stop_pc, state, init_x);

  EXPECT_EQ(state->cpu.x[14], 111u);
  EXPECT_EQ(state->cpu.x[0], 777u);
  EXPECT_EQ(state->cpu.x[10], 0x1234u);
  EXPECT_EQ(state->cpu.x[11], 0x5678u);
  EXPECT_GE(smc->GetSmcWriteFaultCount(), 1u);

  GuestMapShadow::GetInstance()->ClearExecutable(driver_pc, page_size * 2);
  smc->OnGuestMunmap(driver_pc, page_size * 2);
  munmap(mem, page_size * 2);
  smc->SetEnabledForTesting(prev_enabled);
}

TEST(NandinaPr4SmcDeoptVlaHooksTest, ReadOnlyPageIsNotTrackedAsSpeculativeSmc) {
  InitBerberis();
  auto* smc = SpeculativeSmcTracker::GetInstance();
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  void* ro_mem = mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(ro_mem, MAP_FAILED);
  auto* code = reinterpret_cast<uint32_t*>(ro_mem);
  code[0] = EncodeMovz64(0, 42);
  code[1] = kArm64Ret;
  ASSERT_EQ(mprotect(ro_mem, page_size, PROT_READ), 0);

  const GuestAddr ro_pc = ToGuestAddr(ro_mem);
  smc->OnGuestMprotect(ro_pc, page_size, PROT_READ | PROT_EXEC);
  smc->ProtectTranslatedRange(ro_pc, ro_pc + 8);
  EXPECT_FALSE(smc->IsPageProtected(ro_pc));

  smc->OnGuestMunmap(ro_pc, page_size);
  munmap(ro_mem, page_size);
}

TEST(NandinaPr4SmcDeoptVlaHooksTest, StrippedElf64SignatureScannerHooksAllHotRoutines) {
  InitBerberis();
  GuestThread* thread = GetCurrentGuestThread();
  ASSERT_NE(thread, nullptr);
  ThreadState* state = thread->state();

  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t image_size = page_size * 2;
  void* elf_mem = mmap(nullptr, image_size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(elf_mem, MAP_FAILED);
  std::memset(elf_mem, 0, image_size);

  // Build a completely stripped ET_DYN EM_AARCH64 ELF64 image (e_shnum=0, no symtab/dynsym).
  auto* ehdr = reinterpret_cast<Elf64_Ehdr*>(elf_mem);
  ehdr->e_ident[EI_MAG0] = ELFMAG0;
  ehdr->e_ident[EI_MAG1] = ELFMAG1;
  ehdr->e_ident[EI_MAG2] = ELFMAG2;
  ehdr->e_ident[EI_MAG3] = ELFMAG3;
  ehdr->e_ident[EI_CLASS] = ELFCLASS64;
  ehdr->e_ident[EI_DATA] = ELFDATA2LSB;
  ehdr->e_ident[EI_VERSION] = EV_CURRENT;
  ehdr->e_type = ET_DYN;
  ehdr->e_machine = EM_AARCH64;
  ehdr->e_version = EV_CURRENT;
  ehdr->e_phoff = sizeof(Elf64_Ehdr);
  ehdr->e_ehsize = sizeof(Elf64_Ehdr);
  ehdr->e_phentsize = sizeof(Elf64_Phdr);
  ehdr->e_phnum = 1;
  ehdr->e_shoff = 0;
  ehdr->e_shnum = 0;

  auto* phdr = reinterpret_cast<Elf64_Phdr*>(static_cast<uint8_t*>(elf_mem) + sizeof(Elf64_Ehdr));
  phdr->p_type = PT_LOAD;
  phdr->p_flags = PF_R | PF_X;
  phdr->p_offset = page_size;
  phdr->p_vaddr = page_size;
  phdr->p_paddr = page_size;
  phdr->p_filesz = page_size;
  phdr->p_memsz = page_size;
  phdr->p_align = page_size;

  // Populate stripped .text at offset page_size with all 8 hot routine signatures.
  auto* text = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(elf_mem) + page_size);
  size_t off = 0;
  auto emit_fn = [&](std::initializer_list<uint32_t> insns) -> GuestAddr {
    GuestAddr pc = ToGuestAddr(text + off);
    for (uint32_t insn : insns) {
      text[off++] = insn;
    }
    text[off++] = kArm64Ret;
    off = (off + 3) & ~size_t{3};  // 16-byte align each function.
    return pc;
  };

  const GuestAddr memcpy_pc =
      emit_fn({0xb40000c2u, 0xaa0003e3u, 0x38401424u, 0x38001464u, 0xf1000442u, 0x54ffffa1u});
  const GuestAddr memset_pc =
      emit_fn({0xb40000a2u, 0xaa0003e3u, 0x38001461u, 0xf1000442u, 0x54ffffc1u});
  const GuestAddr memmove_pc = emit_fn({0xb4000082u, 0xcb010003u, 0xeb02007fu, 0x54000042u});
  const GuestAddr memcmp_pc =
      emit_fn({0xb40000a2u, 0x38401403u, 0x38401424u, 0x6b040065u, 0x54000041u});
  const GuestAddr adler32_pc = emit_fn({0x53107c03u, 0x12003c00u, 0x529ffe24u, 0xb4000082u});
  const GuestAddr crc32_pc = emit_fn({0x2a2003e0u, 0xb4000082u, 0x38401423u, 0x1ac34000u});
  const GuestAddr aes_pc = emit_fn({0x3dc00020u, 0x3cc10441u, 0x4e284820u, 0x4e286800u});
  const GuestAddr sha256_pc = emit_fn({0xad400400u, 0xad400c22u, 0x5e024020u, 0x5e025001u});

  // Tiny caller stub: `mov x19, x30; blr x9; mov x30, x19; ret`
  const GuestAddr caller_pc = emit_fn({0xaa1e03f3u, EncodeBlr(9), 0xaa1303feu});
  const GuestAddr stop_pc = ToGuestAddr(text + off);
  text[off++] = kArm64Nop;

  const GuestAddr load_bias = ToGuestAddr(elf_mem);
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(text), page_size);

  auto* scanner = ElfSignatureScanner::GetInstance();
  auto matches = scanner->ScanElfImage(elf_mem, image_size, load_bias,
                                       /*mapped_image=*/true, /*install_hooks=*/true);
  ASSERT_EQ(matches.size(), 8u);
  EXPECT_EQ(matches[0].guest_pc, memcpy_pc);
  EXPECT_EQ(matches[0].kind, ElfHookKind::kMemcpy);
  EXPECT_EQ(matches[1].guest_pc, memset_pc);
  EXPECT_EQ(matches[1].kind, ElfHookKind::kMemset);
  EXPECT_EQ(matches[2].guest_pc, memmove_pc);
  EXPECT_EQ(matches[2].kind, ElfHookKind::kMemmove);
  EXPECT_EQ(matches[3].guest_pc, memcmp_pc);
  EXPECT_EQ(matches[3].kind, ElfHookKind::kMemcmp);
  EXPECT_EQ(matches[4].guest_pc, adler32_pc);
  EXPECT_EQ(matches[4].kind, ElfHookKind::kAdler32);
  EXPECT_EQ(matches[5].guest_pc, crc32_pc);
  EXPECT_EQ(matches[5].kind, ElfHookKind::kCrc32);
  EXPECT_EQ(matches[6].guest_pc, aes_pc);
  EXPECT_EQ(matches[6].kind, ElfHookKind::kAes128EncryptBlock);
  EXPECT_EQ(matches[7].guest_pc, sha256_pc);
  EXPECT_EQ(matches[7].kind, ElfHookKind::kSha256CompressBlock);

  // Execute hooked functions via guest BLR x9!
  intrinsics::rv64_hooks::ResetVlaHookStats();

  // 1. Hooked memcpy
  uint8_t src[300], dst[300];
  for (size_t i = 0; i < sizeof(src); ++i) src[i] = static_cast<uint8_t>(i * 7 + 3);
  std::memset(dst, 0, sizeof(dst));
  std::array<uint64_t, 31> regs{};
  regs[0] = ToGuestAddr(dst);
  regs[1] = ToGuestAddr(src);
  regs[2] = sizeof(src);
  regs[9] = memcpy_pc;
  ExecuteGuestProgram(caller_pc, stop_pc, state, regs);
  EXPECT_EQ(state->cpu.x[0], ToGuestAddr(dst));
  EXPECT_EQ(std::memcmp(dst, src, sizeof(src)), 0);

  // 2. Hooked adler32("Wikipedia") == 0x11E60398
  const char wiki[] = "Wikipedia";
  regs[0] = 1u;
  regs[1] = ToGuestAddr(wiki);
  regs[2] = 9u;
  regs[9] = adler32_pc;
  ExecuteGuestProgram(caller_pc, stop_pc, state, regs);
  EXPECT_EQ(state->cpu.x[0], 0x11e60398u);

  // 3. Hooked crc32("123456789") == 0xCBF43926
  const char digits[] = "123456789";
  regs[0] = 0u;
  regs[1] = ToGuestAddr(digits);
  regs[2] = 9u;
  regs[9] = crc32_pc;
  ExecuteGuestProgram(caller_pc, stop_pc, state, regs);
  EXPECT_EQ(state->cpu.x[0], 0xcbf43926u);

  // 4. Hooked AES-128 block encrypt (FIPS-197 C.1)
  alignas(16) uint8_t pt[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
  alignas(16) uint8_t expected_ct[16] = {0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
                                         0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a};
  alignas(16) uint8_t ct[16]{};
  alignas(16) uint8_t rk[176]{};
  BuildFips197Aes128RoundKeys(rk);
  regs[0] = ToGuestAddr(ct);
  regs[1] = ToGuestAddr(pt);
  regs[2] = ToGuestAddr(rk);
  regs[9] = aes_pc;
  ExecuteGuestProgram(caller_pc, stop_pc, state, regs);
  EXPECT_EQ(std::memcmp(ct, expected_ct, 16), 0);

  // 5. Hooked SHA-256 block compress ("abc")
  uint32_t sha_st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t sha_blk[64]{};
  sha_blk[0] = 'a';
  sha_blk[1] = 'b';
  sha_blk[2] = 'c';
  sha_blk[3] = 0x80;
  sha_blk[63] = 24;
  regs[0] = ToGuestAddr(sha_st);
  regs[1] = ToGuestAddr(sha_blk);
  regs[9] = sha256_pc;
  ExecuteGuestProgram(caller_pc, stop_pc, state, regs);
  EXPECT_EQ(sha_st[0], 0xba7816bfu);
  EXPECT_EQ(sha_st[1], 0x8f01cfeau);
  EXPECT_EQ(sha_st[2], 0x414140deu);
  EXPECT_EQ(sha_st[3], 0x5dae2223u);
  EXPECT_EQ(sha_st[4], 0xb00361a3u);
  EXPECT_EQ(sha_st[5], 0x96177a9cu);
  EXPECT_EQ(sha_st[6], 0xb410ff61u);
  EXPECT_EQ(sha_st[7], 0xf20015adu);

  auto stats = intrinsics::rv64_hooks::GetVlaHookStats();
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    EXPECT_GE(stats.vla_rvv_calls, 2u);
  }

  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(text), page_size);
  SpeculativeSmcTracker::GetInstance()->OnGuestMunmap(load_bias, image_size);
  munmap(elf_mem, image_size);
}

TEST(NandinaPr4SmcDeoptVlaHooksTest, VlaRvv10AndZvknAccuracyAndCapabilityGating) {
  using namespace intrinsics::rv64_hooks;
  const auto hw_caps = device_arch_info::GetRiscv64Capabilities();

  auto run_all_checks = [&](bool expect_rvv) {
    ResetVlaHookStats();

    // Test various sizes (including unaligned and > VLEN=256/512) for memcpy/memset/memmove/memcmp.
    for (size_t n : {0u, 1u, 7u, 16u, 31u, 64u, 129u, 257u, 513u, 1027u}) {
      std::vector<uint8_t> src(n), dst(n, 0xCC);
      for (size_t i = 0; i < n; ++i) {
        src[i] = static_cast<uint8_t>((i * 37 + 13) & 0xffu);
      }
      EXPECT_EQ(NandinaMemcpy(dst.data(), src.data(), n), dst.data());
      EXPECT_EQ(dst, src);
      EXPECT_EQ(NandinaMemcmp(dst.data(), src.data(), n), 0);
      if (n > 0) {
        dst[n / 2] ^= 0x01;
        int got = NandinaMemcmp(dst.data(), src.data(), n);
        int expected = static_cast<int>(dst[n / 2]) - static_cast<int>(src[n / 2]);
        EXPECT_EQ((got > 0) - (got < 0), (expected > 0) - (expected < 0));
      }

      EXPECT_EQ(NandinaMemset(dst.data(), 0x5A, n), dst.data());
      for (size_t i = 0; i < n; ++i) {
        ASSERT_EQ(dst[i], 0x5Au);
      }
    }

    // Overlapping memmove (both small gap = 3 and large gap = 100, forward and backward).
    for (size_t gap : {1u, 3u, 17u, 100u}) {
      std::vector<uint8_t> buf(400), ref(400);
      for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = ref[i] = static_cast<uint8_t>(i & 0xffu);
      }
      NandinaMemmove(buf.data() + gap, buf.data(), 250);
      std::memmove(ref.data() + gap, ref.data(), 250);
      EXPECT_EQ(buf, ref);

      NandinaMemmove(buf.data(), buf.data() + gap, 250);
      std::memmove(ref.data(), ref.data() + gap, 250);
      EXPECT_EQ(buf, ref);
    }

    // Multi-block Adler-32 (> NMAX = 5552 bytes).
    std::vector<uint8_t> big(7000);
    for (size_t i = 0; i < big.size(); ++i) {
      big[i] = static_cast<uint8_t>((i * 19 + 5) & 0xffu);
    }
    uint32_t ref_s1 = 1, ref_s2 = 0;
    for (uint8_t b : big) {
      ref_s1 = (ref_s1 + b) % 65521u;
      ref_s2 = (ref_s2 + ref_s1) % 65521u;
    }
    EXPECT_EQ(NandinaAdler32(1u, big.data(), big.size()), (ref_s2 << 16) | ref_s1);

    // IEEE 802.3 CRC-32
    const char check[] = "123456789";
    EXPECT_EQ(NandinaCrc32(0u, reinterpret_cast<const uint8_t*>(check), 9), 0xcbf43926u);

    // AES-128 & SHA-256
    alignas(16) uint8_t pt[16] = {0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
                                  0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff};
    alignas(16) uint8_t expected_ct[16] = {0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
                                           0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a};
    alignas(16) uint8_t ct[16]{};
    alignas(16) uint8_t rk[176]{};
    BuildFips197Aes128RoundKeys(rk);
    NandinaAes128EncryptBlock(ct, pt, rk);
    EXPECT_EQ(std::memcmp(ct, expected_ct, 16), 0);

    uint32_t sha_st[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t sha_blk[64]{};
    sha_blk[0] = 'a';
    sha_blk[1] = 'b';
    sha_blk[2] = 'c';
    sha_blk[3] = 0x80;
    sha_blk[63] = 24;
    NandinaSha256CompressBlock(sha_st, sha_blk);
    EXPECT_EQ(sha_st[0], 0xba7816bfu);
    EXPECT_EQ(sha_st[7], 0xf20015adu);

    auto stats = GetVlaHookStats();
    if (expect_rvv) {
      EXPECT_GT(stats.vla_rvv_calls, 0u);
    } else {
      EXPECT_EQ(stats.vla_rvv_calls, 0u);
      EXPECT_EQ(stats.zvkn_calls, 0u);
      EXPECT_GT(stats.scalar_fallback_calls, 0u);
    }
  };

  // 1. Run with current hardware capabilities (VLEN=128 or VLEN=256).
  run_all_checks(/*expect_rvv=*/hw_caps.has_v);

  // 2. Force scalar/software fallback via device_arch_info override.
  auto scalar_caps = hw_caps;
  scalar_caps.has_v = false;
  scalar_caps.vlen_bits = 0;
  scalar_caps.has_zvkn = false;
  scalar_caps.has_zvkned = false;
  scalar_caps.has_zvknhb = false;
  scalar_caps.has_zvbc = false;
  {
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(scalar_caps);
    run_all_checks(/*expect_rvv=*/false);
  }
}

TEST(NandinaPr4SmcDeoptVlaHooksTest, AsimdNeonTblPreservesUpperVectorRegisterInvariantsOnVlen256) {
  InitBerberis();
  GuestThread* thread = GetCurrentGuestThread();
  ASSERT_NE(thread, nullptr);
  ThreadState* state = thread->state();

  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  void* mem = mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mem, MAP_FAILED);
  auto* code = reinterpret_cast<uint32_t*>(mem);
  // TBL v2.16b, {v0.16b}, v1.16b (0x4e010002), followed by RET.
  code[0] = 0x4e010002u;
  code[1] = kArm64Ret;
  code[16] = kArm64Nop;

  const GuestAddr pc = ToGuestAddr(code);
  const GuestAddr stop_pc = ToGuestAddr(code + 16);
  GuestMapShadow::GetInstance()->SetExecutable(pc, page_size);

  // Populate table v0 = {0x10, 0x11, ..., 0x1F}.
  // Populate indices v1 with both in-range [0..15] and out-of-range [16..31]
  // (which on VLEN >= 256 would read stale upper lanes [255:128] of RVV v1!).
  uint8_t tbl[16];
  for (uint8_t i = 0; i < 16; ++i) tbl[i] = static_cast<uint8_t>(0x10u + i);
  uint8_t idx[16] = {0, 16, 1, 17, 15, 18, 2, 19, 20, 21, 22, 23, 24, 31, 7, 255};
  std::memcpy(&state->cpu.v[0], tbl, 16);
  std::memcpy(&state->cpu.v[1], idx, 16);
  std::memset(&state->cpu.v[2], 0xee, 16);

#if defined(__riscv) && (__riscv_xlen == 64)
  // Explicitly poison ALL lanes (including [VLEN-1:128] on VLEN >= 256) of v1..v3 with 0xAA!
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    uint64_t poison = 0xAAu;
    asm volatile(
        ".option push\n"
        ".option arch, +v\n"
        "  vsetvli zero, zero, e8, m1, ta, ma\n"
        "  vsetvli t0, zero, e8, m1, ta, ma\n"
        "  vmv.v.x v1, %[p]\n"
        "  vmv.v.x v2, %[p]\n"
        "  vmv.v.x v3, %[p]\n"
        ".option pop\n"
        :
        : [p] "r"(poison)
        : "t0", "v1", "v2", "v3");
  }
#endif

  std::array<uint64_t, 31> regs{};
  ExecuteGuestProgram(pc, stop_pc, state, regs);

  uint8_t out[16]{};
  std::memcpy(out, &state->cpu.v[2], 16);
  for (size_t i = 0; i < 16; ++i) {
    const uint8_t expected = (idx[i] < 16u) ? tbl[idx[i]] : 0u;
    EXPECT_EQ(out[i], expected) << "lane " << i << " idx=" << static_cast<int>(idx[i]);
  }

  GuestMapShadow::GetInstance()->ClearExecutable(pc, page_size);
  SpeculativeSmcTracker::GetInstance()->OnGuestMunmap(pc, page_size);
  munmap(mem, page_size);
}

}  // namespace

}  // namespace berberis
