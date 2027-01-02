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

#include "berberis/runtime/elf_signature_scanner.h"

#include <elf.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "berberis/base/forever_alloc.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/intrinsics/all_to_riscv64/vla_rvv_hooks.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"

namespace berberis {

namespace {

bool ParseEnvEnabled() {
  const char* env = std::getenv("NANDINA_ELF_HOOKS");
  if (!env || env[0] == '\0') {
    return true;
  }
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
           std::strcmp(env, "off") == 0);
}

// AAPCS64 -> native RV64 VLA RVV / Zvkn trampolines.
// Each trampoline reads arguments from `state->cpu.x[0..2]`, invokes the
// capability-gated native RISC-V routine, and writes the return value to `x[0]`.

void TrampolineMemcpy(HostCode /*callee*/, ProcessState* state) {
  auto* dst = ToHostAddr<void>(state->cpu.x[0]);
  const auto* src = ToHostAddr<const void>(state->cpu.x[1]);
  size_t n = static_cast<size_t>(state->cpu.x[2]);
  // In arm-optimized-routines (Bionic & glibc), __memmove_generic shares the
  // exact 4-instruction prologue of __memcpy_generic. Route hooked memcpy
  // through overlap-safe NandinaMemmove (which tail-calls NandinaMemcpy when
  // non-overlapping) so backward overlapping memmove never corrupts memory.
  void* res = intrinsics::rv64_hooks::NandinaMemmove(dst, src, n);
  state->cpu.x[0] = ToGuestAddr(res);
}

void TrampolineMemset(HostCode /*callee*/, ProcessState* state) {
  auto* dst = ToHostAddr<void>(state->cpu.x[0]);
  int c = static_cast<int>(state->cpu.x[1] & 0xffu);
  size_t n = static_cast<size_t>(state->cpu.x[2]);
  void* res = intrinsics::rv64_hooks::NandinaMemset(dst, c, n);
  state->cpu.x[0] = ToGuestAddr(res);
}

void TrampolineMemmove(HostCode /*callee*/, ProcessState* state) {
  auto* dst = ToHostAddr<void>(state->cpu.x[0]);
  const auto* src = ToHostAddr<const void>(state->cpu.x[1]);
  size_t n = static_cast<size_t>(state->cpu.x[2]);
  void* res = intrinsics::rv64_hooks::NandinaMemmove(dst, src, n);
  state->cpu.x[0] = ToGuestAddr(res);
}

void TrampolineMemcmp(HostCode /*callee*/, ProcessState* state) {
  const auto* s1 = ToHostAddr<const void>(state->cpu.x[0]);
  const auto* s2 = ToHostAddr<const void>(state->cpu.x[1]);
  size_t n = static_cast<size_t>(state->cpu.x[2]);
  int res = intrinsics::rv64_hooks::NandinaMemcmp(s1, s2, n);
  state->cpu.x[0] = static_cast<uint64_t>(static_cast<int64_t>(res));
}

void TrampolineAdler32(HostCode /*callee*/, ProcessState* state) {
  uint32_t adler = static_cast<uint32_t>(state->cpu.x[0]);
  const auto* buf = ToHostAddr<const uint8_t>(state->cpu.x[1]);
  size_t len = static_cast<size_t>(state->cpu.x[2]);
  uint32_t res = intrinsics::rv64_hooks::NandinaAdler32(adler, buf, len);
  state->cpu.x[0] = static_cast<uint64_t>(res);
}

void TrampolineCrc32(HostCode /*callee*/, ProcessState* state) {
  uint32_t crc = static_cast<uint32_t>(state->cpu.x[0]);
  const auto* buf = ToHostAddr<const uint8_t>(state->cpu.x[1]);
  size_t len = static_cast<size_t>(state->cpu.x[2]);
  uint32_t res = intrinsics::rv64_hooks::NandinaCrc32(crc, buf, len);
  state->cpu.x[0] = static_cast<uint64_t>(res);
}

void TrampolineAes128EncryptBlock(HostCode /*callee*/, ProcessState* state) {
  auto* out = ToHostAddr<uint8_t>(state->cpu.x[0]);
  const auto* in = ToHostAddr<const uint8_t>(state->cpu.x[1]);
  const auto* rk = ToHostAddr<const uint8_t>(state->cpu.x[2]);
  intrinsics::rv64_hooks::NandinaAes128EncryptBlock(out, in, rk);
}

void TrampolineSha256CompressBlock(HostCode /*callee*/, ProcessState* state) {
  auto* st = ToHostAddr<uint32_t>(state->cpu.x[0]);
  const auto* blk = ToHostAddr<const uint8_t>(state->cpu.x[1]);
  intrinsics::rv64_hooks::NandinaSha256CompressBlock(st, blk);
}

const char* DefaultNameForKind(ElfHookKind kind) {
  switch (kind) {
    case ElfHookKind::kMemcpy:
      return "nandina_hook_memcpy";
    case ElfHookKind::kMemset:
      return "nandina_hook_memset";
    case ElfHookKind::kMemmove:
      return "nandina_hook_memmove";
    case ElfHookKind::kMemcmp:
      return "nandina_hook_memcmp";
    case ElfHookKind::kAdler32:
      return "nandina_hook_adler32";
    case ElfHookKind::kCrc32:
      return "nandina_hook_crc32";
    case ElfHookKind::kAes128EncryptBlock:
      return "nandina_hook_aes128_encrypt_block";
    case ElfHookKind::kSha256CompressBlock:
      return "nandina_hook_sha256_compress_block";
  }
  return "nandina_hook_unknown";
}

TrampolineFunc TrampolineForKind(ElfHookKind kind) {
  switch (kind) {
    case ElfHookKind::kMemcpy:
      return &TrampolineMemcpy;
    case ElfHookKind::kMemset:
      return &TrampolineMemset;
    case ElfHookKind::kMemmove:
      return &TrampolineMemmove;
    case ElfHookKind::kMemcmp:
      return &TrampolineMemcmp;
    case ElfHookKind::kAdler32:
      return &TrampolineAdler32;
    case ElfHookKind::kCrc32:
      return &TrampolineCrc32;
    case ElfHookKind::kAes128EncryptBlock:
      return &TrampolineAes128EncryptBlock;
    case ElfHookKind::kSha256CompressBlock:
      return &TrampolineSha256CompressBlock;
  }
  return nullptr;
}

}  // namespace

ElfSignatureScanner* ElfSignatureScanner::GetInstance() {
  static auto* g_instance = NewForever<ElfSignatureScanner>();
  return g_instance;
}

ElfSignatureScanner::ElfSignatureScanner() {
  enabled_.store(ParseEnvEnabled(), std::memory_order_relaxed);
  RegisterBuiltinSignatures();
}

void ElfSignatureScanner::RegisterBuiltinSignatures() {
  // Mask out branch offsets (bits [23:5] in CBZ/CBNZ/B.cond) where appropriate
  // so position-independent / compiler-scheduled variants still match cleanly.
  constexpr uint32_t kExact = 0xffff'ffffu;
  constexpr uint32_t kCbzMask = 0xff00'001fu;
  constexpr uint32_t kBcondMask = 0xff00'001fu;

  // 1a. Bionic / arm-optimized-routines AArch64 memcpy prologue:
  //   add x4, x1, x2          (0x8b020024)
  //   add x5, x0, x2          (0x8b020005)
  //   cmp x2, #128            (0xf102005f)
  //   b.hi <label>            (0x54000008 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemcpy,
      .name = "aarch64_bionic_memcpy",
      .pattern = {
          {kExact, 0x8b020024u},
          {kExact, 0x8b020005u},
          {kExact, 0xf102005fu},
          {kBcondMask, 0x54000008u},
      },
  });

  // 1b. Canonical stripped AArch64 memcpy byte loop:
  //   cbz  x2, <ret>          (0xb4000002 masked)
  //   mov  x3, x0             (0xaa0003e3)
  //   ldrb w4, [x1], #1       (0x38401424)
  //   strb w4, [x3], #1       (0x38001464)
  //   subs x2, x2, #1         (0xf1000442)
  //   b.ne <loop>             (0x54000001 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemcpy,
      .name = "aarch64_canonical_memcpy",
      .pattern = {
          {kCbzMask, 0xb4000002u},
          {kExact, 0xaa0003e3u},
          {kExact, 0x38401424u},
          {kExact, 0x38001464u},
          {kExact, 0xf1000442u},
          {kBcondMask, 0x54000001u},
      },
  });

  // 2a. Bionic / arm-optimized-routines AArch64 memset prologue:
  //   dup v0.16b, w1          (0x4e010c20)
  //   add x4, x0, x2          (0x8b020004)
  //   cmp x2, #16             (0xf100405f)
  //   b.lo <small>            (0x54000003 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemset,
      .name = "aarch64_bionic_memset",
      .pattern = {
          {kExact, 0x4e010c20u},
          {kExact, 0x8b020004u},
          {kExact, 0xf100405fu},
          {kBcondMask, 0x54000003u},
      },
  });

  // 2b. Canonical stripped AArch64 memset byte loop:
  //   cbz  x2, <ret>          (0xb4000002 masked)
  //   mov  x3, x0             (0xaa0003e3)
  //   strb w1, [x3], #1       (0x38001461)
  //   subs x2, x2, #1         (0xf1000442)
  //   b.ne <loop>             (0x54000001 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemset,
      .name = "aarch64_canonical_memset",
      .pattern = {
          {kCbzMask, 0xb4000002u},
          {kExact, 0xaa0003e3u},
          {kExact, 0x38001461u},
          {kExact, 0xf1000442u},
          {kBcondMask, 0x54000001u},
      },
  });

  // 3. Canonical stripped AArch64 memmove prologue (overlap check):
  //   cbz  x2, <ret>          (0xb4000002 masked)
  //   sub  x3, x0, x1         (0xcb010003)
  //   cmp  x3, x2             (0xeb02007f)
  //   b.hs <forward>          (0x54000002 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemmove,
      .name = "aarch64_canonical_memmove",
      .pattern = {
          {kCbzMask, 0xb4000002u},
          {kExact, 0xcb010003u},
          {kExact, 0xeb02007fu},
          {kBcondMask, 0x54000002u},
      },
  });

  // 4. Canonical stripped AArch64 memcmp byte loop:
  //   cbz  x2, <zero>         (0xb4000002 masked)
  //   ldrb w3, [x0], #1       (0x38401403)
  //   ldrb w4, [x1], #1       (0x38401424)
  //   subs w5, w3, w4         (0x6b040065)
  //   b.ne <diff>             (0x54000001 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemcmp,
      .name = "aarch64_canonical_memcmp",
      .pattern = {
          {kCbzMask, 0xb4000002u},
          {kExact, 0x38401403u},
          {kExact, 0x38401424u},
          {kExact, 0x6b040065u},
          {kBcondMask, 0x54000001u},
      },
  });

  // 4b. Bionic / glibc arm-optimized-routines AArch64 memcmp prologue:
  //   cmp x2, #16             (0xf100405f)
  //   b.lo <less16>           (0x54000003 masked)
  //   ldp x3, x5, [x0]        (0xa9401403)
  //   ldp x4, x6, [x1]        (0xa9401824)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kMemcmp,
      .name = "aarch64_bionic_memcmp",
      .pattern = {
          {kExact, 0xf100405fu},
          {kBcondMask, 0x54000003u},
          {kExact, 0xa9401403u},
          {kExact, 0xa9401824u},
      },
  });

  // 5. Canonical stripped zlib/adler32 AArch64 routine:
  //   lsr  w3, w0, #16        (0x53107c03)
  //   and  w0, w0, #0xffff    (0x12003c00)
  //   mov  w4, #0xfff1        (0x529ffe24)
  //   cbz  x2, <done>         (0xb4000002 masked)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kAdler32,
      .name = "aarch64_zlib_adler32",
      .pattern = {
          {kExact, 0x53107c03u},
          {kExact, 0x12003c00u},
          {kExact, 0x529ffe24u},
          {kCbzMask, 0xb4000002u},
      },
  });

  // 6. Canonical stripped ARMv8 CRC32 routine:
  //   mvn  w0, w0             (0x2a2003e0)
  //   cbz  x2, <done>         (0xb4000002 masked)
  //   ldrb w3, [x1], #1       (0x38401423)
  //   crc32b w0, w0, w3       (0x1ac34000)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kCrc32,
      .name = "aarch64_armv8_crc32",
      .pattern = {
          {kExact, 0x2a2003e0u},
          {kCbzMask, 0xb4000002u},
          {kExact, 0x38401423u},
          {kExact, 0x1ac34000u},
      },
  });

  // 7. Canonical stripped ARMv8 Crypto AES-128 block encrypt routine:
  //   ldr   q0, [x1]          (0x3dc00020)
  //   ldr   q1, [x2], #16     (0x3cc10441)
  //   aese  v0.16b, v1.16b    (0x4e284820)
  //   aesmc v0.16b, v0.16b    (0x4e286800)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kAes128EncryptBlock,
      .name = "aarch64_armv8_aes128_encrypt_block",
      .pattern = {
          {kExact, 0x3dc00020u},
          {kExact, 0x3cc10441u},
          {kExact, 0x4e284820u},
          {kExact, 0x4e286800u},
      },
  });

  // 8. Canonical stripped ARMv8 Crypto SHA-256 block compression routine:
  //   ldp     q0, q1, [x0]        (0xad400400)
  //   ldp     q2, q3, [x1]        (0xad400c22)
  //   sha256h q0, q1, v2.4s       (0x5e024020)
  //   sha256h2 q1, q0, v2.4s      (0x5e025001)
  signatures_.push_back(AArch64FunctionSignature{
      .kind = ElfHookKind::kSha256CompressBlock,
      .name = "aarch64_armv8_sha256_compress_block",
      .pattern = {
          {kExact, 0xad400400u},
          {kExact, 0xad400c22u},
          {kExact, 0x5e024020u},
          {kExact, 0x5e025001u},
      },
  });
}

void ElfSignatureScanner::RegisterSignature(AArch64FunctionSignature sig) {
  if (sig.pattern.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(sig_mutex_);
  signatures_.push_back(std::move(sig));
}

bool ElfSignatureScanner::InstallHook(GuestAddr guest_pc, ElfHookKind kind, const char* name) {
  TrampolineFunc trampoline = TrampolineForKind(kind);
  if (!trampoline || guest_pc == 0) {
    return false;
  }
  const char* hook_name = name ? name : DefaultNameForKind(kind);
  MakeTrampolineCallable(guest_pc, /*is_host_func=*/false, trampoline, nullptr, hook_name);
  total_hooks_installed_.fetch_add(1, std::memory_order_relaxed);
  TRACE("ElfSignatureScanner: hooked guest_pc=0x%zx -> %s",
        static_cast<size_t>(guest_pc),
        hook_name);
  return true;
}

void ElfSignatureScanner::ScanCodeBuffer(const uint32_t* insns,
                                         size_t insn_count,
                                         GuestAddr base_guest_pc,
                                         bool install_hooks,
                                         std::vector<ElfSignatureMatch>* out_matches) {
  std::vector<AArch64FunctionSignature> sigs_copy;
  {
    std::lock_guard<std::mutex> lock(sig_mutex_);
    sigs_copy = signatures_;
  }
  if (sigs_copy.empty() || insn_count == 0) {
    return;
  }

  for (size_t i = 0; i < insn_count; ++i) {
    const uint32_t first = insns[i];
    for (const auto& sig : sigs_copy) {
      const size_t pat_len = sig.pattern.size();
      if (pat_len == 0 || i + pat_len > insn_count) {
        continue;
      }
      if ((first & sig.pattern[0].mask) != sig.pattern[0].value) {
        continue;
      }
      bool matched = true;
      for (size_t k = 1; k < pat_len; ++k) {
        if ((insns[i + k] & sig.pattern[k].mask) != sig.pattern[k].value) {
          matched = false;
          break;
        }
      }
      if (matched) {
        const GuestAddr pc = base_guest_pc + static_cast<GuestAddr>(i * sizeof(uint32_t));
        out_matches->push_back(ElfSignatureMatch{
            .guest_pc = pc,
            .kind = sig.kind,
            .signature_name = sig.name,
        });
        if (install_hooks) {
          InstallHook(pc, sig.kind, sig.name);
        }
        // Advance past matched pattern so overlapping sub-patterns don't double-hook.
        i += pat_len - 1;
        break;
      }
    }
  }
}

std::vector<ElfSignatureMatch> ElfSignatureScanner::ScanExecutableRange(GuestAddr start,
                                                                        size_t size,
                                                                        bool install_hooks) {
  std::vector<ElfSignatureMatch> matches;
  if (!IsEnabled() || start == 0 || size < sizeof(uint32_t)) {
    return matches;
  }
  const auto* insns = ToHostAddr<const uint32_t>(start);
  const size_t insn_count = size / sizeof(uint32_t);
  ScanCodeBuffer(insns, insn_count, start, install_hooks, &matches);
  return matches;
}

std::vector<ElfSignatureMatch> ElfSignatureScanner::ScanElfImage(const void* elf_base,
                                                                 size_t elf_size,
                                                                 GuestAddr load_bias,
                                                                 bool mapped_image,
                                                                 bool install_hooks) {
  std::vector<ElfSignatureMatch> matches;
  if (!IsEnabled() || !elf_base || elf_size < sizeof(Elf64_Ehdr)) {
    return matches;
  }
  const auto* bytes = static_cast<const uint8_t*>(elf_base);
  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, bytes, sizeof(ehdr));
  if (ehdr.e_ident[EI_MAG0] != ELFMAG0 || ehdr.e_ident[EI_MAG1] != ELFMAG1 ||
      ehdr.e_ident[EI_MAG2] != ELFMAG2 || ehdr.e_ident[EI_MAG3] != ELFMAG3 ||
      ehdr.e_ident[EI_CLASS] != ELFCLASS64 || ehdr.e_machine != EM_AARCH64) {
    return matches;
  }
  if (ehdr.e_phoff == 0 || ehdr.e_phnum == 0 || ehdr.e_phentsize < sizeof(Elf64_Phdr)) {
    return matches;
  }
  const size_t phdr_end =
      static_cast<size_t>(ehdr.e_phoff) + static_cast<size_t>(ehdr.e_phnum) * ehdr.e_phentsize;
  if (phdr_end > elf_size) {
    return matches;
  }

  for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
    Elf64_Phdr phdr{};
    std::memcpy(&phdr, bytes + ehdr.e_phoff + static_cast<size_t>(i) * ehdr.e_phentsize,
                sizeof(phdr));
    if (phdr.p_type != PT_LOAD || (phdr.p_flags & PF_X) == 0 || phdr.p_filesz < sizeof(uint32_t)) {
      continue;
    }
    const size_t seg_off =
        mapped_image ? static_cast<size_t>(phdr.p_vaddr) : static_cast<size_t>(phdr.p_offset);
    if (seg_off >= elf_size) {
      continue;
    }
    const size_t avail = elf_size - seg_off;
    const size_t scan_bytes = (phdr.p_filesz < avail) ? static_cast<size_t>(phdr.p_filesz) : avail;
    const GuestAddr seg_guest_pc = load_bias + static_cast<GuestAddr>(phdr.p_vaddr);
    // Copy into aligned vector if seg_off is unaligned (usually 4KB aligned).
    if ((reinterpret_cast<uintptr_t>(bytes + seg_off) & 3u) == 0) {
      ScanCodeBuffer(reinterpret_cast<const uint32_t*>(bytes + seg_off),
                     scan_bytes / sizeof(uint32_t),
                     seg_guest_pc,
                     install_hooks,
                     &matches);
    } else {
      std::vector<uint32_t> aligned(scan_bytes / sizeof(uint32_t));
      std::memcpy(aligned.data(), bytes + seg_off, aligned.size() * sizeof(uint32_t));
      ScanCodeBuffer(aligned.data(), aligned.size(), seg_guest_pc, install_hooks, &matches);
    }
  }
  return matches;
}

}  // namespace berberis
