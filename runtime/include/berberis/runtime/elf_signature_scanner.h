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

#ifndef BERBERIS_RUNTIME_ELF_SIGNATURE_SCANNER_H_
#define BERBERIS_RUNTIME_ELF_SIGNATURE_SCANNER_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {

// Identifies which native VLA RVV 1.0 / Zvkn routine a matched guest ARM64
// function entry point should be redirected to.
enum class ElfHookKind : uint8_t {
  kMemcpy = 0,
  kMemset,
  kMemmove,
  kMemcmp,
  kAdler32,
  kCrc32,
  kAes128EncryptBlock,
  kSha256CompressBlock,
};

struct MaskedAArch64Insn {
  uint32_t mask;
  uint32_t value;
};

struct AArch64FunctionSignature {
  ElfHookKind kind;
  const char* name;
  std::vector<MaskedAArch64Insn> pattern;
};

struct ElfSignatureMatch {
  GuestAddr guest_pc;
  ElfHookKind kind;
  const char* signature_name;
};

// Static ELF64 binary signature scanner & VLA RVV 1.0 / Zvkn function hooker.
//
// Scans executable PT_LOAD segments of stripped or statically-linked AArch64
// ELF binaries (`.so` and executables) without requiring `.symtab`/`.dynsym`,
// matches hot memory/compression/crypto routines by masked AArch64 instruction
// signatures, and redirects matched entry points directly to hand-tuned native
// VLA RVV 1.0 / Zvkn routines via `MakeTrampolineCallable`.
class ElfSignatureScanner {
 public:
  [[nodiscard]] static ElfSignatureScanner* GetInstance();

  ElfSignatureScanner();
  ElfSignatureScanner(const ElfSignatureScanner&) = delete;
  ElfSignatureScanner& operator=(const ElfSignatureScanner&) = delete;

  [[nodiscard]] bool IsEnabled() const { return enabled_.load(std::memory_order_acquire); }
  void SetEnabledForTesting(bool enabled) { enabled_.store(enabled, std::memory_order_release); }

  // Scans an in-memory ELF64 AArch64 image (mapped at `load_bias`, or raw file
  // buffer when `mapped_image == false`) across all executable PT_LOAD segments.
  // Works on completely stripped binaries (no `.symtab`, no `.dynsym`, no shdrs).
  std::vector<ElfSignatureMatch> ScanElfImage(const void* elf_base,
                                              size_t elf_size,
                                              GuestAddr load_bias,
                                              bool mapped_image = true,
                                              bool install_hooks = true);

  // Scans an executable AArch64 code range `[start, start + size)` directly.
  std::vector<ElfSignatureMatch> ScanExecutableRange(GuestAddr start,
                                                     size_t size,
                                                     bool install_hooks = true);

  // Installs a direct native trampoline at `guest_pc` for `kind`.
  bool InstallHook(GuestAddr guest_pc, ElfHookKind kind, const char* name = nullptr);

  // Registers an additional masked instruction signature at runtime.
  void RegisterSignature(AArch64FunctionSignature sig);

  [[nodiscard]] uint64_t GetTotalHooksInstalled() const {
    return total_hooks_installed_.load(std::memory_order_relaxed);
  }

 private:
  void RegisterBuiltinSignatures();
  void ScanCodeBuffer(const uint32_t* insns,
                      size_t insn_count,
                      GuestAddr base_guest_pc,
                      bool install_hooks,
                      std::vector<ElfSignatureMatch>* out_matches);

  std::atomic<bool> enabled_{true};
  std::atomic<uint64_t> total_hooks_installed_{0};
  std::mutex sig_mutex_;
  std::vector<AArch64FunctionSignature> signatures_;
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_ELF_SIGNATURE_SCANNER_H_
