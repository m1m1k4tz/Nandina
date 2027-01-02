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

#ifndef BERBERIS_DEVICE_ARCH_INFO_RISCV64_CAPABILITIES_H_
#define BERBERIS_DEVICE_ARCH_INFO_RISCV64_CAPABILITIES_H_

#include <bit>
#include <cstdint>

namespace berberis {

namespace device_arch_info {

// Runtime-probed RISC-V 64-bit host capability set.
//
// Every optional RV64 / RVA23 / RVV / TSO / CFI / pointer-masking optimization
// in Nandina MUST gate strictly on these flags, preserving a portable baseline
// RV64GC+V (or scalar) fallback whenever a capability is absent.
struct Riscv64Capabilities {
  // RVV 1.0 vector extension and probed hardware vector register width in bits
  // (0 when !has_v; otherwise power-of-two >= 128, e.g., 128, 256, 512).
  bool has_v = false;
  uint32_t vlen_bits = 0;

  // Scalar bitmanip, conditional select, misaligned access, and cache ops.
  bool has_zba = false;
  bool has_zbb = false;
  bool has_zbs = false;
  bool has_zicond = false;
  bool has_zicclsm = false;
  bool has_zicbom = false;
  bool has_zicbop = false;

  // RVA23 FP, atomics, and vector bitmanip/cryptography extensions.
  bool has_zfa = false;
  bool has_zalasr = false;
  bool has_zacas = false;
  bool has_zabha = false;
  bool has_zvbb = false;
  bool has_zvkb = false;
  bool has_zvkt = false;
  bool has_zvkned = false;
  bool has_zvknhb = false;
  bool has_zvbc = false;
  // NIST vector cryptography shorthand suite (Zvkned + Zvknhb + Zvkb + Zvkt).
  bool has_zvkn = false;

  // Memory consistency model support.
  bool has_ztso = false;
  // Dynamic TSO switching via prctl(PR_SET_MEMORY_CONSISTENCY_MODEL).
  bool has_ssdtso = false;

  // Control-flow integrity and user-mode pointer masking.
  bool has_zicfilp = false;
  bool has_zicfiss = false;
  bool has_supm = false;

  // Optional cache-block sizes in bytes probed via riscv_hwprobe (0 if unknown).
  uint32_t zicbom_block_size = 0;
  uint32_t zicbop_block_size = 0;

  [[nodiscard]] constexpr bool SupportsRvv128() const {
    return has_v && vlen_bits >= 128u;
  }

  [[nodiscard]] constexpr bool SupportsRvv256() const {
    return has_v && vlen_bits >= 256u;
  }

  [[nodiscard]] constexpr bool SupportsRvv512() const {
    return has_v && vlen_bits >= 512u;
  }

  [[nodiscard]] constexpr bool SupportsTso() const {
    return has_ztso || has_ssdtso;
  }

  // Deterministic 32-bit capability mask for disk translation cache keys.
  // Bits 0..6 preserve the legacy Rva23Caps::ToBitmask() layout.
  [[nodiscard]] constexpr uint32_t ToBitmask() const {
    uint32_t mask = 0;
    if (has_zicond) mask |= (1u << 0);
    if (has_zfa) mask |= (1u << 1);
    if (has_zvbb) mask |= (1u << 2);
    if (has_zalasr) mask |= (1u << 3);
    if (has_zvkned) mask |= (1u << 4);
    if (has_zvknhb) mask |= (1u << 5);
    if (has_zvbc) mask |= (1u << 6);
    if (has_v) mask |= (1u << 7);
    if (has_zba) mask |= (1u << 8);
    if (has_zbb) mask |= (1u << 9);
    if (has_zbs) mask |= (1u << 10);
    if (has_zicclsm) mask |= (1u << 11);
    if (has_zicbom) mask |= (1u << 12);
    if (has_zicbop) mask |= (1u << 13);
    if (has_zacas) mask |= (1u << 14);
    if (has_zabha) mask |= (1u << 15);
    if (has_zvkn) mask |= (1u << 16);
    if (has_ssdtso) mask |= (1u << 17);
    if (has_zicfilp) mask |= (1u << 18);
    if (has_zicfiss) mask |= (1u << 19);
    if (has_supm) mask |= (1u << 20);
    if (has_zvkb) mask |= (1u << 21);
    if (has_zvkt) mask |= (1u << 22);
    if (has_ztso) mask |= (1u << 23);

    if (SupportsRvv128() && std::has_single_bit(vlen_bits)) {
      uint32_t bucket = static_cast<uint32_t>(std::countr_zero(vlen_bits)) - 6u;
      if (bucket > 15u) {
        bucket = 15u;
      }
      mask |= (bucket << 24);
    }
    return mask;
  }

  friend constexpr bool operator==(const Riscv64Capabilities&,
                                   const Riscv64Capabilities&) = default;
};

// Returns the process-wide cached RISC-V 64-bit host capability snapshot.
[[nodiscard]] const Riscv64Capabilities& GetRiscv64Capabilities();

// Probes raw Linux/hardware capabilities via riscv_hwprobe, AT_HWCAP, vlenb,
// and prctl(PR_GET_MEMORY_CONSISTENCY_MODEL) without applying env overrides.
[[nodiscard]] Riscv64Capabilities ProbeRiscv64HardwareCapabilities();

// Applies deterministic environment / Android system-property overrides and
// enforces architectural invariants (e.g., !has_v clears vlen_bits and Zv*).
[[nodiscard]] Riscv64Capabilities ApplyRiscv64CapabilityOverrides(Riscv64Capabilities base);

// Convenience: hardware probe followed by environment/property overrides.
[[nodiscard]] Riscv64Capabilities ProbeRiscv64Capabilities();

// Re-probes and refreshes the cached global capabilities (for unit tests).
void RefreshRiscv64CapabilitiesForTesting();

// Installs a synthetic capability snapshot into the cached global (for tests).
void SetRiscv64CapabilitiesForTesting(const Riscv64Capabilities& caps);

// RAII helper that overrides the cached global capabilities for the lifetime of
// a test scope and restores the previous snapshot on destruction.
class ScopedRiscv64CapabilitiesOverride {
 public:
  explicit ScopedRiscv64CapabilitiesOverride(const Riscv64Capabilities& caps)
      : previous_(GetRiscv64Capabilities()) {
    SetRiscv64CapabilitiesForTesting(caps);
  }

  ~ScopedRiscv64CapabilitiesOverride() {
    SetRiscv64CapabilitiesForTesting(previous_);
  }

  ScopedRiscv64CapabilitiesOverride(const ScopedRiscv64CapabilitiesOverride&) = delete;
  ScopedRiscv64CapabilitiesOverride& operator=(const ScopedRiscv64CapabilitiesOverride&) = delete;

 private:
  Riscv64Capabilities previous_;
};

}  // namespace device_arch_info

namespace riscv64::device_arch_info {

using Capabilities = berberis::device_arch_info::Riscv64Capabilities;
using ScopedCapabilitiesOverride = berberis::device_arch_info::ScopedRiscv64CapabilitiesOverride;

[[nodiscard]] inline const Capabilities& GetHostCapabilities() {
  return berberis::device_arch_info::GetRiscv64Capabilities();
}

[[nodiscard]] inline Capabilities ProbeHostCapabilities() {
  return berberis::device_arch_info::ProbeRiscv64Capabilities();
}

inline void RefreshHostCapabilitiesForTesting() {
  berberis::device_arch_info::RefreshRiscv64CapabilitiesForTesting();
}

}  // namespace riscv64::device_arch_info

}  // namespace berberis

#endif  // BERBERIS_DEVICE_ARCH_INFO_RISCV64_CAPABILITIES_H_
