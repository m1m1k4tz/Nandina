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

#ifndef BERBERIS_INTRINSICS_ALL_TO_RISCV64_VLA_RVV_HOOKS_H_
#define BERBERIS_INTRINSICS_ALL_TO_RISCV64_VLA_RVV_HOOKS_H_

#include <cstddef>
#include <cstdint>

namespace berberis::intrinsics::rv64_hooks {

// Vector-Length-Agnostic (VLA) RVV 1.0 and Zvkn native RISC-V routines used
// as direct native hooks for matched hot guest ARM64 library functions.
//
// Every routine gates strictly on `device_arch_info::GetRiscv64Capabilities()`
// (`has_v`, `has_zvkn` / `has_zvkned` / `has_zvknhb`) and provides a portable
// scalar / software fallback when the corresponding hardware capability is off.

void* NandinaMemcpy(void* dst, const void* src, size_t n);
void* NandinaMemset(void* dst, int c, size_t n);
void* NandinaMemmove(void* dst, const void* src, size_t n);
int NandinaMemcmp(const void* s1, const void* s2, size_t n);

uint32_t NandinaAdler32(uint32_t adler, const uint8_t* buf, size_t len);
uint32_t NandinaCrc32(uint32_t crc, const uint8_t* buf, size_t len);

// Standard FIPS-197 AES-128 single-block encryption (10 rounds, 11 16-byte round keys).
void NandinaAes128EncryptBlock(uint8_t out[16],
                               const uint8_t in[16],
                               const uint8_t round_keys[176]);

// Standard FIPS-180-4 SHA-256 single 64-byte block compression.
void NandinaSha256CompressBlock(uint32_t state[8], const uint8_t block[64]);

struct VlaHookStats {
  uint64_t vla_rvv_calls = 0;
  uint64_t zvkn_calls = 0;
  uint64_t scalar_fallback_calls = 0;
};

[[nodiscard]] VlaHookStats GetVlaHookStats();
void ResetVlaHookStats();

}  // namespace berberis::intrinsics::rv64_hooks

#endif  // BERBERIS_INTRINSICS_ALL_TO_RISCV64_VLA_RVV_HOOKS_H_
