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

#ifndef BERBERIS_INTRINSICS_ARM64_CRYPTO_INTRINSICS_H_
#define BERBERIS_INTRINSICS_ARM64_CRYPTO_INTRINSICS_H_

#include <cstdint>

namespace berberis::intrinsics {

// Compiled C++ ARMv8 Crypto & PMULL thunks used by the DynaRec whenever
// hardware Zvkned / Zvknhb / Zvbc is unavailable or for standalone operations
// (AESMC, AESIMC, SHA256SU0, SHA256SU1, 8-bit PMULL, SHA-1).
// All pointers point to 16-byte ARM64 SIMD register slots (`cpu.v[reg]`).
// Destination and source pointers may alias arbitrarily.

extern "C" {

void berberis_CryptoAese(void* vd, const void* vn);
void berberis_CryptoAesd(void* vd, const void* vn);
void berberis_CryptoAesmc(void* vd, const void* vn);
void berberis_CryptoAesimc(void* vd, const void* vn);

void berberis_CryptoPmull8(void* vd, const void* vn, const void* vm, uint32_t q);
void berberis_CryptoPmull64(void* vd, const void* vn, const void* vm, uint32_t q);

void berberis_CryptoSha256H(void* vd, const void* vn, const void* vm);
void berberis_CryptoSha256H2(void* vd, const void* vn, const void* vm);
void berberis_CryptoSha256Su0(void* vd, const void* vn);
void berberis_CryptoSha256Su1(void* vd, const void* vn, const void* vm);

void berberis_CryptoSha1C(void* vd, const void* vn, const void* vm);
void berberis_CryptoSha1P(void* vd, const void* vn, const void* vm);
void berberis_CryptoSha1M(void* vd, const void* vn, const void* vm);
void berberis_CryptoSha1Su0(void* vd, const void* vn, const void* vm);
void berberis_CryptoSha1H(void* vd, const void* vn);
void berberis_CryptoSha1Su1(void* vd, const void* vn);

}  // extern "C"

}  // namespace berberis::intrinsics

#endif  // BERBERIS_INTRINSICS_ARM64_CRYPTO_INTRINSICS_H_
