/*
 * Copyright (C) 2026 utzcoz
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

#include "berberis/intrinsics/intrinsics.h"

#include <cstdint>
#include <cstring>

#include "berberis/intrinsics/crypto_intrinsics.h"

namespace berberis::intrinsics {

namespace {

// AES forward S-box (FIPS-197 Figure 7).
constexpr uint8_t kAesSbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
};

// AES inverse S-box (FIPS-197 Figure 14).
constexpr uint8_t kAesInvSbox[256] = {
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
};

constexpr uint8_t kShiftRows[16] = {0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11};
constexpr uint8_t kInvShiftRows[16] = {0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3};

inline uint8_t AesXtime(uint8_t x) {
  return static_cast<uint8_t>((x << 1) ^ ((x & 0x80u) ? 0x1bu : 0u));
}

inline uint8_t AesMulGf(uint8_t x, uint8_t coeff) {
  uint8_t x2 = AesXtime(x);
  uint8_t x4 = AesXtime(x2);
  uint8_t x8 = AesXtime(x4);
  switch (coeff) {
    case 1:
      return x;
    case 2:
      return x2;
    case 3:
      return static_cast<uint8_t>(x2 ^ x);
    case 9:
      return static_cast<uint8_t>(x8 ^ x);
    case 11:
      return static_cast<uint8_t>(x8 ^ x2 ^ x);
    case 13:
      return static_cast<uint8_t>(x8 ^ x4 ^ x);
    case 14:
      return static_cast<uint8_t>(x8 ^ x4 ^ x2);
    default:
      return 0;
  }
}

inline uint32_t Ror32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

inline uint32_t Rol32(uint32_t x, unsigned n) {
  return (x << n) | (x >> (32u - n));
}

inline uint32_t Sha256BigSigma0(uint32_t x) {
  return Ror32(x, 2) ^ Ror32(x, 13) ^ Ror32(x, 22);
}

inline uint32_t Sha256BigSigma1(uint32_t x) {
  return Ror32(x, 6) ^ Ror32(x, 11) ^ Ror32(x, 25);
}

inline uint32_t Sha256LittleSigma0(uint32_t x) {
  return Ror32(x, 7) ^ Ror32(x, 18) ^ (x >> 3);
}

inline uint32_t Sha256LittleSigma1(uint32_t x) {
  return Ror32(x, 17) ^ Ror32(x, 19) ^ (x >> 10);
}

inline __uint128_t PolyMul(uint64_t a, uint64_t b, unsigned in_bits) {
  __uint128_t res = 0;
  __uint128_t aa = a;
  for (unsigned i = 0; i < in_bits; ++i) {
    if ((b >> i) & 1u) {
      res ^= (aa << i);
    }
  }
  return res;
}

void Sha256Compress4(void* vd, const void* vn, const void* vm, bool is_h2) {
  uint32_t d_in[4];
  uint32_t n_in[4];
  uint32_t w[4];
  std::memcpy(d_in, vd, 16);
  std::memcpy(n_in, vn, 16);
  std::memcpy(w, vm, 16);

  uint32_t x[4];
  uint32_t y[4];
  if (!is_h2) {
    std::memcpy(x, d_in, 16);
    std::memcpy(y, n_in, 16);
  } else {
    std::memcpy(x, n_in, 16);
    std::memcpy(y, d_in, 16);
  }

  for (int e = 0; e < 4; ++e) {
    uint32_t chs = (y[0] & y[1]) ^ (~y[0] & y[2]);
    uint32_t maj = (x[0] & x[1]) ^ (x[0] & x[2]) ^ (x[1] & x[2]);
    uint32_t t = y[3] + Sha256BigSigma1(y[0]) + chs + w[e];
    uint32_t new_x3 = t + x[3];
    uint32_t new_y3 = t + Sha256BigSigma0(x[0]) + maj;
    uint32_t x0 = x[0];
    uint32_t x1 = x[1];
    uint32_t x2 = x[2];
    uint32_t y0 = y[0];
    uint32_t y1 = y[1];
    uint32_t y2 = y[2];
    x[0] = new_y3;
    x[1] = x0;
    x[2] = x1;
    x[3] = x2;
    y[0] = new_x3;
    y[1] = y0;
    y[2] = y1;
    y[3] = y2;
  }

  std::memcpy(vd, is_h2 ? y : x, 16);
}

void Sha1Compress4(void* vd, const void* vn, const void* vm, uint8_t mode) {
  uint32_t d_in[4];
  uint32_t w[4];
  uint32_t e = 0;
  std::memcpy(d_in, vd, 16);
  std::memcpy(&e, vn, 4);
  std::memcpy(w, vm, 16);

  uint32_t a = d_in[0];
  uint32_t b = d_in[1];
  uint32_t c = d_in[2];
  uint32_t d = d_in[3];

  for (int j = 0; j < 4; ++j) {
    uint32_t f = 0;
    if (mode == 0) {
      f = (b & c) | (~b & d);
    } else if (mode == 1) {
      f = b ^ c ^ d;
    } else {
      f = (b & c) | (b & d) | (c & d);
    }
    uint32_t t = Rol32(a, 5) + f + e + w[j];
    e = d;
    d = c;
    c = Rol32(b, 30);
    b = a;
    a = t;
  }

  uint32_t out[4] = {a, b, c, d};
  std::memcpy(vd, out, 16);
}

}  // namespace

void InitState() {
  // ARM64 intrinsics state initialization.
  // Currently a no-op; host MXCSR/rounding mode setup would go here.
}

extern "C" {

void berberis_CryptoAese(void* vd, const void* vn) {
  uint8_t d[16];
  uint8_t n[16];
  uint8_t sb[16];
  uint8_t out[16];
  std::memcpy(d, vd, 16);
  std::memcpy(n, vn, 16);
  for (int i = 0; i < 16; ++i) {
    sb[i] = kAesSbox[static_cast<uint8_t>(d[i] ^ n[i])];
  }
  for (int i = 0; i < 16; ++i) {
    out[i] = sb[kShiftRows[i]];
  }
  std::memcpy(vd, out, 16);
}

void berberis_CryptoAesd(void* vd, const void* vn) {
  uint8_t d[16];
  uint8_t n[16];
  uint8_t in[16];
  uint8_t out[16];
  std::memcpy(d, vd, 16);
  std::memcpy(n, vn, 16);
  for (int i = 0; i < 16; ++i) {
    in[i] = static_cast<uint8_t>(d[i] ^ n[i]);
  }
  for (int i = 0; i < 16; ++i) {
    out[i] = kAesInvSbox[in[kInvShiftRows[i]]];
  }
  std::memcpy(vd, out, 16);
}

void berberis_CryptoAesmc(void* vd, const void* vn) {
  uint8_t in[16];
  uint8_t out[16];
  std::memcpy(in, vn, 16);
  for (int c = 0; c < 4; ++c) {
    uint8_t a0 = in[c * 4 + 0];
    uint8_t a1 = in[c * 4 + 1];
    uint8_t a2 = in[c * 4 + 2];
    uint8_t a3 = in[c * 4 + 3];
    out[c * 4 + 0] = static_cast<uint8_t>(AesMulGf(a0, 2) ^ AesMulGf(a1, 3) ^ a2 ^ a3);
    out[c * 4 + 1] = static_cast<uint8_t>(a0 ^ AesMulGf(a1, 2) ^ AesMulGf(a2, 3) ^ a3);
    out[c * 4 + 2] = static_cast<uint8_t>(a0 ^ a1 ^ AesMulGf(a2, 2) ^ AesMulGf(a3, 3));
    out[c * 4 + 3] = static_cast<uint8_t>(AesMulGf(a0, 3) ^ a1 ^ a2 ^ AesMulGf(a3, 2));
  }
  std::memcpy(vd, out, 16);
}

void berberis_CryptoAesimc(void* vd, const void* vn) {
  uint8_t in[16];
  uint8_t out[16];
  std::memcpy(in, vn, 16);
  for (int c = 0; c < 4; ++c) {
    uint8_t a0 = in[c * 4 + 0];
    uint8_t a1 = in[c * 4 + 1];
    uint8_t a2 = in[c * 4 + 2];
    uint8_t a3 = in[c * 4 + 3];
    out[c * 4 + 0] = static_cast<uint8_t>(AesMulGf(a0, 14) ^ AesMulGf(a1, 11) ^ AesMulGf(a2, 13) ^
                                          AesMulGf(a3, 9));
    out[c * 4 + 1] = static_cast<uint8_t>(AesMulGf(a0, 9) ^ AesMulGf(a1, 14) ^ AesMulGf(a2, 11) ^
                                          AesMulGf(a3, 13));
    out[c * 4 + 2] = static_cast<uint8_t>(AesMulGf(a0, 13) ^ AesMulGf(a1, 9) ^ AesMulGf(a2, 14) ^
                                          AesMulGf(a3, 11));
    out[c * 4 + 3] = static_cast<uint8_t>(AesMulGf(a0, 11) ^ AesMulGf(a1, 13) ^ AesMulGf(a2, 9) ^
                                          AesMulGf(a3, 14));
  }
  std::memcpy(vd, out, 16);
}

void berberis_CryptoPmull8(void* vd, const void* vn, const void* vm, uint32_t q) {
  uint8_t n_bytes[16];
  uint8_t m_bytes[16];
  std::memcpy(n_bytes, vn, 16);
  std::memcpy(m_bytes, vm, 16);
  uint8_t off = q ? 8 : 0;
  uint16_t out[8];
  for (unsigned i = 0; i < 8; ++i) {
    out[i] = static_cast<uint16_t>(PolyMul(n_bytes[off + i], m_bytes[off + i], 8));
  }
  std::memcpy(vd, out, 16);
}

void berberis_CryptoPmull64(void* vd, const void* vn, const void* vm, uint32_t q) {
  uint64_t a = 0;
  uint64_t b = 0;
  size_t off = q ? 8 : 0;
  std::memcpy(&a, static_cast<const uint8_t*>(vn) + off, 8);
  std::memcpy(&b, static_cast<const uint8_t*>(vm) + off, 8);
  __uint128_t res = PolyMul(a, b, 64);
  std::memcpy(vd, &res, 16);
}

void berberis_CryptoSha256H(void* vd, const void* vn, const void* vm) {
  Sha256Compress4(vd, vn, vm, /*is_h2=*/false);
}

void berberis_CryptoSha256H2(void* vd, const void* vn, const void* vm) {
  Sha256Compress4(vd, vn, vm, /*is_h2=*/true);
}

void berberis_CryptoSha256Su0(void* vd, const void* vn) {
  uint32_t d[4];
  uint32_t n0 = 0;
  std::memcpy(d, vd, 16);
  std::memcpy(&n0, vn, 4);
  uint32_t out[4] = {
      d[0] + Sha256LittleSigma0(d[1]),
      d[1] + Sha256LittleSigma0(d[2]),
      d[2] + Sha256LittleSigma0(d[3]),
      d[3] + Sha256LittleSigma0(n0),
  };
  std::memcpy(vd, out, 16);
}

void berberis_CryptoSha256Su1(void* vd, const void* vn, const void* vm) {
  uint32_t d[4];
  uint32_t n[4];
  uint32_t m[4];
  std::memcpy(d, vd, 16);
  std::memcpy(n, vn, 16);
  std::memcpy(m, vm, 16);
  uint32_t nd0 = d[0] + Sha256LittleSigma1(m[2]) + n[1];
  uint32_t nd1 = d[1] + Sha256LittleSigma1(m[3]) + n[2];
  uint32_t nd2 = d[2] + Sha256LittleSigma1(nd0) + n[3];
  uint32_t nd3 = d[3] + Sha256LittleSigma1(nd1) + m[0];
  uint32_t out[4] = {nd0, nd1, nd2, nd3};
  std::memcpy(vd, out, 16);
}

void berberis_CryptoSha1C(void* vd, const void* vn, const void* vm) {
  Sha1Compress4(vd, vn, vm, 0);
}

void berberis_CryptoSha1P(void* vd, const void* vn, const void* vm) {
  Sha1Compress4(vd, vn, vm, 1);
}

void berberis_CryptoSha1M(void* vd, const void* vn, const void* vm) {
  Sha1Compress4(vd, vn, vm, 2);
}

void berberis_CryptoSha1Su0(void* vd, const void* vn, const void* vm) {
  uint32_t d[4];
  uint32_t n[4];
  uint32_t m[4];
  std::memcpy(d, vd, 16);
  std::memcpy(n, vn, 16);
  std::memcpy(m, vm, 16);
  uint32_t out[4] = {
      d[2] ^ d[0] ^ m[0],
      d[3] ^ d[1] ^ m[1],
      n[0] ^ d[2] ^ m[2],
      n[1] ^ d[3] ^ m[3],
  };
  std::memcpy(vd, out, 16);
}

void berberis_CryptoSha1H(void* vd, const void* vn) {
  uint32_t n = 0;
  std::memcpy(&n, vn, 4);
  uint32_t out[4] = {Rol32(n, 30), 0, 0, 0};
  std::memcpy(vd, out, 16);
}

void berberis_CryptoSha1Su1(void* vd, const void* vn) {
  uint32_t d[4];
  uint32_t n[4];
  std::memcpy(d, vd, 16);
  std::memcpy(n, vn, 16);
  for (int i = 0; i < 3; ++i) {
    d[i] = Rol32(d[i] ^ n[i + 1], 1);
  }
  d[3] = Rol32(d[3] ^ d[0], 1);
  std::memcpy(vd, d, 16);
}

}  // extern "C"

}  // namespace berberis::intrinsics
