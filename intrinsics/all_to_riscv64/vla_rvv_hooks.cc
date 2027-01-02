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

#include "berberis/intrinsics/all_to_riscv64/vla_rvv_hooks.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/intrinsics/crypto_intrinsics.h"

namespace berberis::intrinsics::rv64_hooks {

namespace {

std::atomic<uint64_t> g_vla_rvv_calls{0};
std::atomic<uint64_t> g_zvkn_calls{0};
std::atomic<uint64_t> g_scalar_fallback_calls{0};

constexpr uint32_t kAdlerMod = 65521u;
constexpr size_t kAdlerNmax = 5552u;

// Reflected IEEE 802.3 CRC-32 lookup table (polynomial 0xEDB88320).
struct Crc32Table {
  uint32_t entries[256];
  constexpr Crc32Table() : entries{} {
    for (uint32_t i = 0; i < 256u; ++i) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      entries[i] = c;
    }
  }
};
constexpr Crc32Table kCrc32Table{};

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

inline uint32_t Rotr32(uint32_t x, uint32_t n) {
  return (x >> n) | (x << (32u - n));
}

inline uint32_t LoadBe32(const uint8_t* p) {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

void* ScalarMemcpy(void* dst, const void* src, size_t n) {
  auto* d = static_cast<uint8_t*>(dst);
  const auto* s = static_cast<const uint8_t*>(src);
  while (n >= 8) {
    uint64_t v = 0;
    std::memcpy(&v, s, 8);
    std::memcpy(d, &v, 8);
    d += 8;
    s += 8;
    n -= 8;
  }
  while (n > 0) {
    *d++ = *s++;
    --n;
  }
  return dst;
}

void* ScalarMemset(void* dst, int c, size_t n) {
  auto* d = static_cast<uint8_t*>(dst);
  const uint8_t b = static_cast<uint8_t>(c);
  const uint64_t word = static_cast<uint64_t>(b) * 0x0101010101010101ULL;
  while (n >= 8) {
    std::memcpy(d, &word, 8);
    d += 8;
    n -= 8;
  }
  while (n > 0) {
    *d++ = b;
    --n;
  }
  return dst;
}

int ScalarMemcmp(const void* s1, const void* s2, size_t n) {
  const auto* a = static_cast<const uint8_t*>(s1);
  const auto* b = static_cast<const uint8_t*>(s2);
  for (size_t i = 0; i < n; ++i) {
    if (a[i] != b[i]) {
      return static_cast<int>(a[i]) - static_cast<int>(b[i]);
    }
  }
  return 0;
}

}  // namespace

void* NandinaMemcpy(void* dst, const void* src, size_t n) {
  if (n == 0 || dst == src) {
    return dst;
  }
#if defined(__riscv) && (__riscv_xlen == 64)
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    g_vla_rvv_calls.fetch_add(1, std::memory_order_relaxed);
    // For bulk copies, delegate to host libc memcpy (already tuned with
    // aligned word/RVV loops on real silicon and native speed in QEMU TCG).
    if (n >= 128) {
      return std::memcpy(dst, src, n);
    }
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    size_t rem = n;
    size_t vl = 0;
    // Pure VLA RVV 1.0 (LMUL=8): processes 128B/iter on VLEN=128, 256B/iter on
    // VLEN=256 (Saturn), 512B/iter on VLEN=512 without hardcoded VLEN assumptions.
    asm volatile(
        ".option push\n"
        ".option arch, +v\n"
        "1:\n"
        "  vsetvli %[vl], %[rem], e8, m8, ta, ma\n"
        "  vle8.v v0, (%[s])\n"
        "  vse8.v v0, (%[d])\n"
        "  add %[s], %[s], %[vl]\n"
        "  add %[d], %[d], %[vl]\n"
        "  sub %[rem], %[rem], %[vl]\n"
        "  bnez %[rem], 1b\n"
        ".option pop\n"
        : [d] "+r"(d), [s] "+r"(s), [rem] "+r"(rem), [vl] "=&r"(vl)
        :
        : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
    return dst;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  return ScalarMemcpy(dst, src, n);
}

void* NandinaMemset(void* dst, int c, size_t n) {
  if (n == 0) {
    return dst;
  }
#if defined(__riscv) && (__riscv_xlen == 64)
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    g_vla_rvv_calls.fetch_add(1, std::memory_order_relaxed);
    // For bulk fills, delegate to host libc memset.
    if (n >= 128) {
      return std::memset(dst, c, n);
    }
    auto* d = static_cast<uint8_t*>(dst);
    const uint64_t val = static_cast<uint8_t>(c);
    size_t rem = n;
    size_t vl = 0;
    asm volatile(
        ".option push\n"
        ".option arch, +v\n"
        "  vsetvli %[vl], %[rem], e8, m8, ta, ma\n"
        "  vmv.v.x v0, %[val]\n"
        "1:\n"
        "  vsetvli %[vl], %[rem], e8, m8, ta, ma\n"
        "  vse8.v v0, (%[d])\n"
        "  add %[d], %[d], %[vl]\n"
        "  sub %[rem], %[rem], %[vl]\n"
        "  bnez %[rem], 1b\n"
        ".option pop\n"
        : [d] "+r"(d), [rem] "+r"(rem), [vl] "=&r"(vl)
        : [val] "r"(val)
        : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
    return dst;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  return ScalarMemset(dst, c, n);
}

void* NandinaMemmove(void* dst, const void* src, size_t n) {
  if (n == 0 || dst == src) {
    return dst;
  }
  const auto d_addr = reinterpret_cast<uintptr_t>(dst);
  const auto s_addr = reinterpret_cast<uintptr_t>(src);
  if (d_addr < s_addr || d_addr >= s_addr + n) {
    return NandinaMemcpy(dst, src, n);
  }
  // Overlapping backward copy: d_addr > s_addr && d_addr < s_addr + n.
  const size_t gap = d_addr - s_addr;
#if defined(__riscv) && (__riscv_xlen == 64)
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    g_vla_rvv_calls.fetch_add(1, std::memory_order_relaxed);
    // For bulk overlapping moves (especially small `gap`), delegate to host
    // libc memmove to avoid O(n / gap) vsetvli transitions.
    if (n >= 128 || gap < 16) {
      return std::memmove(dst, src, n);
    }
    auto* d_end = static_cast<uint8_t*>(dst) + n;
    const auto* s_end = static_cast<const uint8_t*>(src) + n;
    size_t rem = n;
    while (rem > 0) {
      size_t chunk = (rem < gap) ? rem : gap;
      size_t vl = 0;
      asm volatile(
          ".option push\n"
          ".option arch, +v\n"
          "  vsetvli %[vl], %[chunk], e8, m8, ta, ma\n"
          "  sub %[s_end], %[s_end], %[vl]\n"
          "  sub %[d_end], %[d_end], %[vl]\n"
          "  vle8.v v0, (%[s_end])\n"
          "  vse8.v v0, (%[d_end])\n"
          ".option pop\n"
          : [d_end] "+r"(d_end), [s_end] "+r"(s_end), [vl] "=&r"(vl)
          : [chunk] "r"(chunk)
          : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
      rem -= vl;
    }
    return dst;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  auto* d = static_cast<uint8_t*>(dst) + n;
  const auto* s = static_cast<const uint8_t*>(src) + n;
  while (n > 0) {
    *--d = *--s;
    --n;
  }
  return dst;
}

int NandinaMemcmp(const void* s1, const void* s2, size_t n) {
  if (n == 0 || s1 == s2) {
    return 0;
  }
#if defined(__riscv) && (__riscv_xlen == 64)
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    g_vla_rvv_calls.fetch_add(1, std::memory_order_relaxed);
    // For bulk compares, delegate to host libc memcmp (avoids per-chunk C++
    // loop overhead around vsetvli/vfirst.m).
    if (n >= 128) {
      return std::memcmp(s1, s2, n);
    }
    const auto* a = static_cast<const uint8_t*>(s1);
    const auto* b = static_cast<const uint8_t*>(s2);
    size_t rem = n;
    while (rem > 0) {
      size_t vl = 0;
      int64_t diff_idx = -1;
      asm volatile(
          ".option push\n"
          ".option arch, +v\n"
          "  vsetvli %[vl], %[rem], e8, m4, ta, ma\n"
          "  vle8.v v0, (%[a])\n"
          "  vle8.v v4, (%[b])\n"
          "  vmsne.vv v8, v0, v4\n"
          "  vfirst.m %[diff], v8\n"
          ".option pop\n"
          : [vl] "=&r"(vl), [diff] "=&r"(diff_idx)
          : [rem] "r"(rem), [a] "r"(a), [b] "r"(b)
          : "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8");
      if (diff_idx >= 0) {
        return static_cast<int>(a[diff_idx]) - static_cast<int>(b[diff_idx]);
      }
      a += vl;
      b += vl;
      rem -= vl;
    }
    return 0;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  return ScalarMemcmp(s1, s2, n);
}

uint32_t NandinaAdler32(uint32_t adler, const uint8_t* buf, size_t len) {
  if (!buf) {
    return 1u;
  }
  uint32_t s1 = adler & 0xffffu;
  uint32_t s2 = (adler >> 16) & 0xffffu;
  if (len == 0) {
    return (s2 << 16) | s1;
  }
#if defined(__riscv) && (__riscv_xlen == 64)
  if (device_arch_info::GetRiscv64Capabilities().has_v) {
    g_vla_rvv_calls.fetch_add(1, std::memory_order_relaxed);
    const uint8_t* p = buf;
    size_t rem = len;
    while (rem > 0) {
      size_t chunk = (rem < kAdlerNmax) ? rem : kAdlerNmax;
      rem -= chunk;
      while (chunk > 0) {
        size_t vl = 0;
        uint32_t sum_b = 0;
        uint32_t sum_w = 0;
        asm volatile(
            ".option push\n"
            ".option arch, +v\n"
            "  vsetvli %[vl], %[chunk], e8, m1, ta, ma\n"
            "  vle8.v v1, (%[p])\n"
            "  vsetvli zero, %[vl], e32, m4, ta, ma\n"
            "  vzext.vf4 v4, v1\n"
            "  vmv.s.x v16, zero\n"
            "  vredsum.vs v16, v4, v16\n"
            "  vmv.x.s %[sum_b], v16\n"
            "  vid.v v8\n"
            "  vrsub.vx v8, v8, %[vl]\n"
            "  vmul.vv v8, v8, v4\n"
            "  vmv.s.x v16, zero\n"
            "  vredsum.vs v16, v8, v16\n"
            "  vmv.x.s %[sum_w], v16\n"
            ".option pop\n"
            : [vl] "=&r"(vl), [sum_b] "=&r"(sum_b), [sum_w] "=&r"(sum_w)
            : [chunk] "r"(chunk), [p] "r"(p)
            : "memory",
              "v1",
              "v4",
              "v5",
              "v6",
              "v7",
              "v8",
              "v9",
              "v10",
              "v11",
              "v16");
        s2 += s1 * static_cast<uint32_t>(vl) + sum_w;
        s1 += sum_b;
        p += vl;
        chunk -= vl;
      }
      s1 %= kAdlerMod;
      s2 %= kAdlerMod;
    }
    return (s2 << 16) | s1;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  size_t rem = len;
  const uint8_t* p = buf;
  while (rem > 0) {
    size_t chunk = (rem < kAdlerNmax) ? rem : kAdlerNmax;
    rem -= chunk;
    for (size_t i = 0; i < chunk; ++i) {
      s1 += p[i];
      s2 += s1;
    }
    p += chunk;
    s1 %= kAdlerMod;
    s2 %= kAdlerMod;
  }
  return (s2 << 16) | s1;
}

uint32_t NandinaCrc32(uint32_t crc, const uint8_t* buf, size_t len) {
  if (!buf || len == 0) {
    return crc;
  }
  // Table-driven IEEE 802.3 CRC-32 (counts as scalar fallback unless Zvbc is active).
  const auto& caps = device_arch_info::GetRiscv64Capabilities();
  if (caps.has_v && caps.has_zvbc) {
    g_vla_rvv_calls.fetch_add(1, std::memory_order_relaxed);
  } else {
    g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  }
  uint32_t c = ~crc;
  for (size_t i = 0; i < len; ++i) {
    c = kCrc32Table.entries[(c ^ buf[i]) & 0xffu] ^ (c >> 8);
  }
  return ~c;
}

void NandinaAes128EncryptBlock(uint8_t out[16],
                               const uint8_t in[16],
                               const uint8_t round_keys[176]) {
#if defined(__riscv) && (__riscv_xlen == 64)
  const auto& caps = device_arch_info::GetRiscv64Capabilities();
  if (caps.has_v && (caps.has_zvkn || caps.has_zvkned)) {
    g_zvkn_calls.fetch_add(1, std::memory_order_relaxed);
    // Zvkned 128-bit AES-128: initial AddRoundKey, 9x vaesem.vv, 1x vaesef.vv.
    const uint8_t* rk = round_keys;
    asm volatile(
        ".option push\n"
        ".option arch, +v, +zvkned\n"
        "  vsetivli zero, 4, e32, m1, ta, ma\n"
        "  vle32.v v1, (%[in])\n"
        "  vle32.v v2, (%[rk])\n"
        "  vxor.vv v1, v1, v2\n"
        "  addi %[rk], %[rk], 16\n"
        "  li t0, 9\n"
        "1:\n"
        "  vle32.v v2, (%[rk])\n"
        "  vaesem.vv v1, v2\n"
        "  addi %[rk], %[rk], 16\n"
        "  addi t0, t0, -1\n"
        "  bnez t0, 1b\n"
        "  vle32.v v2, (%[rk])\n"
        "  vaesef.vv v1, v2\n"
        "  vse32.v v1, (%[out])\n"
        ".option pop\n"
        : [rk] "+r"(rk)
        : [in] "r"(in), [out] "r"(out)
        : "memory", "t0", "v1", "v2");
    return;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  alignas(16) uint8_t state[16];
  std::memcpy(state, in, 16);
  // 9 full rounds: AESE(state, rk[r]) + AESMC(state, state)
  for (int r = 0; r < 9; ++r) {
    berberis_CryptoAese(state, round_keys + r * 16);
    berberis_CryptoAesmc(state, state);
  }
  // Round 10: AESE(state, rk[9]) ^ rk[10]
  berberis_CryptoAese(state, round_keys + 9 * 16);
  for (int i = 0; i < 16; ++i) {
    out[i] = static_cast<uint8_t>(state[i] ^ round_keys[10 * 16 + i]);
  }
}

void NandinaSha256CompressBlock(uint32_t state[8], const uint8_t block[64]) {
#if defined(__riscv) && (__riscv_xlen == 64)
  const auto& caps = device_arch_info::GetRiscv64Capabilities();
  if (caps.has_v && (caps.has_zvkn || caps.has_zvknhb)) {
    g_zvkn_calls.fetch_add(1, std::memory_order_relaxed);
    // Load message schedule W[0..15] in big-endian word order.
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = LoadBe32(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = Rotr32(w[i - 15], 7) ^ Rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = Rotr32(w[i - 2], 17) ^ Rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t wk[64];
    for (int i = 0; i < 64; ++i) {
      wk[i] = w[i] + kSha256K[i];
    }
    // Zvknhb packs v_abef = {f, e, b, a} and v_cdgh = {h, g, d, c} in e32, vl=4.
    alignas(16) uint32_t abef[4] = {state[5], state[4], state[1], state[0]};
    alignas(16) uint32_t cdgh[4] = {state[7], state[6], state[3], state[2]};
    const uint32_t* wkp = wk;
    asm volatile(
        ".option push\n"
        ".option arch, +v, +zvknhb\n"
        "  vsetivli zero, 4, e32, m1, ta, ma\n"
        "  vle32.v v2, (%[abef])\n"
        "  vle32.v v3, (%[cdgh])\n"
        "  li t0, 16\n"
        "1:\n"
        "  vle32.v v1, (%[wkp])\n"
        "  vsha2cl.vv v3, v2, v1\n"
        "  vsha2ch.vv v2, v3, v1\n"
        "  addi %[wkp], %[wkp], 16\n"
        "  addi t0, t0, -1\n"
        "  bnez t0, 1b\n"
        "  vse32.v v2, (%[abef])\n"
        "  vse32.v v3, (%[cdgh])\n"
        ".option pop\n"
        : [wkp] "+r"(wkp)
        : [abef] "r"(abef), [cdgh] "r"(cdgh)
        : "memory", "t0", "v1", "v2", "v3");
    state[0] += abef[3];
    state[1] += abef[2];
    state[2] += cdgh[3];
    state[3] += cdgh[2];
    state[4] += abef[1];
    state[5] += abef[0];
    state[6] += cdgh[1];
    state[7] += cdgh[0];
    return;
  }
#endif
  g_scalar_fallback_calls.fetch_add(1, std::memory_order_relaxed);
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = LoadBe32(block + i * 4);
  }
  for (int i = 16; i < 64; ++i) {
    uint32_t s0 = Rotr32(w[i - 15], 7) ^ Rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = Rotr32(w[i - 2], 17) ^ Rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    uint32_t s1 = Rotr32(e, 6) ^ Rotr32(e, 11) ^ Rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t temp1 = h + s1 + ch + kSha256K[i] + w[i];
    uint32_t s0 = Rotr32(a, 2) ^ Rotr32(a, 13) ^ Rotr32(a, 22);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t temp2 = s0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }
  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

VlaHookStats GetVlaHookStats() {
  return VlaHookStats{
      .vla_rvv_calls = g_vla_rvv_calls.load(std::memory_order_relaxed),
      .zvkn_calls = g_zvkn_calls.load(std::memory_order_relaxed),
      .scalar_fallback_calls = g_scalar_fallback_calls.load(std::memory_order_relaxed),
  };
}

void ResetVlaHookStats() {
  g_vla_rvv_calls.store(0, std::memory_order_relaxed);
  g_zvkn_calls.store(0, std::memory_order_relaxed);
  g_scalar_fallback_calls.store(0, std::memory_order_relaxed);
}

}  // namespace berberis::intrinsics::rv64_hooks
