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

// Targeted ARM64 microbenchmark exercising Nandina's RVA23 DynaRec fast-paths:
//   1. Zicond  : CSEL / CSINC / CSINV / CSNEG
//   2. Zalasr  : STLR* / LDAR* (8/16/32/64-bit acquire-release)
//   3. Zfa     : FMOV #imm + FJCVTZS (Armv8.3-JSCVT)
//   4. Zvbb    : NEON RBIT / CNT / CLZ / BIC / REV64 / REV32 / REV16
//
// Usage: bench_rva23_arm64 [--iters N]

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

uint64_t Fnv1a64Step(uint64_t h, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    h ^= (v >> (i * 8)) & 0xffULL;
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t BenchZicondCsel(int iters) {
  uint64_t a = 0x123456789abcdef1ULL;
  uint64_t b = 0xfedcba9876543213ULL;
  uint64_t acc = 0;
  for (int i = 0; i < iters; ++i) {
    uint64_t r0, r1, r2, r3;
    asm volatile(
        "tst %[a], #1\n"
        "csel %[r0], %[a], %[b], eq\n"
        "csinc %[r1], %[b], %[a], ne\n"
        "csinv %[r2], %[r0], %[r1], eq\n"
        "csneg %[r3], %[r2], %[r0], ne\n"
        : [r0] "=&r"(r0), [r1] "=&r"(r1), [r2] "=&r"(r2), [r3] "=&r"(r3)
        : [a] "r"(a), [b] "r"(b)
        : "cc");
    a = r1 ^ (r3 >> 3) ^ static_cast<uint64_t>(i);
    b = r2 + (r0 << 1) + 1;
    acc ^= r3;
  }
  return acc;
}

uint64_t BenchZalasrLdarStlr(int iters) {
  alignas(16) volatile uint64_t slot64 = 0x8000000080008080ULL;
  uint64_t acc = 0x0123456789abcdefULL;
  for (int i = 0; i < iters; ++i) {
    uint64_t v64, v32, v16, v8;
    asm volatile(
        "stlr %[in], [%[p]]\n"
        "ldar %[v64], [%[p]]\n"
        "ldar %w[v32], [%[p]]\n"
        "ldarh %w[v16], [%[p]]\n"
        "ldarb %w[v8], [%[p]]\n"
        : [v64] "=&r"(v64), [v32] "=&r"(v32), [v16] "=&r"(v16), [v8] "=&r"(v8)
        : [in] "r"(acc), [p] "r"(&slot64)
        : "memory");
    acc = (v64 ^ (v32 << 17) ^ (v16 << 7) ^ v8) + 0x9e3779b97f4a7c15ULL;
  }
  return acc;
}

uint64_t BenchZfaFmovFjcvtzs(int iters) {
  uint64_t acc = 0;
  double d = -12345.5;
  for (int i = 0; i < iters; ++i) {
    uint32_t out_w = 0;
    uint32_t flags = 0;
    double c1, c2;
    asm volatile(
        "fmov %d[c1], #1.5\n"
        "fmov %d[c2], #-1.0\n"
        "fadd %d[d], %d[d], %d[c1]\n"
        "fadd %d[d], %d[d], %d[c2]\n"
        // fjcvtzs w0, d0 -> use explicit registers for baseline assembler compat
        "fmov d0, %d[d]\n"
        ".inst 0x1e7e0000\n"  // fjcvtzs w0, d0
        "mov %w[out_w], w0\n"
        "mrs %x[flags], nzcv\n"
        : [c1] "=&w"(c1), [c2] "=&w"(c2), [d] "+w"(d),
          [out_w] "=&r"(out_w), [flags] "=&r"(flags)
        :
        : "d0", "x0", "cc");
    acc = Fnv1a64Step(acc, (static_cast<uint64_t>(out_w) << 32) | flags);
    if ((i & 0x3ff) == 0) {
      d = -d * 0.5 + 2147483648.0 * ((i & 0x400) ? 1.0 : 0.0);
    }
  }
  return acc;
}

uint64_t BenchZvbbNeon(int iters) {
  alignas(16) uint64_t v1[2] = {0x0123456789abcdefULL, 0xfedcba9876543210ULL};
  alignas(16) uint64_t v2[2] = {0xf0f0f0f00f0f0f0fULL, 0x55aa55aa00ff00ffULL};
  alignas(16) uint64_t out[2] = {0, 0};
  for (int i = 0; i < iters; ++i) {
    asm volatile(
        "ld1 {v0.16b}, [%[p1]]\n"
        "ld1 {v1.16b}, [%[p2]]\n"
        "bic v2.16b, v0.16b, v1.16b\n"
        "rbit v3.16b, v2.16b\n"
        "cnt v4.16b, v3.16b\n"
        "clz v5.4s, v3.4s\n"
        "rev64 v6.16b, v3.16b\n"
        "rev32 v7.16b, v6.16b\n"
        "rev16 v6.16b, v7.16b\n"
        "eor v0.16b, v0.16b, v4.16b\n"
        "eor v0.16b, v0.16b, v5.16b\n"
        "eor v0.16b, v0.16b, v6.16b\n"
        "st1 {v0.16b}, [%[po]]\n"
        :
        : [p1] "r"(v1), [p2] "r"(v2), [po] "r"(out)
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "memory");
    v1[0] = out[0] + 1;
    v1[1] = out[1] ^ 0x5a5a5a5a5a5a5a5aULL;
  }
  return out[0] ^ out[1];
}

struct KernelResult {
  const char* name;
  uint64_t checksum;
  double ms;
};

template <typename Fn>
KernelResult RunKernel(const char* name, Fn fn, int iters) {
  auto t0 = std::chrono::steady_clock::now();
  uint64_t c = fn(iters);
  auto t1 = std::chrono::steady_clock::now();
  double ms = static_cast<double>(
                  std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()) /
              1000.0;
  return {name, c, ms};
}

}  // namespace

int main(int argc, char** argv) {
  int iters = 20000;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      iters = std::atoi(argv[++i]);
    }
  }
  if (iters < 1) iters = 1;

  const KernelResult results[4] = {
      RunKernel("zicond_csel", BenchZicondCsel, iters),
      RunKernel("zalasr_ldar_stlr", BenchZalasrLdarStlr, iters),
      RunKernel("zfa_fmov_fjcvtzs", BenchZfaFmovFjcvtzs, iters),
      RunKernel("zvbb_neon_bitmanip", BenchZvbbNeon, iters),
  };

  uint64_t combined = 14695981039346656037ULL;
  double total_ms = 0.0;
  for (const auto& r : results) {
    std::printf("KERNEL=%s CHECKSUM=%016llx ELAPSED_MS=%.2f\n",
                r.name,
                static_cast<unsigned long long>(r.checksum),
                r.ms);
    combined = Fnv1a64Step(combined, r.checksum);
    total_ms += r.ms;
  }
  std::printf("CHECKSUM=%016llx\n", static_cast<unsigned long long>(combined));
  std::printf("ELAPSED_MS=%.2f\n", total_ms);
  return 0;
}
