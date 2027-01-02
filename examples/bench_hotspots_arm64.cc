// Project Nandina — Comprehensive CLI Hotspot & Workload Test Suite
//
// Self-contained C++17 benchmark/test suite compiled for BOTH:
//   - aarch64-linux-gnu (translated by Nandina on RV64)
//   - riscv64-linux-gnu (native RV64 + RVV 1.0 baseline)
//
// Isolates 8 distinct translator & runtime hotspot classes with deterministic
// FNV-1a checksums so ARM64-translated and native RV64 outputs can be verified
// for bit-exact parity before and after every DynaRec optimization.
//
// Usage:
//   bench_hotspots_arm64 [--scale N] [--kernel NAME] [--checksum]

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t FnvMix64(uint64_t h, uint64_t v) {
  h ^= v;
  h *= kFnvPrime;
  return h;
}

inline uint64_t FnvMixBytes(uint64_t h, const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    h ^= data[i];
    h *= kFnvPrime;
  }
  return h;
}

inline uint64_t NowNs() {
  using clock = std::chrono::steady_clock;
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          clock::now().time_since_epoch())
          .count());
}

// ---------------------------------------------------------------------------
// 1. tight_alu_loop: Isolates in-region self-loop GPR spill/reload overhead
// ---------------------------------------------------------------------------
__attribute__((noinline)) uint64_t KernelTightAluLoop(uint32_t scale) {
  const uint64_t iters = 4000000ULL * scale;
  uint64_t a = 0x123456789abcdef0ULL;
  uint64_t b = 0xfedcba9876543210ULL;
  uint64_t c = 0x0f1e2d3c4b5a6978ULL;
  uint64_t d = 0x9e3779b97f4a7c15ULL;
  for (uint64_t i = 0; i < iters; ++i) {
    a = (a + b) ^ (c >> 7);
    b = (b * 6364136223846793005ULL) + d;
    c = (c ^ a) + (b << 5);
    d += 0x9e3779b97f4a7c15ULL;
  }
  return FnvMix64(FnvMix64(FnvMix64(FnvMix64(kFnvOffset, a), b), c), d);
}

// ---------------------------------------------------------------------------
// 2. branchy_bsearch_sort: Isolates NZCV liveness, CMP+B.cond/CSEL, Zba/Zbb
// ---------------------------------------------------------------------------
__attribute__((noinline)) uint64_t KernelBranchyBsearchSort(uint32_t scale) {
  const size_t n = 4096;
  std::vector<uint32_t> data(n);
  uint64_t h = kFnvOffset;
  uint32_t rng = 0x13579bdfU;
  for (uint32_t round = 0; round < 6 * scale; ++round) {
    for (size_t i = 0; i < n; ++i) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      data[i] = rng;
    }
    std::sort(data.begin(), data.end());

    uint64_t found = 0;
    for (uint32_t q = 0; q < 8192; ++q) {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      uint32_t target = (q & 1) ? data[rng & (n - 1)] : rng;
      size_t lo = 0;
      size_t hi = n;
      while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        uint32_t v = data[mid];
        if (v < target) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo < n && data[lo] == target) {
        found += lo + 1;
      } else {
        found ^= (lo << 1);
      }
    }
    h = FnvMix64(h, found ^ data[0] ^ data[n - 1]);
  }
  return h;
}

// ---------------------------------------------------------------------------
// 3. indirect_vcall_pic: Isolates BLR inline PIC, BR jump table, BL/RET shadow
// ---------------------------------------------------------------------------
struct OpBase {
  virtual ~OpBase() = default;
  virtual uint64_t Eval(uint64_t x, uint64_t y) const = 0;
};

struct OpAdd final : OpBase {
  uint64_t Eval(uint64_t x, uint64_t y) const override {
    return (x + y * 3) ^ (x >> 5);
  }
};

struct OpXor final : OpBase {
  uint64_t Eval(uint64_t x, uint64_t y) const override {
    return (x ^ (y << 3)) + 0x9e3779b9ULL;
  }
};

struct OpMul final : OpBase {
  uint64_t Eval(uint64_t x, uint64_t y) const override {
    return (x * 0x2545f4914f6cdd1dULL) ^ y;
  }
};

struct OpRot final : OpBase {
  uint64_t Eval(uint64_t x, uint64_t y) const override {
    return ((x << 13) | (x >> 51)) + (y ^ 0x55555555ULL);
  }
};

__attribute__((noinline)) uint64_t JumpTableStep(uint64_t acc, uint32_t op) {
  switch (op & 15U) {
    case 0: return acc + 17;
    case 1: return acc ^ 0x12345678ULL;
    case 2: return acc * 33 + 1;
    case 3: return (acc << 7) ^ (acc >> 3);
    case 4: return acc - 0x9e3779b9ULL;
    case 5: return (acc >> 11) + (acc << 5);
    case 6: return acc ^ (acc >> 17);
    case 7: return acc + (acc << 2) + 9;
    case 8: return (acc * 131) ^ 0xf0f0f0f0ULL;
    case 9: return (acc >> 1) + 0xabcdef01ULL;
    case 10: return acc ^ (acc << 9);
    case 11: return acc + 0x31415926ULL;
    case 12: return (acc << 3) - (acc >> 5);
    case 13: return acc ^ 0xdeadbeefcafebabeULL;
    case 14: return (acc * 17) + (acc >> 13);
    default: return acc + 1;
  }
}

__attribute__((noinline)) uint64_t RecursiveTreeWalk(uint32_t depth, uint64_t seed) {
  if (depth == 0) {
    return seed ^ 0x5a5a5a5a5a5a5a5aULL;
  }
  uint64_t l = RecursiveTreeWalk(depth - 1, seed * 3 + 1);
  uint64_t r = RecursiveTreeWalk(depth - 1, seed * 5 + 7);
  return (l ^ (r << 1)) + depth;
}

__attribute__((noinline)) uint64_t KernelIndirectVcallPic(uint32_t scale) {
  OpAdd op0;
  OpXor op1;
  OpMul op2;
  OpRot op3;
  const OpBase* ops[4] = {&op0, &op1, &op2, &op3};

  uint64_t acc = 0x1020304050607080ULL;
  const uint32_t n = 400000 * scale;
  // Phase A: Monomorphic virtual call
  for (uint32_t i = 0; i < n; ++i) {
    const OpBase* obj = ops[0];
    acc = obj->Eval(acc, i);
  }
  // Phase B: Bimorphic virtual call (hits 2-entry inline PIC)
  for (uint32_t i = 0; i < n; ++i) {
    const OpBase* obj = ops[i & 1U];
    acc = obj->Eval(acc, i);
  }
  // Phase C: Dense 16-entry jump table
  for (uint32_t i = 0; i < n; ++i) {
    acc = JumpTableStep(acc, static_cast<uint32_t>(acc ^ i));
  }
  // Phase D: Recursive BL/RET shadow stack
  for (uint32_t i = 0; i < 60 * scale; ++i) {
    acc ^= RecursiveTreeWalk(11, acc + i);
  }
  return FnvMix64(kFnvOffset, acc);
}

// ---------------------------------------------------------------------------
// 4. mem_bulk_adler32: Isolates memcpy/memset/memcmp + Adler-32 + CRC-32
// ---------------------------------------------------------------------------
__attribute__((noinline)) uint32_t ComputeAdler32(const uint8_t* buf, size_t len) {
  uint32_t s1 = 1;
  uint32_t s2 = 0;
  constexpr uint32_t kMod = 65521;
  size_t i = 0;
  while (i < len) {
    size_t chunk = std::min<size_t>(len - i, 5552);
    for (size_t j = 0; j < chunk; ++j) {
      s1 += buf[i + j];
      s2 += s1;
    }
    s1 %= kMod;
    s2 %= kMod;
    i += chunk;
  }
  return (s2 << 16) | s1;
}

__attribute__((noinline)) uint32_t ComputeCrc32(const uint8_t* buf, size_t len) {
  static uint32_t table[256];
  static bool init = false;
  if (!init) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1U) ? (0xedb88320U ^ (c >> 1)) : (c >> 1);
      }
      table[i] = c;
    }
    init = true;
  }
  uint32_t crc = 0xffffffffU;
  for (size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ buf[i]) & 0xffU] ^ (crc >> 8);
  }
  return crc ^ 0xffffffffU;
}

__attribute__((noinline)) uint64_t KernelMemBulkAdler32(uint32_t scale) {
  constexpr size_t kBufSize = 262144;
  std::vector<uint8_t> src(kBufSize);
  std::vector<uint8_t> dst(kBufSize);
  for (size_t i = 0; i < kBufSize; ++i) {
    src[i] = static_cast<uint8_t>((i * 131 + 17) ^ (i >> 5));
  }
  uint64_t h = kFnvOffset;
  for (uint32_t r = 0; r < 16 * scale; ++r) {
    std::memset(dst.data(), static_cast<int>(r & 0xffU), kBufSize);
    std::memcpy(dst.data(), src.data(), kBufSize);
    std::memmove(dst.data() + 37, dst.data() + 13, kBufSize - 64);
    int cmp = std::memcmp(dst.data(), src.data(), kBufSize);
    int cmp_sign = (cmp < 0) ? -1 : (cmp > 0 ? 1 : 0);
    uint32_t a = ComputeAdler32(dst.data(), kBufSize);
    uint32_t c = ComputeCrc32(dst.data(), kBufSize);
    src[r & (kBufSize - 1)] ^= static_cast<uint8_t>(a ^ c);
    h = FnvMix64(h, ((static_cast<uint64_t>(a) << 32) | c) ^ static_cast<uint32_t>(cmp_sign));
  }
  return h;
}

// ---------------------------------------------------------------------------
// 5. neon_gemm_4x4_f32: Isolates NEON float32 vector register pressure (v0-v31)
// ---------------------------------------------------------------------------
__attribute__((noinline)) void MatMul4x4Step(const float* a,
                                             const float* b,
                                             float* out) {
#if defined(__aarch64__)
  float32x4_t b0 = vld1q_f32(b + 0);
  float32x4_t b1 = vld1q_f32(b + 4);
  float32x4_t b2 = vld1q_f32(b + 8);
  float32x4_t b3 = vld1q_f32(b + 12);
  for (int r = 0; r < 4; ++r) {
    const float* ar = a + r * 4;
    float32x4_t acc = vmulq_n_f32(b0, ar[0]);
    acc = vmlaq_n_f32(acc, b1, ar[1]);
    acc = vmlaq_n_f32(acc, b2, ar[2]);
    acc = vmlaq_n_f32(acc, b3, ar[3]);
    vst1q_f32(out + r * 4, acc);
  }
#else
  for (int r = 0; r < 4; ++r) {
    const float* ar = a + r * 4;
    for (int c = 0; c < 4; ++c) {
      float acc = ar[0] * b[0 * 4 + c];
      acc += ar[1] * b[1 * 4 + c];
      acc += ar[2] * b[2 * 4 + c];
      acc += ar[3] * b[3 * 4 + c];
      out[r * 4 + c] = acc;
    }
  }
#endif
}

__attribute__((noinline)) uint64_t KernelNeonGemm4x4F32(uint32_t scale) {
  alignas(16) float a[16] = {
      0.99f, 0.02f, -0.01f, 0.01f,
      -0.02f, 0.98f, 0.03f, -0.01f,
      0.01f, -0.03f, 0.99f, 0.02f,
      -0.01f, 0.01f, -0.02f, 0.98f,
  };
  alignas(16) float b[16] = {
      1.01f, -0.01f, 0.02f, -0.01f,
      0.01f, 1.01f, -0.02f, 0.01f,
      -0.02f, 0.02f, 1.00f, -0.01f,
      0.01f, -0.01f, 0.01f, 1.01f,
  };
  alignas(16) float out[16];
  const uint32_t iters = 250000 * scale;
  uint64_t h = kFnvOffset;
  for (uint32_t i = 0; i < iters; ++i) {
    MatMul4x4Step(a, b, out);
    // Keep values bounded and deterministic across ARM64/RV64 without chaotic drift.
    for (int k = 0; k < 16; ++k) {
      float v = out[k];
      if (v > 2.0f) v -= 2.0f;
      if (v < -2.0f) v += 2.0f;
      a[k] = v;
    }
    if ((i & 0xffU) == 0xffU) {
      for (int k = 0; k < 16; ++k) {
        int64_t q = static_cast<int64_t>(std::llround(static_cast<double>(a[k]) * 100.0));
        h = FnvMix64(h, static_cast<uint64_t>(q));
      }
      // Reset to deterministic non-chaotic state every 256 iterations.
      for (int k = 0; k < 16; ++k) {
        a[k] = 0.05f * static_cast<float>(((i + k) % 19) - 9);
      }
    }
  }
  return h;
}

// ---------------------------------------------------------------------------
// 6. neon_rgba_blur_u8: Isolates integer NEON u8/u16 widen/narrow/shift/TBL
// ---------------------------------------------------------------------------
__attribute__((noinline)) uint64_t KernelNeonRgbaBlurU8(uint32_t scale) {
  constexpr size_t kPixels = 32768;  // 128 KiB RGBA buffer
  constexpr size_t kBytes = kPixels * 4;
  std::vector<uint8_t> src(kBytes);
  std::vector<uint8_t> dst(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    src[i] = static_cast<uint8_t>((i * 73 + 29) & 0xffU);
  }
  alignas(16) const uint8_t swizzle[16] = {
      2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15};

  for (uint32_t r = 0; r < 40 * scale; ++r) {
#if defined(__aarch64__)
    uint8x16_t tbl_idx = vld1q_u8(swizzle);
    for (size_t i = 0; i + 32 <= kBytes; i += 16) {
      uint8x16_t p0 = vld1q_u8(src.data() + i);
      uint8x16_t p1 = vld1q_u8(src.data() + i + 4);
      uint8x16_t p2 = vld1q_u8(src.data() + i + 8);
      uint8x16_t p3 = vld1q_u8(src.data() + i + 12);
      uint16x8_t lo01 = vaddl_u8(vget_low_u8(p0), vget_low_u8(p1));
      uint16x8_t lo23 = vaddl_u8(vget_low_u8(p2), vget_low_u8(p3));
      uint16x8_t hi01 = vaddl_u8(vget_high_u8(p0), vget_high_u8(p1));
      uint16x8_t hi23 = vaddl_u8(vget_high_u8(p2), vget_high_u8(p3));
      uint8x8_t avg_lo = vshrn_n_u16(vaddq_u16(lo01, lo23), 2);
      uint8x8_t avg_hi = vshrn_n_u16(vaddq_u16(hi01, hi23), 2);
      uint8x16_t combined = vcombine_u8(avg_lo, avg_hi);
      uint8x16_t bgra = vqtbl1q_u8(combined, tbl_idx);
      vst1q_u8(dst.data() + i, bgra);
    }
#else
    for (size_t i = 0; i + 32 <= kBytes; i += 16) {
      uint8_t tmp[16];
      for (size_t k = 0; k < 16; ++k) {
        uint16_t sum = static_cast<uint16_t>(src[i + k]) +
                       static_cast<uint16_t>(src[i + 4 + k]) +
                       static_cast<uint16_t>(src[i + 8 + k]) +
                       static_cast<uint16_t>(src[i + 12 + k]);
        tmp[k] = static_cast<uint8_t>(sum >> 2);
      }
      for (size_t k = 0; k < 16; ++k) {
        dst[i + k] = tmp[swizzle[k]];
      }
    }
#endif
    std::swap(src, dst);
  }
  return FnvMixBytes(kFnvOffset, src.data(), kBytes - 32);
}

// ---------------------------------------------------------------------------
// 7. fp64_nbody_sim: Isolates scalar FP64, FPCR guard elision, fcmpe/fcsel
// ---------------------------------------------------------------------------
struct Body {
  double x, y, z;
  double vx, vy, vz;
  double mass;
};

__attribute__((noinline)) uint64_t KernelFp64NbodySim(uint32_t scale) {
  constexpr size_t kBodies = 48;
  std::array<Body, kBodies> bodies;
  for (size_t i = 0; i < kBodies; ++i) {
    double fi = static_cast<double>(i + 1);
    bodies[i] = {
        std::sin(fi * 0.7) * 2.0,
        std::cos(fi * 1.1) * 2.0,
        std::sin(fi * 0.3) * 1.5,
        0.01 * std::cos(fi),
        -0.01 * std::sin(fi),
        0.005 * std::sin(fi * 2.0),
        0.001 * (1.0 + (i % 7)),
    };
  }
  constexpr double kDt = 0.005;
  constexpr double kSoft = 1e-4;
  const uint32_t steps = 120 * scale;
  for (uint32_t s = 0; s < steps; ++s) {
    for (size_t i = 0; i < kBodies; ++i) {
      double ax = 0.0, ay = 0.0, az = 0.0;
      const double xi = bodies[i].x;
      const double yi = bodies[i].y;
      const double zi = bodies[i].z;
      for (size_t j = 0; j < kBodies; ++j) {
        if (i == j) continue;
        double dx = bodies[j].x - xi;
        double dy = bodies[j].y - yi;
        double dz = bodies[j].z - zi;
        double dist2 = dx * dx + dy * dy + dz * dz + kSoft;
        double inv_dist = 1.0 / std::sqrt(dist2);
        double inv_dist3 = inv_dist * inv_dist * inv_dist;
        double f = bodies[j].mass * inv_dist3;
        ax += dx * f;
        ay += dy * f;
        az += dz * f;
      }
      bodies[i].vx += ax * kDt;
      bodies[i].vy += ay * kDt;
      bodies[i].vz += az * kDt;
    }
    for (size_t i = 0; i < kBodies; ++i) {
      bodies[i].x += bodies[i].vx * kDt;
      bodies[i].y += bodies[i].vy * kDt;
      bodies[i].z += bodies[i].vz * kDt;
    }
  }
  double energy = 0.0;
  for (const auto& b : bodies) {
    energy += b.x * 1.1 + b.y * 1.3 + b.z * 1.7 + b.vx + b.vy + b.vz;
  }
  int64_t q = static_cast<int64_t>(std::llround(energy * 1e6));
  return FnvMix64(kFnvOffset, static_cast<uint64_t>(q));
}

// ---------------------------------------------------------------------------
// 8. crypto_chacha20_mix: Isolates 32-bit ROR/EOR/ADD (Zbb) & 16-GPR pressure
// ---------------------------------------------------------------------------
inline uint32_t Rotl32(uint32_t x, int n) {
  return (x << n) | (x >> (32 - n));
}

inline void QuarterRound(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  a += b; d ^= a; d = Rotl32(d, 16);
  c += d; b ^= c; b = Rotl32(b, 12);
  a += b; d ^= a; d = Rotl32(d, 8);
  c += d; b ^= c; b = Rotl32(b, 7);
}

__attribute__((noinline)) uint64_t KernelCryptoChaCha20Mix(uint32_t scale) {
  uint32_t state[16] = {
      0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U,
      0x03020100U, 0x07060504U, 0x0b0a0908U, 0x0f0e0d0cU,
      0x13121110U, 0x17161514U, 0x1b1a1918U, 0x1f1e1d1cU,
      0x00000001U, 0x09000000U, 0x4a000000U, 0x00000000U,
  };
  uint32_t work[16];
  uint64_t h = kFnvOffset;
  const uint32_t blocks = 120000 * scale;
  for (uint32_t blk = 0; blk < blocks; ++blk) {
    state[12] = blk + 1;
    std::memcpy(work, state, sizeof(work));
    for (int r = 0; r < 10; ++r) {
      QuarterRound(work[0], work[4], work[8], work[12]);
      QuarterRound(work[1], work[5], work[9], work[13]);
      QuarterRound(work[2], work[6], work[10], work[14]);
      QuarterRound(work[3], work[7], work[11], work[15]);
      QuarterRound(work[0], work[5], work[10], work[15]);
      QuarterRound(work[1], work[6], work[11], work[12]);
      QuarterRound(work[2], work[7], work[8], work[13]);
      QuarterRound(work[3], work[4], work[9], work[14]);
    }
    uint64_t fold = 0;
    for (int i = 0; i < 16; ++i) {
      fold ^= static_cast<uint64_t>(work[i] + state[i]) << ((i & 1) * 32);
    }
    h = FnvMix64(h, fold);
  }
  return h;
}

struct KernelEntry {
  const char* name;
  uint64_t (*fn)(uint32_t);
};

constexpr KernelEntry kKernels[] = {
    {"tight_alu_loop", KernelTightAluLoop},
    {"branchy_bsearch_sort", KernelBranchyBsearchSort},
    {"indirect_vcall_pic", KernelIndirectVcallPic},
    {"mem_bulk_adler32", KernelMemBulkAdler32},
    {"neon_gemm_4x4_f32", KernelNeonGemm4x4F32},
    {"neon_rgba_blur_u8", KernelNeonRgbaBlurU8},
    {"fp64_nbody_sim", KernelFp64NbodySim},
    {"crypto_chacha20_mix", KernelCryptoChaCha20Mix},
};

}  // namespace

int main(int argc, char** argv) {
  uint32_t scale = 1;
  const char* filter = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--scale") == 0 && i + 1 < argc) {
      scale = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
      if (scale == 0) scale = 1;
    } else if (std::strcmp(argv[i], "--kernel") == 0 && i + 1 < argc) {
      filter = argv[++i];
    }
  }

  uint64_t total_hash = kFnvOffset;
  double total_ms = 0.0;
  for (const auto& k : kKernels) {
    if (filter && std::strcmp(filter, k.name) != 0) continue;
    uint64_t t0 = NowNs();
    uint64_t h = k.fn(scale);
    uint64_t t1 = NowNs();
    double ms = static_cast<double>(t1 - t0) / 1e6;
    total_ms += ms;
    total_hash = FnvMix64(total_hash, h);
    std::printf("KERNEL=%-22s CHECKSUM=%016llx ELAPSED_MS=%.2f\n",
                k.name,
                static_cast<unsigned long long>(h),
                ms);
  }
  std::printf("CHECKSUM=%016llx\n", static_cast<unsigned long long>(total_hash));
  std::printf("ELAPSED_MS=%.2f\n", total_ms);
  return 0;
}
