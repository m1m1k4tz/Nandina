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

// Official Project Nandina CLI 3D Raymarcher Benchmark (ARM64 -> RISC-V64).
//
// Self-contained C++17 (no exceptions, no RTTI, no external libraries) analytic
// SDF raymarcher with soft shadows, ambient occlusion, Fresnel reflections, and
// 24-bit ANSI half-block ('▀') terminal rendering.
//
// Usage:
//   raymarcher_arm64 [--checksum] [--width W] [--height H]
//
// Modes:
//   default    : Renders a 24-bit truecolor ANSI half-block frame to stdout.
//   --checksum : Suppresses ANSI escape sequences and prints a deterministic
//                64-bit FNV-1a digest of the raw RGB framebuffer plus timing,
//                suitable for bit-exact validation across interpreter, RVV=1,
//                and RVV=0 translation modes.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

struct Vec3 {
  float x;
  float y;
  float z;
};

inline Vec3 MakeVec3(float x, float y, float z) {
  return Vec3{x, y, z};
}

inline Vec3 operator+(Vec3 a, Vec3 b) {
  return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 operator-(Vec3 a, Vec3 b) {
  return Vec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 operator*(Vec3 a, float s) {
  return Vec3{a.x * s, a.y * s, a.z * s};
}

inline Vec3 operator*(float s, Vec3 a) {
  return Vec3{a.x * s, a.y * s, a.z * s};
}

inline Vec3 Mul(Vec3 a, Vec3 b) {
  return Vec3{a.x * b.x, a.y * b.y, a.z * b.z};
}

inline float Dot(Vec3 a, Vec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 Cross(Vec3 a, Vec3 b) {
  return Vec3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline float Length(Vec3 v) {
  return std::sqrt(Dot(v, v));
}

inline Vec3 Normalize(Vec3 v) {
  const float len = Length(v);
  if (len <= 1e-6f) {
    return Vec3{0.0f, 1.0f, 0.0f};
  }
  const float inv = 1.0f / len;
  return Vec3{v.x * inv, v.y * inv, v.z * inv};
}

inline float Clamp(float v, float lo, float hi) {
  if (v < lo) {
    return lo;
  }
  if (v > hi) {
    return hi;
  }
  return v;
}

inline Vec3 Mix(Vec3 a, Vec3 b, float t) {
  return a * (1.0f - t) + b * t;
}

inline Vec3 Reflect(Vec3 i, Vec3 n) {
  return i - n * (2.0f * Dot(i, n));
}

// Smooth polynomial union for organic SDF blending.
inline float SmoothMin(float a, float b, float k) {
  const float h = Clamp(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
  return b * (1.0f - h) + a * h - k * h * (1.0f - h);
}

struct Hit {
  float dist;
  int mat;
};

constexpr int kMatSky = 0;
constexpr int kMatGround = 1;
constexpr int kMatChromeSphere = 2;
constexpr int kMatTorus = 3;
constexpr int kMatEmerald = 4;

inline float SdSphere(Vec3 p, Vec3 c, float r) {
  return Length(p - c) - r;
}

inline float SdTorus(Vec3 p, Vec3 c, float major_r, float minor_r) {
  const Vec3 q = p - c;
  // Tilt torus around X and Z for a dynamic silhouette.
  constexpr float kCosT = 0.8660254f;  // cos(30 deg)
  constexpr float kSinT = 0.5000000f;  // sin(30 deg)
  const Vec3 r = MakeVec3(q.x, q.y * kCosT - q.z * kSinT, q.y * kSinT + q.z * kCosT);
  const float qx = std::sqrt(r.x * r.x + r.z * r.z) - major_r;
  return std::sqrt(qx * qx + r.y * r.y) - minor_r;
}

inline Hit MapScene(Vec3 p) {
  const float d_plane = p.y + 0.85f;
  Hit res{d_plane, kMatGround};

  const float d_main = SdSphere(p, MakeVec3(-0.35f, 0.10f, 0.0f), 0.78f);
  const float d_bud = SdSphere(p, MakeVec3(0.45f, -0.25f, 0.35f), 0.42f);
  const float d_chrome = SmoothMin(d_main, d_bud, 0.25f);
  if (d_chrome < res.dist) {
    res = Hit{d_chrome, kMatChromeSphere};
  }

  const float d_torus = SdTorus(p, MakeVec3(0.85f, 0.25f, -0.55f), 0.62f, 0.18f);
  if (d_torus < res.dist) {
    res = Hit{d_torus, kMatTorus};
  }

  const float d_emerald = SdSphere(p, MakeVec3(-1.35f, -0.35f, 0.65f), 0.48f);
  if (d_emerald < res.dist) {
    res = Hit{d_emerald, kMatEmerald};
  }

  return res;
}

inline Vec3 CalcNormal(Vec3 p) {
  constexpr float kEps = 0.0015f;
  const float dx = MapScene(p + MakeVec3(kEps, 0.0f, 0.0f)).dist -
                   MapScene(p - MakeVec3(kEps, 0.0f, 0.0f)).dist;
  const float dy = MapScene(p + MakeVec3(0.0f, kEps, 0.0f)).dist -
                   MapScene(p - MakeVec3(0.0f, kEps, 0.0f)).dist;
  const float dz = MapScene(p + MakeVec3(0.0f, 0.0f, kEps)).dist -
                   MapScene(p - MakeVec3(0.0f, 0.0f, kEps)).dist;
  return Normalize(MakeVec3(dx, dy, dz));
}

inline float CalcSoftShadow(Vec3 ro, Vec3 rd, float t_min, float t_max) {
  float shade = 1.0f;
  float t = t_min;
  for (int i = 0; i < 16; ++i) {
    const float h = MapScene(ro + rd * t).dist;
    if (h < 0.001f) {
      return 0.12f;
    }
    const float penumbra = 8.0f * h / t;
    if (penumbra < shade) {
      shade = penumbra;
    }
    t += Clamp(h, 0.04f, 0.35f);
    if (t > t_max) {
      break;
    }
  }
  return Clamp(shade, 0.12f, 1.0f);
}

inline float CalcAmbientOcclusion(Vec3 p, Vec3 n) {
  float occ = 0.0f;
  float weight = 0.5f;
  for (int i = 1; i <= 4; ++i) {
    const float h = 0.06f + 0.14f * static_cast<float>(i);
    const float d = MapScene(p + n * h).dist;
    occ += (h - d) * weight;
    weight *= 0.55f;
  }
  return Clamp(1.0f - 2.2f * occ, 0.15f, 1.0f);
}

inline Vec3 SkyColor(Vec3 rd) {
  const float t = Clamp(0.5f * (rd.y + 1.0f), 0.0f, 1.0f);
  const Vec3 horizon = MakeVec3(0.88f, 0.58f, 0.42f);
  const Vec3 zenith = MakeVec3(0.08f, 0.16f, 0.36f);
  Vec3 col = Mix(horizon, zenith, std::pow(t, 0.65f));
  const Vec3 sun_dir = Normalize(MakeVec3(0.65f, 0.55f, -0.52f));
  const float sun = Clamp(Dot(rd, sun_dir), 0.0f, 1.0f);
  col = col + MakeVec3(1.0f, 0.86f, 0.62f) * (0.45f * std::pow(sun, 16.0f));
  return col;
}

inline Vec3 MaterialAlbedo(int mat, Vec3 p) {
  switch (mat) {
    case kMatGround: {
      const int cx = static_cast<int>(std::floor(p.x * 1.4f));
      const int cz = static_cast<int>(std::floor(p.z * 1.4f));
      const bool light = ((cx + cz) & 1) == 0;
      return light ? MakeVec3(0.76f, 0.74f, 0.70f) : MakeVec3(0.16f, 0.18f, 0.22f);
    }
    case kMatChromeSphere:
      return MakeVec3(0.95f, 0.52f, 0.18f);
    case kMatTorus:
      return MakeVec3(0.14f, 0.78f, 0.90f);
    case kMatEmerald:
      return MakeVec3(0.18f, 0.82f, 0.44f);
    default:
      return MakeVec3(0.0f, 0.0f, 0.0f);
  }
}

inline float MaterialReflectivity(int mat) {
  switch (mat) {
    case kMatGround:
      return 0.20f;
    case kMatChromeSphere:
      return 0.48f;
    case kMatTorus:
      return 0.32f;
    case kMatEmerald:
      return 0.28f;
    default:
      return 0.0f;
  }
}

inline Hit Raymarch(Vec3 ro, Vec3 rd, int max_steps, float max_dist) {
  float t = 0.0f;
  for (int i = 0; i < max_steps; ++i) {
    const Hit h = MapScene(ro + rd * t);
    if (h.dist < 0.002f) {
      return Hit{t, h.mat};
    }
    t += h.dist;
    if (t > max_dist) {
      break;
    }
  }
  return Hit{max_dist, kMatSky};
}

inline Vec3 ShadeSurface(Vec3 p, Vec3 n, Vec3 rd, int mat, float dist) {
  const Vec3 light_dir = Normalize(MakeVec3(0.65f, 0.75f, 0.48f));
  const Vec3 albedo = MaterialAlbedo(mat, p);
  const float ao = CalcAmbientOcclusion(p, n);
  const float shadow = CalcSoftShadow(p + n * 0.015f, light_dir, 0.03f, 7.5f);

  const float diff = Clamp(Dot(n, light_dir), 0.0f, 1.0f);
  const Vec3 half_v = Normalize(light_dir - rd);
  const float spec = std::pow(Clamp(Dot(n, half_v), 0.0f, 1.0f), 32.0f);
  const float fresnel = std::pow(1.0f - Clamp(Dot(n, rd * -1.0f), 0.0f, 1.0f), 3.0f);

  const Vec3 ambient = Mul(albedo, MakeVec3(0.22f, 0.26f, 0.36f)) * ao;
  const Vec3 diffuse = Mul(albedo, MakeVec3(1.05f, 0.96f, 0.86f)) * (diff * shadow);
  const Vec3 specular = MakeVec3(1.0f, 0.95f, 0.88f) * (0.55f * spec * shadow);
  const Vec3 rim = MakeVec3(0.35f, 0.55f, 0.85f) * (0.25f * fresnel * ao);

  Vec3 col = ambient + diffuse + specular + rim;

  // Distance fog into horizon sky.
  const float fog = 1.0f - std::exp(-0.012f * dist * dist);
  return Mix(col, SkyColor(rd), Clamp(fog, 0.0f, 0.92f));
}

inline Vec3 TracePixel(Vec3 ro, Vec3 rd) {
  const Hit primary = Raymarch(ro, rd, 48, 22.0f);
  if (primary.mat == kMatSky) {
    return SkyColor(rd);
  }

  const Vec3 hit_p = ro + rd * primary.dist;
  const Vec3 n = CalcNormal(hit_p);
  Vec3 col = ShadeSurface(hit_p, n, rd, primary.mat, primary.dist);

  const float refl = MaterialReflectivity(primary.mat);
  if (refl > 0.01f) {
    const Vec3 r_dir = Normalize(Reflect(rd, n));
    const Vec3 r_orig = hit_p + n * 0.02f;
    const Hit bounce = Raymarch(r_orig, r_dir, 22, 14.0f);
    Vec3 bounce_col = SkyColor(r_dir);
    if (bounce.mat != kMatSky) {
      const Vec3 bp = r_orig + r_dir * bounce.dist;
      const Vec3 bn = CalcNormal(bp);
      bounce_col = ShadeSurface(bp, bn, r_dir, bounce.mat, bounce.dist);
    }
    col = Mix(col, bounce_col, refl);
  }

  return col;
}

inline uint8_t ToneMapChannel(float c) {
  // Reinhard tone map + approximate sRGB gamma (sqrt) for deterministic integer quantization.
  const float clamped = Clamp(c, 0.0f, 100.0f);
  const float mapped = clamped / (1.0f + clamped);
  const float gamma = std::sqrt(Clamp(mapped, 0.0f, 1.0f));
  const int scaled = static_cast<int>(gamma * 255.0f + 0.5f);
  if (scaled < 0) {
    return 0;
  }
  if (scaled > 255) {
    return 255;
  }
  return static_cast<uint8_t>(scaled);
}

inline uint64_t Fnv1a64(const uint8_t* data, size_t len) {
  uint64_t hash = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint64_t>(data[i]);
    hash *= 1099511628211ULL;
  }
  return hash;
}

}  // namespace

int main(int argc, char** argv) {
  bool checksum_only = false;
  int width = 80;
  int height = 48;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--checksum") == 0) {
      checksum_only = true;
    } else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
      width = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
      height = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
      std::printf("Usage: %s [--checksum] [--width W] [--height H]\n", argv[0]);
      return 0;
    }
  }

  if (width < 8) {
    width = 8;
  }
  if (width > 512) {
    width = 512;
  }
  if (height < 4) {
    height = 4;
  }
  if (height > 512) {
    height = 512;
  }
  if ((height & 1) != 0) {
    ++height;
  }

  std::vector<uint8_t> rgb(static_cast<size_t>(width) * static_cast<size_t>(height) * 3U, 0U);

  const Vec3 cam_pos = MakeVec3(0.0f, 0.55f, 3.25f);
  const Vec3 cam_target = MakeVec3(-0.05f, -0.05f, 0.0f);
  const Vec3 forward = Normalize(cam_target - cam_pos);
  const Vec3 right = Normalize(Cross(forward, MakeVec3(0.0f, 1.0f, 0.0f)));
  const Vec3 up = Cross(right, forward);
  const float aspect = static_cast<float>(width) / static_cast<float>(height);

  const auto start_time = std::chrono::steady_clock::now();

  for (int y = 0; y < height; ++y) {
    const float v = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
    for (int x = 0; x < width; ++x) {
      const float u =
          (2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(width) - 1.0f) * aspect;
      const Vec3 rd = Normalize(forward * 1.45f + right * u + up * v);
      const Vec3 col = TracePixel(cam_pos, rd);

      const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(width) +
                          static_cast<size_t>(x)) *
                         3U;
      rgb[idx + 0U] = ToneMapChannel(col.x);
      rgb[idx + 1U] = ToneMapChannel(col.y);
      rgb[idx + 2U] = ToneMapChannel(col.z);
    }
  }

  const auto end_time = std::chrono::steady_clock::now();
  const auto elapsed_us =
      std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
  const double elapsed_ms = static_cast<double>(elapsed_us) / 1000.0;
  const uint64_t digest = Fnv1a64(rgb.data(), rgb.size());

  if (checksum_only) {
    std::printf("SCENE=nandina_sdf_v1 %dx%d\n", width, height);
    std::printf("CHECKSUM=%016llx\n", static_cast<unsigned long long>(digest));
    std::printf("ELAPSED_MS=%.2f\n", elapsed_ms);
    return 0;
  }

  // Render 24-bit ANSI truecolor half-blocks: foreground = top pixel,
  // background = bottom pixel, glyph = U+2580 UPPER HALF BLOCK ('▀').
  for (int y = 0; y < height; y += 2) {
    for (int x = 0; x < width; ++x) {
      const size_t top = (static_cast<size_t>(y) * static_cast<size_t>(width) +
                          static_cast<size_t>(x)) *
                         3U;
      const size_t bot = (static_cast<size_t>(y + 1) * static_cast<size_t>(width) +
                          static_cast<size_t>(x)) *
                         3U;
      std::printf("\x1b[38;2;%u;%u;%um\x1b[48;2;%u;%u;%um\xe2\x96\x80",
                  static_cast<unsigned>(rgb[top + 0U]),
                  static_cast<unsigned>(rgb[top + 1U]),
                  static_cast<unsigned>(rgb[top + 2U]),
                  static_cast<unsigned>(rgb[bot + 0U]),
                  static_cast<unsigned>(rgb[bot + 1U]),
                  static_cast<unsigned>(rgb[bot + 2U]));
    }
    std::printf("\x1b[0m\n");
  }

  std::printf("Project Nandina Raymarcher | %dx%d | %.2f ms | FNV1a-64=%016llx\n",
              width,
              height,
              elapsed_ms,
              static_cast<unsigned long long>(digest));
  return 0;
}
