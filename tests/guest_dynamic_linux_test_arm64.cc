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

// Dynamically linked (non-static, ET_DYN PIE with PT_INTERP=/lib/ld-linux-aarch64.so.1)
// AArch64 C++17 guest test binary executed via nandina_program_runner_arm64
// under NANDINA_SYSROOT=/usr/aarch64-linux-gnu.
//
// Exercises glibc ld-linux-aarch64.so.1 startup, auxv propagation, dynamic
// libc.so.6 + libm.so.6 + libstdc++.so.6 symbol resolution, TLS, and floating-
// point/container execution.

#include <sys/auxv.h>
#include <sys/utsname.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

thread_local uint64_t g_tls_accumulator = 0x13579bdf2468ace0ULL;

uint64_t MixTls(uint64_t v) {
  g_tls_accumulator ^= v + 0x9e3779b97f4a7c15ULL + (g_tls_accumulator << 6) +
                       (g_tls_accumulator >> 2);
  return g_tls_accumulator;
}

}  // namespace

int main(int argc, char** argv) {
  // 1. Validate auxiliary vector populated by GuestLoader::InitKernelArgs.
  const unsigned long phdr = getauxval(AT_PHDR);
  const unsigned long phent = getauxval(AT_PHENT);
  const unsigned long phnum = getauxval(AT_PHNUM);
  const unsigned long pagesz = getauxval(AT_PAGESZ);
  const unsigned long base = getauxval(AT_BASE);
  const unsigned long entry = getauxval(AT_ENTRY);
  const unsigned long rnd = getauxval(AT_RANDOM);
  const unsigned long hwcap = getauxval(AT_HWCAP);

  if (phdr == 0 || phent == 0 || phnum == 0 || pagesz == 0 ||
      base == 0 || entry == 0 || rnd == 0 || hwcap == 0) {
    std::fprintf(stderr,
                 "FAIL: invalid auxv phdr=0x%lx phent=%lu phnum=%lu pagesz=%lu "
                 "base=0x%lx entry=0x%lx rnd=0x%lx hwcap=0x%lx\n",
                 phdr, phent, phnum, pagesz, base, entry, rnd, hwcap);
    return 1;
  }

  // 2. Validate emulated uname reports aarch64.
  struct utsname uts {};
  if (uname(&uts) != 0 || std::strcmp(uts.machine, "aarch64") != 0) {
    std::fprintf(stderr, "FAIL: unexpected uname.machine='%s'\n", uts.machine);
    return 2;
  }

  // 3. Exercise dynamic libstdc++.so.6 containers + sorting + strings.
  std::vector<int> values = {42, 7, 19, 3, 99, 12, 5, 81};
  std::sort(values.begin(), values.end());
  const int sum = std::accumulate(values.begin(), values.end(), 0);
  if (sum != 268 || values.front() != 3 || values.back() != 99) {
    std::fprintf(stderr, "FAIL: std::vector/sort mismatch sum=%d\n", sum);
    return 3;
  }

  std::string banner = "nandina-dyn-aarch64";
  if (argc > 1 && argv[1] != nullptr) {
    banner += ":";
    banner += argv[1];
  }

  // 4. Exercise dynamic libm.so.6 math calls.
  double trig_acc = 0.0;
  for (int i = 1; i <= 16; ++i) {
    const double x = static_cast<double>(i) * 0.25;
    trig_acc += std::sin(x) * std::sin(x) + std::cos(x) * std::cos(x);
  }
  if (std::fabs(trig_acc - 16.0) > 1e-9) {
    std::fprintf(stderr, "FAIL: libm sin^2+cos^2 drift: %.12f\n", trig_acc);
    return 4;
  }

  // 5. Exercise dynamic TLS (TPIDR_EL0).
  uint64_t digest = MixTls(static_cast<uint64_t>(sum));
  digest = MixTls(static_cast<uint64_t>(banner.size()));
  if (digest == 0) {
    std::fprintf(stderr, "FAIL: unexpected zero TLS digest\n");
    return 5;
  }

  std::printf("PASS %s sum=%d trig=%.6f hwcap=0x%lx tls=0x%016llx\n",
              banner.c_str(),
              sum,
              trig_acc,
              hwcap,
              static_cast<unsigned long long>(digest));
  return 0;
}
