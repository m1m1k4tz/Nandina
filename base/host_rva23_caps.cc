/*
 * Copyright (C) 2026 The Android Open Source Project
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

#include "berberis/base/host_rva23_caps.h"

#include <cstdint>
#include <cstring>

#include "berberis/base/config_globals.h"

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
#include <sys/auxv.h>
#include <sys/syscall.h>
#include <unistd.h>
#if __has_include(<asm/hwprobe.h>)
#include <asm/hwprobe.h>
#endif
#endif

namespace berberis {

namespace {

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)

#ifndef __NR_riscv_hwprobe
#define __NR_riscv_hwprobe 258
#endif

#ifndef RISCV_HWPROBE_KEY_IMA_EXT_0
#define RISCV_HWPROBE_KEY_IMA_EXT_0 4
#endif

#ifndef RISCV_HWPROBE_IMA_V
#define RISCV_HWPROBE_IMA_V (1ULL << 2)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVBB
#define RISCV_HWPROBE_EXT_ZVBB (1ULL << 17)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVBC
#define RISCV_HWPROBE_EXT_ZVBC (1ULL << 18)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVKNED
#define RISCV_HWPROBE_EXT_ZVKNED (1ULL << 21)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVKNHB
#define RISCV_HWPROBE_EXT_ZVKNHB (1ULL << 23)
#endif

#ifndef RISCV_HWPROBE_EXT_ZFA
#define RISCV_HWPROBE_EXT_ZFA (1ULL << 32)
#endif

#ifndef RISCV_HWPROBE_EXT_ZICOND
#define RISCV_HWPROBE_EXT_ZICOND (1ULL << 35)
#endif

#ifndef RISCV_HWPROBE_EXT_ZALASR
#define RISCV_HWPROBE_EXT_ZALASR (1ULL << 59)
#endif

struct HwprobePair {
  int64_t key;
  uint64_t value;
};

bool HasHostRvv128() {
  unsigned long hwcap = getauxval(AT_HWCAP);
  if ((hwcap & (1UL << ('V' - 'A'))) == 0) {
    return false;
  }
  uint64_t vlenb = 0;
  // CSR 0xc22 is vlenb (vector register length in bytes). Use numeric CSR so
  // this file compiles cleanly with baseline -march=rv64gc.
  asm volatile("csrr %0, 0xc22" : "=r"(vlenb));
  return vlenb >= 16;
}

void ApplyEnvOverride(const char* env_name, const char* prop_name, bool* flag) {
  ConfigStr val(env_name, prop_name);
  if (!val.get()) {
    return;
  }
  if (std::strcmp(val.get(), "0") == 0) {
    *flag = false;
  } else if (std::strcmp(val.get(), "1") == 0) {
    *flag = true;
  }
}

#endif  // defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)

Rva23Caps& MutableHostRva23Caps() {
  static Rva23Caps caps = ProbeHostRva23Caps();
  return caps;
}

}  // namespace

Rva23Caps ProbeHostRva23Caps() {
  Rva23Caps caps;

  ConfigStr rva23_override("NANDINA_RVA23", "ro.nandina.rva23");
  if (rva23_override.get() && std::strcmp(rva23_override.get(), "0") == 0) {
    return caps;
  }

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
  const bool has_rvv128 = HasHostRvv128();

  HwprobePair pair{RISCV_HWPROBE_KEY_IMA_EXT_0, 0};
  long rc = syscall(__NR_riscv_hwprobe, &pair, 1, 0, nullptr, 0);
  if (rc == 0 && pair.key == RISCV_HWPROBE_KEY_IMA_EXT_0) {
    caps.zicond = (pair.value & RISCV_HWPROBE_EXT_ZICOND) != 0;
    caps.zfa = (pair.value & RISCV_HWPROBE_EXT_ZFA) != 0;
    caps.zvbb = ((pair.value & RISCV_HWPROBE_EXT_ZVBB) != 0) && has_rvv128;
    caps.zalasr = (pair.value & RISCV_HWPROBE_EXT_ZALASR) != 0;
    caps.zvkned = ((pair.value & RISCV_HWPROBE_EXT_ZVKNED) != 0) && has_rvv128;
    caps.zvknhb = ((pair.value & RISCV_HWPROBE_EXT_ZVKNHB) != 0) && has_rvv128;
    caps.zvbc = ((pair.value & RISCV_HWPROBE_EXT_ZVBC) != 0) && has_rvv128;
  }

  if (rva23_override.get() && std::strcmp(rva23_override.get(), "1") == 0) {
    caps.zicond = true;
    caps.zfa = true;
    caps.zvbb = has_rvv128;
    caps.zalasr = true;
  }

  ApplyEnvOverride("NANDINA_ZICOND", "ro.nandina.zicond", &caps.zicond);
  ApplyEnvOverride("NANDINA_ZFA", "ro.nandina.zfa", &caps.zfa);
  ApplyEnvOverride("NANDINA_ZVBB", "ro.nandina.zvbb", &caps.zvbb);
  ApplyEnvOverride("NANDINA_ZALASR", "ro.nandina.zalasr", &caps.zalasr);
  ApplyEnvOverride("NANDINA_ZVKNED", "ro.nandina.zvkned", &caps.zvkned);
  ApplyEnvOverride("NANDINA_ZVKNHB", "ro.nandina.zvknhb", &caps.zvknhb);
  ApplyEnvOverride("NANDINA_ZVBC", "ro.nandina.zvbc", &caps.zvbc);
  if (!has_rvv128) {
    caps.zvbb = false;
    caps.zvkned = false;
    caps.zvknhb = false;
    caps.zvbc = false;
  }
#endif  // defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)

  return caps;
}

const Rva23Caps& HostRva23Caps() {
  return MutableHostRva23Caps();
}

void RefreshHostRva23CapsForTesting() {
  MutableHostRva23Caps() = ProbeHostRva23Caps();
}

}  // namespace berberis
