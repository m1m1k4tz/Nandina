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

#include "berberis/device_arch_info/riscv64/capabilities.h"

#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "berberis/base/config_globals.h"
#include "berberis/base/host_rva23_caps.h"

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
#include <sys/auxv.h>
#include <sys/prctl.h>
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

#ifndef RISCV_HWPROBE_EXT_ZBA
#define RISCV_HWPROBE_EXT_ZBA (1ULL << 3)
#endif

#ifndef RISCV_HWPROBE_EXT_ZBB
#define RISCV_HWPROBE_EXT_ZBB (1ULL << 4)
#endif

#ifndef RISCV_HWPROBE_EXT_ZBS
#define RISCV_HWPROBE_EXT_ZBS (1ULL << 5)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVBB
#define RISCV_HWPROBE_EXT_ZVBB (1ULL << 17)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVBC
#define RISCV_HWPROBE_EXT_ZVBC (1ULL << 18)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVKB
#define RISCV_HWPROBE_EXT_ZVKB (1ULL << 19)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVKNED
#define RISCV_HWPROBE_EXT_ZVKNED (1ULL << 21)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVKNHB
#define RISCV_HWPROBE_EXT_ZVKNHB (1ULL << 23)
#endif

#ifndef RISCV_HWPROBE_EXT_ZVKT
#define RISCV_HWPROBE_EXT_ZVKT (1ULL << 26)
#endif

#ifndef RISCV_HWPROBE_EXT_ZFA
#define RISCV_HWPROBE_EXT_ZFA (1ULL << 32)
#endif

#ifndef RISCV_HWPROBE_EXT_ZTSO
#define RISCV_HWPROBE_EXT_ZTSO (1ULL << 33)
#endif

#ifndef RISCV_HWPROBE_EXT_ZACAS
#define RISCV_HWPROBE_EXT_ZACAS (1ULL << 34)
#endif

#ifndef RISCV_HWPROBE_EXT_ZICOND
#define RISCV_HWPROBE_EXT_ZICOND (1ULL << 35)
#endif

#ifndef RISCV_HWPROBE_EXT_SUPM
#define RISCV_HWPROBE_EXT_SUPM (1ULL << 49)
#endif

#ifndef RISCV_HWPROBE_EXT_ZICBOM
#define RISCV_HWPROBE_EXT_ZICBOM (1ULL << 55)
#endif

#ifndef RISCV_HWPROBE_EXT_ZABHA
#define RISCV_HWPROBE_EXT_ZABHA (1ULL << 58)
#endif

#ifndef RISCV_HWPROBE_EXT_ZALASR
#define RISCV_HWPROBE_EXT_ZALASR (1ULL << 59)
#endif

#ifndef RISCV_HWPROBE_EXT_ZICBOP
#define RISCV_HWPROBE_EXT_ZICBOP (1ULL << 60)
#endif

#ifndef RISCV_HWPROBE_EXT_ZICFILP
#define RISCV_HWPROBE_EXT_ZICFILP (1ULL << 63)
#endif

#ifndef RISCV_HWPROBE_KEY_CPUPERF_0
#define RISCV_HWPROBE_KEY_CPUPERF_0 5
#endif

#ifndef RISCV_HWPROBE_MISALIGNED_SLOW
#define RISCV_HWPROBE_MISALIGNED_SLOW (2ULL << 0)
#endif

#ifndef RISCV_HWPROBE_MISALIGNED_FAST
#define RISCV_HWPROBE_MISALIGNED_FAST (3ULL << 0)
#endif

#ifndef RISCV_HWPROBE_MISALIGNED_MASK
#define RISCV_HWPROBE_MISALIGNED_MASK (7ULL << 0)
#endif

#ifndef RISCV_HWPROBE_KEY_MISALIGNED_SCALAR_PERF
#define RISCV_HWPROBE_KEY_MISALIGNED_SCALAR_PERF 9
#endif

#ifndef RISCV_HWPROBE_MISALIGNED_SCALAR_SLOW
#define RISCV_HWPROBE_MISALIGNED_SCALAR_SLOW 2ULL
#endif

#ifndef RISCV_HWPROBE_MISALIGNED_SCALAR_FAST
#define RISCV_HWPROBE_MISALIGNED_SCALAR_FAST 3ULL
#endif

#ifndef RISCV_HWPROBE_KEY_ZICBOM_BLOCK_SIZE
#define RISCV_HWPROBE_KEY_ZICBOM_BLOCK_SIZE 12
#endif

#ifndef RISCV_HWPROBE_KEY_ZICBOP_BLOCK_SIZE
#define RISCV_HWPROBE_KEY_ZICBOP_BLOCK_SIZE 15
#endif

#ifndef RISCV_HWPROBE_KEY_IMA_EXT_1
#define RISCV_HWPROBE_KEY_IMA_EXT_1 16
#endif

#ifndef RISCV_HWPROBE_EXT_ZICFISS
#define RISCV_HWPROBE_EXT_ZICFISS (1ULL << 0)
#endif

#ifndef RISCV_HWPROBE_EXT_ZICCLSM
#define RISCV_HWPROBE_EXT_ZICCLSM (1ULL << 1)
#endif

#ifndef PR_SET_MEMORY_CONSISTENCY_MODEL
#define PR_SET_MEMORY_CONSISTENCY_MODEL 71
#endif

#ifndef PR_GET_MEMORY_CONSISTENCY_MODEL
#define PR_GET_MEMORY_CONSISTENCY_MODEL 72
#endif

#ifndef PR_MEMORY_CONSISTENCY_MODEL_RISCV_WMO
#define PR_MEMORY_CONSISTENCY_MODEL_RISCV_WMO 1
#endif

#ifndef PR_MEMORY_CONSISTENCY_MODEL_RISCV_TSO
#define PR_MEMORY_CONSISTENCY_MODEL_RISCV_TSO 2
#endif

struct HwprobePair {
  int64_t key;
  uint64_t value;
};

bool QueryHwprobeKey(int64_t key, uint64_t* value) {
  const int saved_errno = errno;
  HwprobePair pair{key, 0};
  long rc = syscall(__NR_riscv_hwprobe, &pair, 1, 0, nullptr, 0);
  errno = saved_errno;
  if (rc == 0 && pair.key == key) {
    *value = pair.value;
    return true;
  }
  return false;
}

uint32_t ProbeVlenBits(bool hwprobe_has_v) {
  unsigned long hwcap = getauxval(AT_HWCAP);
  const bool auxv_has_v = (hwcap & (1UL << ('V' - 'A'))) != 0;
  if (!hwprobe_has_v && !auxv_has_v) {
    return 0;
  }
  uint64_t vlenb = 0;
  // CSR 0xc22 is vlenb (vector register length in bytes). Use numeric CSR so
  // this file compiles cleanly with baseline -march=rv64gc.
  asm volatile("csrr %0, 0xc22" : "=r"(vlenb));
  if (vlenb < 16 || vlenb > 8192 || !std::has_single_bit(vlenb)) {
    return 0;
  }
  return static_cast<uint32_t>(vlenb * 8u);
}

bool ProbeDynamicTsoSupport() {
  const int saved_errno = errno;
  long model = prctl(PR_GET_MEMORY_CONSISTENCY_MODEL, 0, 0, 0, 0);
  errno = saved_errno;
  return model == PR_MEMORY_CONSISTENCY_MODEL_RISCV_WMO ||
         model == PR_MEMORY_CONSISTENCY_MODEL_RISCV_TSO;
}

#endif  // defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)

enum class TriState : uint8_t {
  kUnset,
  kFalse,
  kTrue,
};

TriState ReadTriStateOverride(const char* env_name, const char* prop_name) {
  ConfigStr val(env_name, prop_name);
  if (!val.get()) {
    return TriState::kUnset;
  }
  if (std::strcmp(val.get(), "0") == 0) {
    return TriState::kFalse;
  }
  if (std::strcmp(val.get(), "1") == 0) {
    return TriState::kTrue;
  }
  return TriState::kUnset;
}

void ApplyBoolOverride(const char* env_name, const char* prop_name, bool* flag) {
  switch (ReadTriStateOverride(env_name, prop_name)) {
    case TriState::kFalse:
      *flag = false;
      break;
    case TriState::kTrue:
      *flag = true;
      break;
    case TriState::kUnset:
      break;
  }
}

bool ParseVlenBitsOverride(const char* str, uint32_t* out_vlen_bits) {
  if (!str || str[0] == '\0') {
    return false;
  }
  char* end = nullptr;
  const int saved_errno = errno;
  errno = 0;
  unsigned long long parsed = std::strtoull(str, &end, 10);
  const int parse_errno = errno;
  errno = saved_errno;
  if (parse_errno != 0 || end == str || *end != '\0') {
    return false;
  }
  if (parsed == 0) {
    *out_vlen_bits = 0;
    return true;
  }
  if (parsed >= 128ULL && parsed <= 65536ULL && std::has_single_bit(parsed)) {
    *out_vlen_bits = static_cast<uint32_t>(parsed);
    return true;
  }
  return false;
}

Rva23Caps ToLegacyRva23Caps(const device_arch_info::Riscv64Capabilities& caps) {
  Rva23Caps legacy;
  legacy.zicond = caps.has_zicond;
  legacy.zfa = caps.has_zfa;
  legacy.zvbb = caps.has_zvbb;
  legacy.zalasr = caps.has_zalasr;
  legacy.zvkned = caps.has_zvkned;
  legacy.zvknhb = caps.has_zvknhb;
  legacy.zvbc = caps.has_zvbc;
  return legacy;
}

struct CachedCapsState {
  device_arch_info::Riscv64Capabilities caps;
  Rva23Caps legacy_rva23;

  CachedCapsState() : caps(device_arch_info::ProbeRiscv64Capabilities()),
                      legacy_rva23(ToLegacyRva23Caps(caps)) {}
};

CachedCapsState& MutableCachedCapsState() {
  static CachedCapsState state;
  return state;
}

}  // namespace

namespace device_arch_info {

Riscv64Capabilities ProbeRiscv64HardwareCapabilities() {
  Riscv64Capabilities caps;

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
  uint64_t ext0 = 0;
  const bool has_ext0 = QueryHwprobeKey(RISCV_HWPROBE_KEY_IMA_EXT_0, &ext0);

  const bool hwprobe_has_v = has_ext0 && ((ext0 & RISCV_HWPROBE_IMA_V) != 0);
  caps.vlen_bits = ProbeVlenBits(hwprobe_has_v);
  caps.has_v = caps.vlen_bits >= 128u;

  if (has_ext0) {
    caps.has_zba = (ext0 & RISCV_HWPROBE_EXT_ZBA) != 0;
    caps.has_zbb = (ext0 & RISCV_HWPROBE_EXT_ZBB) != 0;
    caps.has_zbs = (ext0 & RISCV_HWPROBE_EXT_ZBS) != 0;
    caps.has_zicond = (ext0 & RISCV_HWPROBE_EXT_ZICOND) != 0;
    caps.has_zicbom = (ext0 & RISCV_HWPROBE_EXT_ZICBOM) != 0;
    caps.has_zicbop = (ext0 & RISCV_HWPROBE_EXT_ZICBOP) != 0;
    caps.has_zfa = (ext0 & RISCV_HWPROBE_EXT_ZFA) != 0;
    caps.has_zalasr = (ext0 & RISCV_HWPROBE_EXT_ZALASR) != 0;
    caps.has_zacas = (ext0 & RISCV_HWPROBE_EXT_ZACAS) != 0;
    caps.has_zabha = (ext0 & RISCV_HWPROBE_EXT_ZABHA) != 0;
    caps.has_ztso = (ext0 & RISCV_HWPROBE_EXT_ZTSO) != 0;
    caps.has_zicfilp = (ext0 & RISCV_HWPROBE_EXT_ZICFILP) != 0;
    caps.has_supm = (ext0 & RISCV_HWPROBE_EXT_SUPM) != 0;

    if (caps.SupportsRvv128()) {
      caps.has_zvbb = (ext0 & RISCV_HWPROBE_EXT_ZVBB) != 0;
      caps.has_zvkb = ((ext0 & RISCV_HWPROBE_EXT_ZVKB) != 0) || caps.has_zvbb;
      caps.has_zvkt = (ext0 & RISCV_HWPROBE_EXT_ZVKT) != 0;
      caps.has_zvkned = (ext0 & RISCV_HWPROBE_EXT_ZVKNED) != 0;
      caps.has_zvknhb = (ext0 & RISCV_HWPROBE_EXT_ZVKNHB) != 0;
      caps.has_zvbc = (ext0 & RISCV_HWPROBE_EXT_ZVBC) != 0;
      caps.has_zvkn = caps.has_zvkned && caps.has_zvknhb && caps.has_zvkb && caps.has_zvkt;
    }
  }

  uint64_t ext1 = 0;
  if (QueryHwprobeKey(RISCV_HWPROBE_KEY_IMA_EXT_1, &ext1)) {
    caps.has_zicfiss = (ext1 & RISCV_HWPROBE_EXT_ZICFISS) != 0;
    caps.has_zicclsm = (ext1 & RISCV_HWPROBE_EXT_ZICCLSM) != 0;
  }

  if (!caps.has_zicclsm) {
    uint64_t misaligned_perf = 0;
    if (QueryHwprobeKey(RISCV_HWPROBE_KEY_MISALIGNED_SCALAR_PERF, &misaligned_perf)) {
      caps.has_zicclsm = (misaligned_perf == RISCV_HWPROBE_MISALIGNED_SCALAR_FAST ||
                          misaligned_perf == RISCV_HWPROBE_MISALIGNED_SCALAR_SLOW);
    } else if (QueryHwprobeKey(RISCV_HWPROBE_KEY_CPUPERF_0, &misaligned_perf)) {
      uint64_t perf = misaligned_perf & RISCV_HWPROBE_MISALIGNED_MASK;
      caps.has_zicclsm =
          (perf == RISCV_HWPROBE_MISALIGNED_FAST || perf == RISCV_HWPROBE_MISALIGNED_SLOW);
    }
  }

  uint64_t block_size = 0;
  if (QueryHwprobeKey(RISCV_HWPROBE_KEY_ZICBOM_BLOCK_SIZE, &block_size) && block_size > 0 &&
      block_size <= 4096) {
    caps.zicbom_block_size = static_cast<uint32_t>(block_size);
    caps.has_zicbom = true;
  }
  if (QueryHwprobeKey(RISCV_HWPROBE_KEY_ZICBOP_BLOCK_SIZE, &block_size) && block_size > 0 &&
      block_size <= 4096) {
    caps.zicbop_block_size = static_cast<uint32_t>(block_size);
    caps.has_zicbop = true;
  }

  caps.has_ssdtso = ProbeDynamicTsoSupport();
#endif  // defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)

  return caps;
}

Riscv64Capabilities ApplyRiscv64CapabilityOverrides(Riscv64Capabilities caps) {
  // 1. Vector extension (RVV 1.0) and VLEN overrides.
  const TriState disable_rvv = ReadTriStateOverride("NANDINA_DISABLE_RVV", "ro.nandina.disable_rvv");
  TriState rvv_override = ReadTriStateOverride("NANDINA_RVV", "ro.nandina.rvv");
  if (rvv_override == TriState::kUnset) {
    rvv_override = ReadTriStateOverride("NANDINA_V", "ro.nandina.v");
  }

  if (disable_rvv == TriState::kTrue || rvv_override == TriState::kFalse) {
    caps.has_v = false;
    caps.vlen_bits = 0;
  } else if (rvv_override == TriState::kTrue) {
    caps.has_v = true;
    if (caps.vlen_bits < 128u) {
      caps.vlen_bits = 128u;
    }
  }

  ConfigStr vlen_str("NANDINA_VLEN", "ro.nandina.vlen");
  if (vlen_str.get()) {
    uint32_t parsed_vlen = 0;
    if (ParseVlenBitsOverride(vlen_str.get(), &parsed_vlen)) {
      if (parsed_vlen == 0) {
        caps.has_v = false;
        caps.vlen_bits = 0;
      } else if (caps.has_v) {
        caps.vlen_bits = parsed_vlen;
      }
    }
  }

  // 2. Baseline scalar / memory / cache / TSO extension overrides.
  ApplyBoolOverride("NANDINA_ZBA", "ro.nandina.zba", &caps.has_zba);
  ApplyBoolOverride("NANDINA_ZBB", "ro.nandina.zbb", &caps.has_zbb);
  ApplyBoolOverride("NANDINA_ZBS", "ro.nandina.zbs", &caps.has_zbs);
  ApplyBoolOverride("NANDINA_ZICCLSM", "ro.nandina.zicclsm", &caps.has_zicclsm);
  ApplyBoolOverride("NANDINA_ZICBOM", "ro.nandina.zicbom", &caps.has_zicbom);
  ApplyBoolOverride("NANDINA_ZICBOP", "ro.nandina.zicbop", &caps.has_zicbop);
  ApplyBoolOverride("NANDINA_ZTSO", "ro.nandina.ztso", &caps.has_ztso);
  ApplyBoolOverride("NANDINA_SSDTSO", "ro.nandina.ssdtso", &caps.has_ssdtso);

  // 3. RVA23 master profile toggle & per-extension overrides.
  const TriState rva23_override = ReadTriStateOverride("NANDINA_RVA23", "ro.nandina.rva23");
  if (rva23_override == TriState::kFalse) {
    // Master kill-switch forces baseline RVA22/RV64GC+V codegen even if
    // per-extension RVA23 env vars were exported by an outer CI harness.
    caps.has_zicond = false;
    caps.has_zfa = false;
    caps.has_zvbb = false;
    caps.has_zalasr = false;
    caps.has_zacas = false;
    caps.has_zabha = false;
    caps.has_zvkb = false;
    caps.has_zvkt = false;
    caps.has_zvkned = false;
    caps.has_zvknhb = false;
    caps.has_zvbc = false;
    caps.has_zvkn = false;
    caps.has_zicfilp = false;
    caps.has_zicfiss = false;
    caps.has_supm = false;
  } else {
    if (rva23_override == TriState::kTrue) {
      caps.has_zicond = true;
      caps.has_zfa = true;
      caps.has_zvbb = caps.SupportsRvv128();
      // Keep probed caps.has_zalasr unless explicitly overridden via NANDINA_ZALASR=1,
      // because QEMU/hosts without Zalasr trap with SIGILL on acquire/release loads/stores.
    }

    ApplyBoolOverride("NANDINA_ZICOND", "ro.nandina.zicond", &caps.has_zicond);
    ApplyBoolOverride("NANDINA_ZFA", "ro.nandina.zfa", &caps.has_zfa);
    ApplyBoolOverride("NANDINA_ZVBB", "ro.nandina.zvbb", &caps.has_zvbb);
    ApplyBoolOverride("NANDINA_ZALASR", "ro.nandina.zalasr", &caps.has_zalasr);
    ApplyBoolOverride("NANDINA_ZACAS", "ro.nandina.zacas", &caps.has_zacas);
    ApplyBoolOverride("NANDINA_ZABHA", "ro.nandina.zabha", &caps.has_zabha);
    ApplyBoolOverride("NANDINA_ZICFILP", "ro.nandina.zicfilp", &caps.has_zicfilp);
    ApplyBoolOverride("NANDINA_ZICFISS", "ro.nandina.zicfiss", &caps.has_zicfiss);
    ApplyBoolOverride("NANDINA_SUPM", "ro.nandina.supm", &caps.has_supm);

    // Zvkn suite shorthand override (applied before individual sub-extension overrides).
    switch (ReadTriStateOverride("NANDINA_ZVKN", "ro.nandina.zvkn")) {
      case TriState::kFalse:
        caps.has_zvkned = false;
        caps.has_zvknhb = false;
        caps.has_zvkb = false;
        caps.has_zvkt = false;
        caps.has_zvkn = false;
        break;
      case TriState::kTrue:
        caps.has_zvkned = true;
        caps.has_zvknhb = true;
        caps.has_zvkb = true;
        caps.has_zvkt = true;
        caps.has_zvkn = true;
        break;
      case TriState::kUnset:
        break;
    }

    ApplyBoolOverride("NANDINA_ZVKB", "ro.nandina.zvkb", &caps.has_zvkb);
    ApplyBoolOverride("NANDINA_ZVKT", "ro.nandina.zvkt", &caps.has_zvkt);
    ApplyBoolOverride("NANDINA_ZVKNED", "ro.nandina.zvkned", &caps.has_zvkned);
    ApplyBoolOverride("NANDINA_ZVKNHB", "ro.nandina.zvknhb", &caps.has_zvknhb);
    ApplyBoolOverride("NANDINA_ZVBC", "ro.nandina.zvbc", &caps.has_zvbc);
  }

  // 4. Enforce architectural dependencies & invariants.
  if (!caps.SupportsRvv128()) {
    caps.has_v = false;
    caps.vlen_bits = 0;
    caps.has_zvbb = false;
    caps.has_zvkb = false;
    caps.has_zvkt = false;
    caps.has_zvkned = false;
    caps.has_zvknhb = false;
    caps.has_zvbc = false;
    caps.has_zvkn = false;
  } else {
    // Zvbb is a strict superset of Zvkb.
    if (caps.has_zvbb && ReadTriStateOverride("NANDINA_ZVKB", "ro.nandina.zvkb") != TriState::kFalse) {
      caps.has_zvkb = true;
    }
    caps.has_zvkn = caps.has_zvkned && caps.has_zvknhb && caps.has_zvkb && caps.has_zvkt;
  }

  if (!caps.has_zicbom) {
    caps.zicbom_block_size = 0;
  }
  if (!caps.has_zicbop) {
    caps.zicbop_block_size = 0;
  }

  return caps;
}

Riscv64Capabilities ProbeRiscv64Capabilities() {
  return ApplyRiscv64CapabilityOverrides(ProbeRiscv64HardwareCapabilities());
}

const Riscv64Capabilities& GetRiscv64Capabilities() {
  return MutableCachedCapsState().caps;
}

void RefreshRiscv64CapabilitiesForTesting() {
  auto& state = MutableCachedCapsState();
  state.caps = ProbeRiscv64Capabilities();
  state.legacy_rva23 = ToLegacyRva23Caps(state.caps);
}

void SetRiscv64CapabilitiesForTesting(const Riscv64Capabilities& caps) {
  auto& state = MutableCachedCapsState();
  state.caps = caps;
  state.legacy_rva23 = ToLegacyRva23Caps(state.caps);
}

}  // namespace device_arch_info

// Backwards-compatible HostRva23Caps facade backed by device_arch_info.
Rva23Caps ProbeHostRva23Caps() {
  return ToLegacyRva23Caps(device_arch_info::ProbeRiscv64Capabilities());
}

const Rva23Caps& HostRva23Caps() {
  return MutableCachedCapsState().legacy_rva23;
}

void RefreshHostRva23CapsForTesting() {
  device_arch_info::RefreshRiscv64CapabilitiesForTesting();
}

}  // namespace berberis
