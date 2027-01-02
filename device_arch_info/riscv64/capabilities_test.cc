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

#include "gtest/gtest.h"

#include <bit>
#include <cstdlib>
#include <string>
#include <vector>

#include "berberis/base/host_rva23_caps.h"
#include "berberis/device_arch_info/riscv64/capabilities.h"

namespace berberis::device_arch_info {

namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char* name, const char* value) : name_(name) {
    if (const char* old = std::getenv(name)) {
      had_old_ = true;
      old_value_ = old;
    }
    if (value != nullptr) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
  }

  ~ScopedEnvVar() {
    if (had_old_) {
      setenv(name_.c_str(), old_value_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
  }

  ScopedEnvVar(const ScopedEnvVar&) = delete;
  ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;

 private:
  std::string name_;
  bool had_old_ = false;
  std::string old_value_;
};

// Clears all capability override environment variables for deterministic tests
// even when the outer CI runner exports RVA23 / RVV env overrides.
class ScopedCleanCapabilityEnv {
 public:
  ScopedCleanCapabilityEnv() {
    static constexpr const char* kVars[] = {
        "NANDINA_DISABLE_RVV", "NANDINA_RVV",    "NANDINA_V",      "NANDINA_VLEN",
        "NANDINA_RVA23",       "NANDINA_ZBA",    "NANDINA_ZBB",    "NANDINA_ZBS",
        "NANDINA_ZICOND",      "NANDINA_ZICCLSM","NANDINA_ZICBOM", "NANDINA_ZICBOP",
        "NANDINA_ZFA",         "NANDINA_ZALASR", "NANDINA_ZACAS",  "NANDINA_ZABHA",
        "NANDINA_ZVBB",        "NANDINA_ZVKB",   "NANDINA_ZVKT",   "NANDINA_ZVKNED",
        "NANDINA_ZVKNHB",      "NANDINA_ZVBC",   "NANDINA_ZVKN",   "NANDINA_ZTSO",
        "NANDINA_SSDTSO",      "NANDINA_ZICFILP","NANDINA_ZICFISS","NANDINA_SUPM",
    };
    guards_.reserve(sizeof(kVars) / sizeof(kVars[0]));
    for (const char* name : kVars) {
      guards_.emplace_back(new ScopedEnvVar(name, nullptr));
    }
  }

  ~ScopedCleanCapabilityEnv() {
    for (auto it = guards_.rbegin(); it != guards_.rend(); ++it) {
      delete *it;
    }
  }

 private:
  std::vector<ScopedEnvVar*> guards_;
};

Riscv64Capabilities MakeAllEnabledCaps(uint32_t vlen_bits = 256) {
  Riscv64Capabilities caps;
  caps.has_v = true;
  caps.vlen_bits = vlen_bits;
  caps.has_zba = true;
  caps.has_zbb = true;
  caps.has_zbs = true;
  caps.has_zicond = true;
  caps.has_zicclsm = true;
  caps.has_zicbom = true;
  caps.has_zicbop = true;
  caps.has_zfa = true;
  caps.has_zalasr = true;
  caps.has_zacas = true;
  caps.has_zabha = true;
  caps.has_zvbb = true;
  caps.has_zvkb = true;
  caps.has_zvkt = true;
  caps.has_zvkned = true;
  caps.has_zvknhb = true;
  caps.has_zvbc = true;
  caps.has_zvkn = true;
  caps.has_ztso = true;
  caps.has_ssdtso = true;
  caps.has_zicfilp = true;
  caps.has_zicfiss = true;
  caps.has_supm = true;
  caps.zicbom_block_size = 64;
  caps.zicbop_block_size = 64;
  return caps;
}

TEST(Riscv64CapabilitiesTest, HardwareProbeInvariantsAndSingletonStability) {
  const Riscv64Capabilities& caps1 = GetRiscv64Capabilities();
  const Riscv64Capabilities& caps2 = riscv64::device_arch_info::GetHostCapabilities();
  EXPECT_EQ(&caps1, &caps2);

  if (caps1.has_v) {
    EXPECT_GE(caps1.vlen_bits, 128u);
    EXPECT_TRUE(std::has_single_bit(caps1.vlen_bits));
    EXPECT_TRUE(caps1.SupportsRvv128());
  } else {
    EXPECT_EQ(caps1.vlen_bits, 0u);
    EXPECT_FALSE(caps1.SupportsRvv128());
    EXPECT_FALSE(caps1.has_zvbb);
    EXPECT_FALSE(caps1.has_zvkb);
    EXPECT_FALSE(caps1.has_zvkt);
    EXPECT_FALSE(caps1.has_zvkned);
    EXPECT_FALSE(caps1.has_zvknhb);
    EXPECT_FALSE(caps1.has_zvbc);
    EXPECT_FALSE(caps1.has_zvkn);
  }

  // Legacy HostRva23Caps() facade must mirror device_arch_info exactly.
  const Rva23Caps& legacy = HostRva23Caps();
  EXPECT_EQ(legacy.zicond, caps1.has_zicond);
  EXPECT_EQ(legacy.zfa, caps1.has_zfa);
  EXPECT_EQ(legacy.zvbb, caps1.has_zvbb);
  EXPECT_EQ(legacy.zalasr, caps1.has_zalasr);
  EXPECT_EQ(legacy.zvkned, caps1.has_zvkned);
  EXPECT_EQ(legacy.zvknhb, caps1.has_zvknhb);
  EXPECT_EQ(legacy.zvbc, caps1.has_zvbc);
}

TEST(Riscv64CapabilitiesTest, EnvOverridesToggleEveryStandardExtension) {
  ScopedCleanCapabilityEnv clean;

  // Enable every extension from an all-false baseline.
  {
    ScopedEnvVar v("NANDINA_RVV", "1");
    ScopedEnvVar vlen("NANDINA_VLEN", "256");
    ScopedEnvVar zba("NANDINA_ZBA", "1");
    ScopedEnvVar zbb("NANDINA_ZBB", "1");
    ScopedEnvVar zbs("NANDINA_ZBS", "1");
    ScopedEnvVar zicond("NANDINA_ZICOND", "1");
    ScopedEnvVar zicclsm("NANDINA_ZICCLSM", "1");
    ScopedEnvVar zicbom("NANDINA_ZICBOM", "1");
    ScopedEnvVar zicbop("NANDINA_ZICBOP", "1");
    ScopedEnvVar zfa("NANDINA_ZFA", "1");
    ScopedEnvVar zalasr("NANDINA_ZALASR", "1");
    ScopedEnvVar zacas("NANDINA_ZACAS", "1");
    ScopedEnvVar zabha("NANDINA_ZABHA", "1");
    ScopedEnvVar zvbb("NANDINA_ZVBB", "1");
    ScopedEnvVar zvbc("NANDINA_ZVBC", "1");
    ScopedEnvVar zvkn("NANDINA_ZVKN", "1");
    ScopedEnvVar ssdtso("NANDINA_SSDTSO", "1");
    ScopedEnvVar zicfilp("NANDINA_ZICFILP", "1");
    ScopedEnvVar zicfiss("NANDINA_ZICFISS", "1");
    ScopedEnvVar supm("NANDINA_SUPM", "1");

    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(Riscv64Capabilities{});
    EXPECT_TRUE(caps.has_v);
    EXPECT_EQ(caps.vlen_bits, 256u);
    EXPECT_TRUE(caps.SupportsRvv128());
    EXPECT_TRUE(caps.SupportsRvv256());
    EXPECT_FALSE(caps.SupportsRvv512());
    EXPECT_TRUE(caps.has_zba);
    EXPECT_TRUE(caps.has_zbb);
    EXPECT_TRUE(caps.has_zbs);
    EXPECT_TRUE(caps.has_zicond);
    EXPECT_TRUE(caps.has_zicclsm);
    EXPECT_TRUE(caps.has_zicbom);
    EXPECT_TRUE(caps.has_zicbop);
    EXPECT_TRUE(caps.has_zfa);
    EXPECT_TRUE(caps.has_zalasr);
    EXPECT_TRUE(caps.has_zacas);
    EXPECT_TRUE(caps.has_zabha);
    EXPECT_TRUE(caps.has_zvbb);
    EXPECT_TRUE(caps.has_zvbc);
    EXPECT_TRUE(caps.has_zvkn);
    EXPECT_TRUE(caps.has_zvkned);
    EXPECT_TRUE(caps.has_zvknhb);
    EXPECT_TRUE(caps.has_zvkb);
    EXPECT_TRUE(caps.has_zvkt);
    EXPECT_TRUE(caps.has_ssdtso);
    EXPECT_TRUE(caps.SupportsTso());
    EXPECT_TRUE(caps.has_zicfilp);
    EXPECT_TRUE(caps.has_zicfiss);
    EXPECT_TRUE(caps.has_supm);
  }

  // Disable every extension from an all-true baseline.
  {
    ScopedEnvVar v("NANDINA_RVV", "0");
    ScopedEnvVar zba("NANDINA_ZBA", "0");
    ScopedEnvVar zbb("NANDINA_ZBB", "0");
    ScopedEnvVar zbs("NANDINA_ZBS", "0");
    ScopedEnvVar zicond("NANDINA_ZICOND", "0");
    ScopedEnvVar zicclsm("NANDINA_ZICCLSM", "0");
    ScopedEnvVar zicbom("NANDINA_ZICBOM", "0");
    ScopedEnvVar zicbop("NANDINA_ZICBOP", "0");
    ScopedEnvVar zfa("NANDINA_ZFA", "0");
    ScopedEnvVar zalasr("NANDINA_ZALASR", "0");
    ScopedEnvVar zacas("NANDINA_ZACAS", "0");
    ScopedEnvVar zabha("NANDINA_ZABHA", "0");
    ScopedEnvVar zvbb("NANDINA_ZVBB", "0");
    ScopedEnvVar zvbc("NANDINA_ZVBC", "0");
    ScopedEnvVar zvkn("NANDINA_ZVKN", "0");
    ScopedEnvVar ztso("NANDINA_ZTSO", "0");
    ScopedEnvVar ssdtso("NANDINA_SSDTSO", "0");
    ScopedEnvVar zicfilp("NANDINA_ZICFILP", "0");
    ScopedEnvVar zicfiss("NANDINA_ZICFISS", "0");
    ScopedEnvVar supm("NANDINA_SUPM", "0");

    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(MakeAllEnabledCaps(256));
    EXPECT_EQ(caps, Riscv64Capabilities{});
    EXPECT_EQ(caps.ToBitmask(), 0u);
  }
}

TEST(Riscv64CapabilitiesTest, DisablingVectorClearsVlenAndVectorExtensions) {
  ScopedCleanCapabilityEnv clean;
  const Riscv64Capabilities full = MakeAllEnabledCaps(256);

  for (const char* mode : {"rvv0", "disable1", "vlen0"}) {
    SCOPED_TRACE(mode);
    std::vector<ScopedEnvVar*> guards;
    guards.push_back(new ScopedEnvVar("NANDINA_ZVKN", "1"));
    guards.push_back(new ScopedEnvVar("NANDINA_ZVBB", "1"));
    guards.push_back(new ScopedEnvVar("NANDINA_ZVBC", "1"));
    if (std::string(mode) == "rvv0") {
      guards.push_back(new ScopedEnvVar("NANDINA_RVV", "0"));
    } else if (std::string(mode) == "disable1") {
      guards.push_back(new ScopedEnvVar("NANDINA_DISABLE_RVV", "1"));
    } else {
      guards.push_back(new ScopedEnvVar("NANDINA_VLEN", "0"));
    }

    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(full);
    EXPECT_FALSE(caps.has_v);
    EXPECT_EQ(caps.vlen_bits, 0u);
    EXPECT_FALSE(caps.SupportsRvv128());
    EXPECT_FALSE(caps.has_zvbb);
    EXPECT_FALSE(caps.has_zvkb);
    EXPECT_FALSE(caps.has_zvkt);
    EXPECT_FALSE(caps.has_zvkned);
    EXPECT_FALSE(caps.has_zvknhb);
    EXPECT_FALSE(caps.has_zvbc);
    EXPECT_FALSE(caps.has_zvkn);
    // Scalar extensions remain unaffected.
    EXPECT_TRUE(caps.has_zba);
    EXPECT_TRUE(caps.has_zicond);
    EXPECT_TRUE(caps.has_ssdtso);

    for (auto it = guards.rbegin(); it != guards.rend(); ++it) {
      delete *it;
    }
  }
}

TEST(Riscv64CapabilitiesTest, VlenOverridesValidatePowerOfTwoAndUpdateBitmask) {
  ScopedCleanCapabilityEnv clean;
  Riscv64Capabilities base;
  base.has_v = true;
  base.vlen_bits = 128;

  uint32_t mask_128 = 0;
  uint32_t mask_256 = 0;
  uint32_t mask_512 = 0;

  {
    ScopedEnvVar vlen("NANDINA_VLEN", "128");
    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(base);
    EXPECT_EQ(caps.vlen_bits, 128u);
    EXPECT_TRUE(caps.SupportsRvv128());
    EXPECT_FALSE(caps.SupportsRvv256());
    EXPECT_FALSE(caps.SupportsRvv512());
    mask_128 = caps.ToBitmask();
  }
  {
    ScopedEnvVar vlen("NANDINA_VLEN", "256");
    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(base);
    EXPECT_EQ(caps.vlen_bits, 256u);
    EXPECT_TRUE(caps.SupportsRvv128());
    EXPECT_TRUE(caps.SupportsRvv256());
    EXPECT_FALSE(caps.SupportsRvv512());
    mask_256 = caps.ToBitmask();
  }
  {
    ScopedEnvVar vlen("NANDINA_VLEN", "512");
    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(base);
    EXPECT_EQ(caps.vlen_bits, 512u);
    EXPECT_TRUE(caps.SupportsRvv128());
    EXPECT_TRUE(caps.SupportsRvv256());
    EXPECT_TRUE(caps.SupportsRvv512());
    mask_512 = caps.ToBitmask();
  }

  EXPECT_NE(mask_128, mask_256);
  EXPECT_NE(mask_256, mask_512);
  EXPECT_NE(mask_128, mask_512);

  // Invalid VLEN overrides (non-power-of-2, <128, non-numeric) are ignored safely.
  for (const char* bad_vlen : {"64", "192", "abc", "-128"}) {
    SCOPED_TRACE(bad_vlen);
    ScopedEnvVar vlen("NANDINA_VLEN", bad_vlen);
    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(base);
    EXPECT_TRUE(caps.has_v);
    EXPECT_EQ(caps.vlen_bits, 128u);
  }
}

TEST(Riscv64CapabilitiesTest, Rva23KillSwitchPreservesBaselineAndClearsRva23Extensions) {
  ScopedCleanCapabilityEnv clean;
  ScopedEnvVar rva23("NANDINA_RVA23", "0");
  // Even if outer CI set individual RVA23 flags, NANDINA_RVA23=0 wins.
  ScopedEnvVar zicond("NANDINA_ZICOND", "1");
  ScopedEnvVar zacas("NANDINA_ZACAS", "1");
  ScopedEnvVar zvkn("NANDINA_ZVKN", "1");

  Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(MakeAllEnabledCaps(256));
  // Baseline RV64GC+V + RVA22 + TSO preserved.
  EXPECT_TRUE(caps.has_v);
  EXPECT_EQ(caps.vlen_bits, 256u);
  EXPECT_TRUE(caps.has_zba);
  EXPECT_TRUE(caps.has_zbb);
  EXPECT_TRUE(caps.has_zbs);
  EXPECT_TRUE(caps.has_zicclsm);
  EXPECT_TRUE(caps.has_zicbom);
  EXPECT_TRUE(caps.has_zicbop);
  EXPECT_TRUE(caps.has_ssdtso);

  // RVA23+ optional/profile extensions cleared.
  EXPECT_FALSE(caps.has_zicond);
  EXPECT_FALSE(caps.has_zfa);
  EXPECT_FALSE(caps.has_zvbb);
  EXPECT_FALSE(caps.has_zalasr);
  EXPECT_FALSE(caps.has_zacas);
  EXPECT_FALSE(caps.has_zabha);
  EXPECT_FALSE(caps.has_zvkned);
  EXPECT_FALSE(caps.has_zvknhb);
  EXPECT_FALSE(caps.has_zvbc);
  EXPECT_FALSE(caps.has_zvkn);
  EXPECT_FALSE(caps.has_zicfilp);
  EXPECT_FALSE(caps.has_zicfiss);
  EXPECT_FALSE(caps.has_supm);
}

TEST(Riscv64CapabilitiesTest, ZvknSuiteAndSubExtensionInteraction) {
  ScopedCleanCapabilityEnv clean;
  Riscv64Capabilities base;
  base.has_v = true;
  base.vlen_bits = 128;

  {
    ScopedEnvVar zvkn("NANDINA_ZVKN", "1");
    ScopedEnvVar zvknhb("NANDINA_ZVKNHB", "0");
    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(base);
    EXPECT_TRUE(caps.has_zvkned);
    EXPECT_FALSE(caps.has_zvknhb);
    EXPECT_TRUE(caps.has_zvkb);
    EXPECT_TRUE(caps.has_zvkt);
    EXPECT_FALSE(caps.has_zvkn);
  }
  {
    ScopedEnvVar zvkned("NANDINA_ZVKNED", "1");
    ScopedEnvVar zvknhb("NANDINA_ZVKNHB", "1");
    ScopedEnvVar zvbb("NANDINA_ZVBB", "1");  // Zvbb implies Zvkb
    ScopedEnvVar zvkt("NANDINA_ZVKT", "1");
    Riscv64Capabilities caps = ApplyRiscv64CapabilityOverrides(base);
    EXPECT_TRUE(caps.has_zvkb);
    EXPECT_TRUE(caps.has_zvkn);
  }
}

TEST(Riscv64CapabilitiesTest, ScopedOverrideUpdatesAndRestoresGlobalAndLegacyFacade) {
  const Riscv64Capabilities original = GetRiscv64Capabilities();

  Riscv64Capabilities shuttle_saturn = MakeAllEnabledCaps(256);
  shuttle_saturn.has_ztso = false;
  shuttle_saturn.has_ssdtso = true;
  {
    ScopedRiscv64CapabilitiesOverride guard(shuttle_saturn);
    EXPECT_EQ(GetRiscv64Capabilities(), shuttle_saturn);
    EXPECT_EQ(riscv64::device_arch_info::GetHostCapabilities(), shuttle_saturn);
    EXPECT_TRUE(HostRva23Caps().zicond);
    EXPECT_TRUE(HostRva23Caps().zvkned);
    EXPECT_TRUE(GetRiscv64Capabilities().SupportsRvv256());
    EXPECT_TRUE(GetRiscv64Capabilities().has_ssdtso);
  }

  EXPECT_EQ(GetRiscv64Capabilities(), original);
  EXPECT_EQ(HostRva23Caps().zicond, original.has_zicond);
}

TEST(Riscv64CapabilitiesTest, BitmaskHasUniqueBitPerCapabilityFlag) {
  uint32_t seen_bits = 0;
  auto check_single_bit = [&](Riscv64Capabilities caps, const char* name) {
    SCOPED_TRACE(name);
    uint32_t mask = caps.ToBitmask();
    EXPECT_TRUE(std::has_single_bit(mask)) << "mask=0x" << std::hex << mask;
    EXPECT_EQ(seen_bits & mask, 0u) << "collision on " << name;
    seen_bits |= mask;
  };

  { Riscv64Capabilities c; c.has_zicond = true; check_single_bit(c, "zicond"); }
  { Riscv64Capabilities c; c.has_zfa = true; check_single_bit(c, "zfa"); }
  { Riscv64Capabilities c; c.has_zvbb = true; check_single_bit(c, "zvbb"); }
  { Riscv64Capabilities c; c.has_zalasr = true; check_single_bit(c, "zalasr"); }
  { Riscv64Capabilities c; c.has_zvkned = true; check_single_bit(c, "zvkned"); }
  { Riscv64Capabilities c; c.has_zvknhb = true; check_single_bit(c, "zvknhb"); }
  { Riscv64Capabilities c; c.has_zvbc = true; check_single_bit(c, "zvbc"); }
  { Riscv64Capabilities c; c.has_v = true; check_single_bit(c, "v"); }
  { Riscv64Capabilities c; c.has_zba = true; check_single_bit(c, "zba"); }
  { Riscv64Capabilities c; c.has_zbb = true; check_single_bit(c, "zbb"); }
  { Riscv64Capabilities c; c.has_zbs = true; check_single_bit(c, "zbs"); }
  { Riscv64Capabilities c; c.has_zicclsm = true; check_single_bit(c, "zicclsm"); }
  { Riscv64Capabilities c; c.has_zicbom = true; check_single_bit(c, "zicbom"); }
  { Riscv64Capabilities c; c.has_zicbop = true; check_single_bit(c, "zicbop"); }
  { Riscv64Capabilities c; c.has_zacas = true; check_single_bit(c, "zacas"); }
  { Riscv64Capabilities c; c.has_zabha = true; check_single_bit(c, "zabha"); }
  { Riscv64Capabilities c; c.has_zvkn = true; check_single_bit(c, "zvkn"); }
  { Riscv64Capabilities c; c.has_ssdtso = true; check_single_bit(c, "ssdtso"); }
  { Riscv64Capabilities c; c.has_zicfilp = true; check_single_bit(c, "zicfilp"); }
  { Riscv64Capabilities c; c.has_zicfiss = true; check_single_bit(c, "zicfiss"); }
  { Riscv64Capabilities c; c.has_supm = true; check_single_bit(c, "supm"); }
  { Riscv64Capabilities c; c.has_zvkb = true; check_single_bit(c, "zvkb"); }
  { Riscv64Capabilities c; c.has_zvkt = true; check_single_bit(c, "zvkt"); }
  { Riscv64Capabilities c; c.has_ztso = true; check_single_bit(c, "ztso"); }
}

}  // namespace

}  // namespace berberis::device_arch_info
