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

#include <cstdint>
#include <cstring>

#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/rv64i.h"
#include "berberis/base/host_rva23_caps.h"
#include "berberis/runtime_primitives/code_pool.h"

namespace berberis {

namespace {

uint32_t ReadWord(const MachineCode& mc, size_t index) {
  uint32_t word = 0;
  std::memcpy(&word, mc.AddrAs<uint32_t>(static_cast<uint32_t>(index * 4)), sizeof(word));
  return word;
}

TEST(Phase5Rva23AsmTest, EncodeZicondInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.CzeroEqz(as.a0, as.a1, as.a2);  // 0x0ec5d533
  as.CzeroNez(as.a0, as.a1, as.a2);  // 0x0ec5f533
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 8u);
  EXPECT_EQ(ReadWord(mc, 0), 0x0ec5d533u);
  EXPECT_EQ(ReadWord(mc, 1), 0x0ec5f533u);
}

TEST(Phase5Rva23AsmTest, EncodeZalasrInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.LbAq(as.a0, as.a1);
  as.LhAq(as.a0, as.a1);
  as.LwAq(as.a0, as.a1);
  as.LdAq(as.a0, as.a1);
  as.SbRl(as.a0, as.a1);
  as.ShRl(as.a0, as.a1);
  as.SwRl(as.a0, as.a1);
  as.SdRl(as.a0, as.a1);
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 32u);
  // funct5=00110, aq=1, rl=0, rs2=0, rs1=a1(11), funct3={0,1,2,3}, rd=a0(10), op=0x2f
  EXPECT_EQ(ReadWord(mc, 0), 0x3405852fu);
  EXPECT_EQ(ReadWord(mc, 1), 0x3405952fu);
  EXPECT_EQ(ReadWord(mc, 2), 0x3405a52fu);
  EXPECT_EQ(ReadWord(mc, 3), 0x3405b52fu);
  // funct5=00111, aq=0, rl=1, rs2=a0(10), rs1=a1(11), funct3={0,1,2,3}, rd=0, op=0x2f
  EXPECT_EQ(ReadWord(mc, 4), 0x3aa5802fu);
  EXPECT_EQ(ReadWord(mc, 5), 0x3aa5902fu);
  EXPECT_EQ(ReadWord(mc, 6), 0x3aa5a02fu);
  EXPECT_EQ(ReadWord(mc, 7), 0x3aa5b02fu);
}

TEST(Phase5Rva23AsmTest, EncodeZfaInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.FliS(as.fa0, 0);    // -1.0 -> 0xf0100553
  as.FliS(as.fa0, 1);    // min  -> 0xf0108553
  as.FliS(as.fa0, 30);   // inf  -> 0xf01f0553
  as.FliS(as.fa0, 31);   // nan  -> 0xf01f8553
  as.FliD(as.fa0, 0);    // -1.0 -> 0xf2100553
  as.FliD(as.fa0, 1);    // min  -> 0xf2108553
  as.FliD(as.fa0, 30);   // inf  -> 0xf21f0553
  as.FliD(as.fa0, 31);   // nan  -> 0xf21f8553
  as.FminmS(as.fa0, as.fa1, as.fa2);
  as.FmaxmS(as.fa0, as.fa1, as.fa2);
  as.FminmD(as.fa0, as.fa1, as.fa2);
  as.FmaxmD(as.fa0, as.fa1, as.fa2);
  as.FcvtmodWD(as.a0, as.fa1, rv64::Assembler::Rounding::kRtz);
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 52u);
  EXPECT_EQ(ReadWord(mc, 0), 0xf0100553u);
  EXPECT_EQ(ReadWord(mc, 1), 0xf0108553u);
  EXPECT_EQ(ReadWord(mc, 2), 0xf01f0553u);
  EXPECT_EQ(ReadWord(mc, 3), 0xf01f8553u);
  EXPECT_EQ(ReadWord(mc, 4), 0xf2100553u);
  EXPECT_EQ(ReadWord(mc, 5), 0xf2108553u);
  EXPECT_EQ(ReadWord(mc, 6), 0xf21f0553u);
  EXPECT_EQ(ReadWord(mc, 7), 0xf21f8553u);
  EXPECT_EQ(ReadWord(mc, 8), 0x28c5a553u);
  EXPECT_EQ(ReadWord(mc, 9), 0x28c5b553u);
  EXPECT_EQ(ReadWord(mc, 10), 0x2ac5a553u);
  EXPECT_EQ(ReadWord(mc, 11), 0x2ac5b553u);
  EXPECT_EQ(ReadWord(mc, 12), 0xc2859553u);
}

TEST(Phase5Rva23AsmTest, EncodeZvbbInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.VandnVV(as.v1, as.v2, as.v3);
  as.VandnVX(as.v1, as.v2, as.a0);
  as.VbrevV(as.v1, as.v2);
  as.Vbrev8V(as.v1, as.v2);
  as.Vrev8V(as.v1, as.v2);
  as.VclzV(as.v1, as.v2);
  as.VctzV(as.v1, as.v2);
  as.VcpopV(as.v1, as.v2);
  as.VrorVV(as.v1, as.v2, as.v3);
  as.VrorVX(as.v1, as.v2, as.a0);
  as.VrorVI(as.v1, as.v2, 5);
  as.VrorVI(as.v1, as.v2, 33);
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 48u);
  EXPECT_EQ(ReadWord(mc, 0), 0x062180d7u);
  EXPECT_EQ(ReadWord(mc, 1), 0x062540d7u);
  EXPECT_EQ(ReadWord(mc, 2), 0x4a2520d7u);
  EXPECT_EQ(ReadWord(mc, 3), 0x4a2420d7u);
  EXPECT_EQ(ReadWord(mc, 4), 0x4a24a0d7u);
  EXPECT_EQ(ReadWord(mc, 5), 0x4a2620d7u);
  EXPECT_EQ(ReadWord(mc, 6), 0x4a26a0d7u);
  EXPECT_EQ(ReadWord(mc, 7), 0x4a2720d7u);
  EXPECT_EQ(ReadWord(mc, 8), 0x522180d7u);
  EXPECT_EQ(ReadWord(mc, 9), 0x522540d7u);
  EXPECT_EQ(ReadWord(mc, 10), 0x5222b0d7u);
  EXPECT_EQ(ReadWord(mc, 11), 0x5620b0d7u);
}

TEST(Phase5Rva23AsmTest, HostRva23CapsProbeIsStable) {
  const Rva23Caps& caps1 = HostRva23Caps();
  const Rva23Caps& caps2 = HostRva23Caps();
  EXPECT_EQ(&caps1, &caps2);
}

#if defined(__riscv) && (__riscv_xlen == 64)
TEST(Phase5Rva23AsmTest, ExecuteZicondIfSupported) {
  if (!HostRva23Caps().zicond) {
    GTEST_SKIP() << "Zicond not supported on current host/QEMU";
  }
  MachineCode mc;
  rv64::Assembler as(&mc);
  as.CzeroEqz(as.a0, as.a0, as.a1);
  as.Ret();
  as.Finalize();

  auto code_addr = GetDefaultCodePoolInstance()->Add(&mc);
  auto* code = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t)>(code_addr);
  EXPECT_EQ(code(0x1234ULL, 0), 0ULL);
  EXPECT_EQ(code(0x1234ULL, 1), 0x1234ULL);
}
#endif

}  // namespace

}  // namespace berberis
