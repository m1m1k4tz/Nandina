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

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__riscv)
#include <sys/auxv.h>
#endif

#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/rv64i.h"
#include "berberis/runtime_primitives/code_pool.h"

namespace berberis {

namespace {

uint32_t ReadWord(const MachineCode& mc, size_t index) {
  uint32_t word = 0;
  std::memcpy(&word, mc.AddrAs<uint32_t>(static_cast<uint32_t>(index * 4)), sizeof(word));
  return word;
}

TEST(Rv64AssemblerTest, EncodeZbaAndZbbInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.AddUw(as.a0, as.a1, as.a2);      // 0x08c5853b
  as.Sh1add(as.a0, as.a1, as.a2);     // 0x20c5a533
  as.Sh2add(as.a0, as.a1, as.a2);     // 0x20c5c533
  as.Sh3add(as.a0, as.a1, as.a2);     // 0x20c5e533
  as.Sh1addUw(as.a0, as.a1, as.a2);   // 0x20c5a53b
  as.Sh2addUw(as.a0, as.a1, as.a2);   // 0x20c5c53b
  as.Sh3addUw(as.a0, as.a1, as.a2);   // 0x20c5e53b
  as.SlliUw(as.a0, as.a1, 3);         // 0x0835951b
  as.Clz(as.a0, as.a1);               // 0x60059513
  as.Clzw(as.a0, as.a1);              // 0x6005951b
  as.Ctz(as.a0, as.a1);               // 0x60159513
  as.Ctzw(as.a0, as.a1);              // 0x6015951b
  as.Cpop(as.a0, as.a1);              // 0x60259513
  as.Cpopw(as.a0, as.a1);             // 0x6025951b
  as.Rev8(as.a0, as.a1);              // 0x6b85d513
  as.OrcB(as.a0, as.a1);              // 0x2875d513
  as.ZextH(as.a0, as.a1);             // 0x0805c53b
  as.Andn(as.a0, as.a1, as.a2);       // 0x40c5f533
  as.Orn(as.a0, as.a1, as.a2);        // 0x40c5e533
  as.Xnor(as.a0, as.a1, as.a2);       // 0x40c5c533
  as.Min(as.a0, as.a1, as.a2);        // 0x0ac5c533
  as.Minu(as.a0, as.a1, as.a2);       // 0x0ac5d533
  as.Max(as.a0, as.a1, as.a2);        // 0x0ac5e533
  as.Maxu(as.a0, as.a1, as.a2);       // 0x0ac5f533
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 24u * 4u);
  EXPECT_EQ(ReadWord(mc, 0), 0x08c5853bu);
  EXPECT_EQ(ReadWord(mc, 1), 0x20c5a533u);
  EXPECT_EQ(ReadWord(mc, 2), 0x20c5c533u);
  EXPECT_EQ(ReadWord(mc, 3), 0x20c5e533u);
  EXPECT_EQ(ReadWord(mc, 4), 0x20c5a53bu);
  EXPECT_EQ(ReadWord(mc, 5), 0x20c5c53bu);
  EXPECT_EQ(ReadWord(mc, 6), 0x20c5e53bu);
  EXPECT_EQ(ReadWord(mc, 7), 0x0835951bu);
  EXPECT_EQ(ReadWord(mc, 8), 0x60059513u);
  EXPECT_EQ(ReadWord(mc, 9), 0x6005951bu);
  EXPECT_EQ(ReadWord(mc, 10), 0x60159513u);
  EXPECT_EQ(ReadWord(mc, 11), 0x6015951bu);
  EXPECT_EQ(ReadWord(mc, 12), 0x60259513u);
  EXPECT_EQ(ReadWord(mc, 13), 0x6025951bu);
  EXPECT_EQ(ReadWord(mc, 14), 0x6b85d513u);
  EXPECT_EQ(ReadWord(mc, 15), 0x2875d513u);
  EXPECT_EQ(ReadWord(mc, 16), 0x0805c53bu);
  EXPECT_EQ(ReadWord(mc, 17), 0x40c5f533u);
  EXPECT_EQ(ReadWord(mc, 18), 0x40c5e533u);
  EXPECT_EQ(ReadWord(mc, 19), 0x40c5c533u);
  EXPECT_EQ(ReadWord(mc, 20), 0x0ac5c533u);
  EXPECT_EQ(ReadWord(mc, 21), 0x0ac5d533u);
  EXPECT_EQ(ReadWord(mc, 22), 0x0ac5e533u);
  EXPECT_EQ(ReadWord(mc, 23), 0x0ac5f533u);
}

TEST(Rv64AssemblerTest, EncodeAtomicsAndFloatingPoint) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.LrW(as.a0, as.a1, rv64::Assembler::AqRl::kAq);                 // 0x1405a52f
  as.ScW(as.a0, as.a2, as.a1, rv64::Assembler::AqRl::kRl);          // 0x1ac5a52f
  as.LrD(as.a0, as.a1, rv64::Assembler::AqRl::kAqRl);               // 0x1605b52f
  as.ScD(as.a0, as.a2, as.a1, rv64::Assembler::AqRl::kAqRl);        // 0x1ec5b52f
  as.AmoaddD(as.a0, as.a2, as.a1, rv64::Assembler::AqRl::kAqRl);    // 0x06c5b52f
  as.FaddS(as.fa0, as.fa1, as.fa2, rv64::Assembler::Rounding::kRne);  // 0x00c58553
  as.FaddD(as.fa0, as.fa1, as.fa2);                                   // 0x02c5f553 (rm=dyn=7)
  as.FmaddD(as.fa0, as.fa1, as.fa2, as.fa3, rv64::Assembler::Rounding::kRne);  // 0x6ac58543
  as.FmvXD(as.a0, as.fa1);                                            // 0xe2058553
  as.FmvDX(as.fa0, as.a1);                                            // 0xf2058553
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 10u * 4u);
  EXPECT_EQ(ReadWord(mc, 0), 0x1405a52fu);
  EXPECT_EQ(ReadWord(mc, 1), 0x1ac5a52fu);
  EXPECT_EQ(ReadWord(mc, 2), 0x1605b52fu);
  EXPECT_EQ(ReadWord(mc, 3), 0x1ec5b52fu);
  EXPECT_EQ(ReadWord(mc, 4), 0x06c5b52fu);
  EXPECT_EQ(ReadWord(mc, 5), 0x00c58553u);
  EXPECT_EQ(ReadWord(mc, 6), 0x02c5f553u);
  EXPECT_EQ(ReadWord(mc, 7), 0x6ac58543u);
  EXPECT_EQ(ReadWord(mc, 8), 0xe2058553u);
  EXPECT_EQ(ReadWord(mc, 9), 0xf2058553u);
}

TEST(Rv64AssemblerTest, EncodeRvv10Instructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.Vsetivli(as.zero, 4, rv64::Assembler::Vsew::kE32);  // vsetivli zero, 4, e32, m1, ta, ma = 0xcd027057
  as.Vle32V(as.v1, as.a0);                               // vle32.v v1, (a0) = 0x02056087
  as.Vse32V(as.v2, as.a1);                               // vse32.v v2, (a1) = 0x0205e127
  as.VaddVV(as.v3, as.v1, as.v2);                        // vadd.vv v3, v1, v2 = 0x021101d7
  as.VsaddVV(as.v4, as.v1, as.v2);                       // vsadd.vv v4, v1, v2 = 0x86110257
  as.VrgatherVV(as.v5, as.v1, as.v2);                    // vrgather.vv v5, v1, v2 = 0x321102d7
  as.VslidedownVI(as.v6, as.v1, 2);                      // vslidedown.vi v6, v1, 2 = 0x3e113357
  as.VfaddVV(as.v7, as.v1, as.v2);                       // vfadd.vv v7, v1, v2 = 0x021113d7
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 8u * 4u);
  EXPECT_EQ(ReadWord(mc, 0), 0xcd027057u);
  EXPECT_EQ(ReadWord(mc, 1), 0x02056087u);
  EXPECT_EQ(ReadWord(mc, 2), 0x0205e127u);
  EXPECT_EQ(ReadWord(mc, 3), 0x021101d7u);
  EXPECT_EQ(ReadWord(mc, 4), 0x86110257u);
  EXPECT_EQ(ReadWord(mc, 5), 0x321102d7u);
  EXPECT_EQ(ReadWord(mc, 6), 0x3e113357u);
  EXPECT_EQ(ReadWord(mc, 7), 0x021113d7u);
}

#if defined(__riscv)

TEST(Rv64AssemblerTest, ExecuteZbaZbbKernel) {
  MachineCode mc;
  rv64::Assembler as(&mc);
  // uint64_t fn(uint64_t x, uint64_t y):
  //   t0 = sh2add(x, y) = (x << 2) + y
  //   t1 = clz(x)
  //   t2 = rev8(y)
  //   a0 = t0 ^ t1 ^ t2
  as.Sh2add(as.t0, as.a0, as.a1);
  as.Clz(as.t1, as.a0);
  as.Rev8(as.t2, as.a1);
  as.Xor(as.a0, as.t0, as.t1);
  as.Xor(as.a0, as.a0, as.t2);
  as.Ret();
  as.Finalize();

  auto code = GetDefaultCodePoolInstance()->Add(&mc);
  using Fn = uint64_t (*)(uint64_t, uint64_t);
  auto fn = reinterpret_cast<Fn>(code);

  uint64_t x = 0x0010'0000'0000'0005ULL;
  uint64_t y = 0x0123'4567'89ab'cdefULL;
  uint64_t expected = ((x << 2) + y) ^ uint64_t{11} ^ __builtin_bswap64(y);
  EXPECT_EQ(fn(x, y), expected);
}

TEST(Rv64AssemblerTest, ExecuteAtomicAndFpKernel) {
  MachineCode mc;
  rv64::Assembler as(&mc);
  // double fn(uint64_t* counter, double a, double b, double c):
  //   amoadd.d.aqrl t0, 7, (a0)
  //   fmadd.d fa0, fa0, fa1, fa2
  as.Li(as.t1, int64_t{7});
  as.AmoaddD(as.t0, as.t1, as.a0, rv64::Assembler::AqRl::kAqRl);
  as.FmaddD(as.fa0, as.fa0, as.fa1, as.fa2);
  as.Ret();
  as.Finalize();

  auto code = GetDefaultCodePoolInstance()->Add(&mc);
  using Fn = double (*)(uint64_t*, double, double, double);
  auto fn = reinterpret_cast<Fn>(code);

  uint64_t counter = 35;
  double res = fn(&counter, 2.5, 4.0, 1.25);
  EXPECT_EQ(counter, 42u);
  EXPECT_DOUBLE_EQ(res, 11.25);
}

TEST(Rv64AssemblerTest, ExecuteRvvVectorKernel) {
  if (const char* disable = std::getenv("NANDINA_DISABLE_RVV");
      disable && disable[0] == '1') {
    GTEST_SKIP() << "RVV disabled via NANDINA_DISABLE_RVV";
  }
  if ((getauxval(AT_HWCAP) & (1UL << ('V' - 'A'))) == 0) {
    GTEST_SKIP() << "Host RV64 CPU lacks RVV 1.0 extension";
  }

  MachineCode mc;
  rv64::Assembler as(&mc);
  // void fn(const int32_t* a, const int32_t* b, int32_t* out)
  as.Vsetivli(as.zero, 4, rv64::Assembler::Vsew::kE32);
  as.Vle32V(as.v1, as.a0);
  as.Vle32V(as.v2, as.a1);
  as.VsaddVV(as.v3, as.v1, as.v2);
  as.Vse32V(as.v3, as.a2);
  as.Ret();
  as.Finalize();

  auto code = GetDefaultCodePoolInstance()->Add(&mc);
  using Fn = void (*)(const int32_t*, const int32_t*, int32_t*);
  auto fn = reinterpret_cast<Fn>(code);

  alignas(16) int32_t a[4] = {10, 2000000000, -2000000000, 42};
  alignas(16) int32_t b[4] = {32, 1000000000, -1000000000, -2};
  alignas(16) int32_t out[4] = {0, 0, 0, 0};
  fn(a, b, out);

  EXPECT_EQ(out[0], 42);
  EXPECT_EQ(out[1], INT32_MAX);
  EXPECT_EQ(out[2], INT32_MIN);
  EXPECT_EQ(out[3], 40);
}

TEST(Rv64AssemblerTest, ExecuteLiBoundaryImmediates) {
  const int64_t kValues[] = {
      0,
      1,
      -1,
      2047,
      2048,
      -2048,
      -2049,
      0x7fff'f7ffLL,
      0x7fff'f800LL,
      0x7fff'ffe0LL,
      0x7fff'ffffLL,
      0x8000'0000LL,
      -0x8000'0000LL,
      -0x8000'0001LL,
      static_cast<int64_t>(0xffff'ffff'8000'0000ULL),
      static_cast<int64_t>(0xdead'beef'cafe'babeULL),
  };

  for (int64_t val : kValues) {
    MachineCode mc;
    rv64::Assembler as(&mc);
    as.Li(as.a0, val);
    as.Ret();
    as.Finalize();

    auto code = GetDefaultCodePoolInstance()->Add(&mc);
    using Fn = int64_t (*)();
    auto fn = reinterpret_cast<Fn>(code);
    EXPECT_EQ(fn(), val) << "Li failed for 0x" << std::hex << static_cast<uint64_t>(val);
  }
}

TEST(Rv64AssemblerTest, EncodeAndExecuteZicfilpLpad) {
  MachineCode mc;
  rv64::Assembler as(&mc);
  as.Lpad(0);
  as.Lpad(0x12345u);
  as.Li(as.a0, 42);
  as.Ret();
  as.Finalize();

  ASSERT_GE(mc.install_size(), 12u);
  uint32_t w0 = 0;
  uint32_t w1 = 0;
  std::memcpy(&w0, mc.code_data(), sizeof(w0));
  std::memcpy(&w1, mc.code_data() + 4, sizeof(w1));
  EXPECT_EQ(w0, 0x0000'0017u);  // auipc x0, 0 (lpad 0)
  EXPECT_EQ(w1, 0x1234'5017u);  // auipc x0, 0x12345 (lpad 0x12345)

  // lpad (auipc x0, imm) is a HINT/NOP on non-Zicfilp cores and executes cleanly.
  auto code = GetDefaultCodePoolInstance()->Add(&mc);
  using Fn = int64_t (*)();
  auto fn = reinterpret_cast<Fn>(code);
  EXPECT_EQ(fn(), 42);
}

#endif  // defined(__riscv)

}  // namespace

}  // namespace berberis
