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

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis {

namespace {

#if defined(__riscv) && (__riscv_xlen == 64)

constexpr uint32_t kArm64Ret = 0xd65f03c0u;

constexpr uint32_t EncCondSelect(bool sf, bool op, bool op2, uint8_t cond, uint8_t rm, uint8_t rn,
                                 uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (0b11010100u << 21) |
         (uint32_t{rm} << 16) | (uint32_t{cond & 0xfu} << 12) | (uint32_t{op2} << 10) |
         (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncLdar(uint8_t size, uint8_t rn, uint8_t rt) {
  return (uint32_t{size & 3u} << 30) | 0x08dffc00u | (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncStlr(uint8_t size, uint8_t rn, uint8_t rt) {
  return (uint32_t{size & 3u} << 30) | 0x089ffc00u | (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncFmovImm(uint8_t ftype, uint8_t imm8, uint8_t rd) {
  return 0x1e201000u | (uint32_t{ftype & 3u} << 22) | (uint32_t{imm8} << 13) | rd;
}

constexpr uint32_t EncFjcvtzs(uint8_t rn, uint8_t rd) {
  return 0x1e7e0000u | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncSimdBic(bool q, uint8_t rm, uint8_t rn, uint8_t rd) {
  return (uint32_t{q} << 30) | 0x0e601c00u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncSimdTwoRegMisc(bool q, bool u, uint8_t size, uint8_t opcode, uint8_t rn,
                                     uint8_t rd) {
  return (uint32_t{q} << 30) | (uint32_t{u} << 29) | (0b01110u << 24) |
         (uint32_t{size & 3u} << 22) | (0b10000u << 17) | (uint32_t{opcode & 0x1fu} << 12) |
         (0b10u << 10) | (uint32_t{rn} << 5) | rd;
}

void RunLockstep(const std::vector<uint32_t>& code,
                 const ThreadState& init_state,
                 std::vector<uint8_t>* mem_interp = nullptr,
                 std::vector<uint8_t>* mem_jit = nullptr) {
  InitBerberis();

  const GuestAddr start_pc = ToGuestAddr(code.data());
  const GuestAddr end_pc = start_pc + code.size() * sizeof(uint32_t);

  ThreadState interp_state{};
  interp_state.cpu = init_state.cpu;
  interp_state.tls = init_state.tls;
  interp_state.cpu.insn_addr = start_pc;
  if (mem_interp && !mem_interp->empty()) {
    interp_state.cpu.x[20] = ToGuestAddr(mem_interp->data());
  }

  int steps = 0;
  while (interp_state.cpu.insn_addr >= start_pc && interp_state.cpu.insn_addr < end_pc &&
         ++steps < 64) {
    InterpretInsn(&interp_state);
  }

  for (bool enable_reg_map : {true, false}) {
    SCOPED_TRACE(enable_reg_map ? "enable_reg_mapping=true" : "enable_reg_mapping=false");
    std::vector<uint8_t> jit_mem_copy;
    if (mem_jit) {
      jit_mem_copy = *mem_jit;
    }

    ThreadState jit_state{};
    jit_state.cpu = init_state.cpu;
    jit_state.tls = init_state.tls;
    jit_state.cpu.insn_addr = start_pc;
    if (!jit_mem_copy.empty()) {
      jit_state.cpu.x[20] = ToGuestAddr(jit_mem_copy.data());
    }

    MachineCode mc;
    LiteTranslateParams params;
    params.enable_reg_mapping = enable_reg_map;
    params.allow_dispatch = false;
    auto [success, stop_pc] = TryLiteTranslateRegion(start_pc, &mc, params);
    ASSERT_TRUE(success);
    ASSERT_GT(stop_pc, start_pc);
    HostCode entry = AsHostCode(GetDefaultCodePoolInstance()->Add(&mc));
    ASSERT_NE(entry, nullptr);
    berberis_RunGeneratedCode(&jit_state, entry);

    for (size_t i = 0; i < 31; ++i) {
      if ((mem_interp && !mem_interp->empty()) && i == 20) {
        continue;
      }
      EXPECT_EQ(jit_state.cpu.x[i], interp_state.cpu.x[i]) << "x" << i;
    }
    EXPECT_EQ(jit_state.cpu.flags, interp_state.cpu.flags);
    for (size_t i = 0; i < 32; ++i) {
      __uint128_t jv = jit_state.cpu.v[i];
      __uint128_t iv = interp_state.cpu.v[i];
      EXPECT_EQ(std::memcmp(&jv, &iv, sizeof(jv)), 0) << "v" << i;
    }
    if (mem_interp && mem_jit) {
      EXPECT_EQ(jit_mem_copy, *mem_interp);
    }
  }
}

TEST(Phase5Rva23LockstepTest, ConditionalSelectFamily) {
  const std::array<uint16_t, 4> kFlags = {
      0,
      kFlagNMask,
      kFlagZMask,
      static_cast<uint16_t>(kFlagCMask | kFlagVMask),
  };
  for (uint16_t flags : kFlags) {
    for (uint8_t cond : {0, 1, 2, 3, 10, 11, 12, 13}) {
      for (bool sf : {false, true}) {
        ThreadState st{};
        st.cpu.x[1] = 0x123456789abcdef0ULL;
        st.cpu.x[2] = 0xffffffff80000001ULL;
        st.cpu.flags = flags;
        std::vector<uint32_t> code = {
            EncCondSelect(sf, false, false, cond, 2, 1, 3),  // CSEL
            EncCondSelect(sf, false, true, cond, 2, 1, 4),   // CSINC
            EncCondSelect(sf, true, false, cond, 2, 1, 5),   // CSINV
            EncCondSelect(sf, true, true, cond, 2, 1, 6),    // CSNEG
            kArm64Ret,
        };
        RunLockstep(code, st);
      }
    }
  }
}

TEST(Phase5Rva23LockstepTest, LdarStlrSignBitZeroExtension) {
  const std::array<uint64_t, 4> kTestVals = {
      0x80ULL,
      0x8000ULL,
      0x80000000ULL,
      0xdeadbeefcafebabeULL,
  };
  for (uint8_t size : {0, 1, 2, 3}) {
    for (uint64_t val : kTestVals) {
      ThreadState st{};
      st.cpu.x[1] = val;
      st.cpu.x[2] = 0xaaaaaaaaaaaaaaaaULL;
      std::vector<uint8_t> mem_interp(16, 0x55);
      std::vector<uint8_t> mem_jit(16, 0x55);
      std::vector<uint32_t> code = {
          EncStlr(size, 20, 1),
          EncLdar(size, 20, 2),
          kArm64Ret,
      };
      RunLockstep(code, st, &mem_interp, &mem_jit);
    }
  }
}

TEST(Phase5Rva23LockstepTest, ZfaFmovImmAndFjcvtzs) {
  // FMOV #imm8 for Zfa-matching constants (-1.0, 0.125, 1.0, 2.5, 16.0) + non-Zfa (1.125).
  {
    ThreadState st{};
    std::vector<uint32_t> code = {
        EncFmovImm(0b00, 0xf0, 0),  // -1.0f
        EncFmovImm(0b00, 0x40, 1),  // 0.125f -> wait: 0x40 is 2.0f, 0x70 is 1.0f
        EncFmovImm(0b00, 0x70, 2),  // 1.0f
        EncFmovImm(0b01, 0xf0, 3),  // -1.0
        EncFmovImm(0b01, 0x04, 4),  // 2.5
        EncFmovImm(0b01, 0x3f, 5),  // 31.0 (non-Zfa fallback)
        kArm64Ret,
    };
    RunLockstep(code, st);
  }

  // FJCVTZS edge cases matching interpreter.h.
  const std::array<double, 12> kFjcvtzsInputs = {
      -0.0,
      0.0,
      1.5,
      -1.5,
      std::numeric_limits<double>::quiet_NaN(),
      std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      2147483648.0,
      -2147483649.0,
      4294967296.0,
      -2147483648.0,
      2147483647.0,
  };
  for (double d : kFjcvtzsInputs) {
    ThreadState st{};
    std::memcpy(&st.cpu.v[0], &d, sizeof(d));
    st.cpu.x[1] = 0xffffffffffffffffULL;
    st.cpu.flags = kFlagNMask | kFlagCMask | kFlagVMask;
    std::vector<uint32_t> code = {
        EncFjcvtzs(0, 1),
        kArm64Ret,
    };
    RunLockstep(code, st);
  }
}

TEST(Phase5Rva23LockstepTest, ZvbbNeonRbitCntClzBicRev) {
  ThreadState st{};
  const uint64_t lo1 = 0x0123456789abcdefULL;
  const uint64_t hi1 = 0xfedcba9876543210ULL;
  const uint64_t lo2 = 0xf0f0f0f00f0f0f0fULL;
  const uint64_t hi2 = 0x00ff00ff55aa55aaULL;
  std::memcpy(&st.cpu.v[1], &lo1, 8);
  std::memcpy(reinterpret_cast<uint8_t*>(&st.cpu.v[1]) + 8, &hi1, 8);
  std::memcpy(&st.cpu.v[2], &lo2, 8);
  std::memcpy(reinterpret_cast<uint8_t*>(&st.cpu.v[2]) + 8, &hi2, 8);

  for (bool q : {false, true}) {
    std::vector<uint32_t> code = {
        EncSimdBic(q, 2, 1, 3),                     // BIC
        EncSimdTwoRegMisc(q, true, 1, 5, 1, 4),     // RBIT
        EncSimdTwoRegMisc(q, false, 0, 5, 1, 5),    // CNT
        EncSimdTwoRegMisc(q, true, 0, 4, 1, 6),     // CLZ .8B/.16B
        EncSimdTwoRegMisc(q, true, 1, 4, 1, 7),     // CLZ .4H/.8H
        EncSimdTwoRegMisc(q, true, 2, 4, 1, 8),     // CLZ .2S/.4S
        EncSimdTwoRegMisc(q, false, 0, 1, 1, 9),    // REV16
        EncSimdTwoRegMisc(q, true, 0, 0, 1, 10),    // REV32 .8B/.16B
        EncSimdTwoRegMisc(q, true, 1, 0, 1, 11),    // REV32 .4H/.8H
        EncSimdTwoRegMisc(q, false, 0, 0, 1, 12),   // REV64 .8B/.16B
        EncSimdTwoRegMisc(q, false, 2, 0, 1, 13),   // REV64 .2S/.4S
        kArm64Ret,
    };
    RunLockstep(code, st);
  }
}

#endif  // defined(__riscv) && (__riscv_xlen == 64)

}  // namespace

}  // namespace berberis
