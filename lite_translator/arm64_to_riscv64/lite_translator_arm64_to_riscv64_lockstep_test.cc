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
#include <memory>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "lite_translator/arm64_to_riscv64/lite_translator.h"

namespace berberis {

namespace {

#if defined(__riscv) && (__riscv_xlen == 64)

constexpr uint32_t kArm64Nop = 0xd503201fu;
constexpr uint32_t kArm64Ret = 0xd65f03c0u;

// Helper encoders for ARM64 A64 instructions used in lockstep verification.
constexpr uint32_t EncAddSubImm(bool sf, bool op, bool s, uint32_t imm12, uint8_t rn, uint8_t rd,
                                bool sh = false) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (uint32_t{s} << 29) | (0b100010u << 23) |
         (uint32_t{sh} << 22) | ((imm12 & 0xfffu) << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncAddSubShiftedReg(bool sf, bool op, bool s, uint8_t shift, uint8_t rm,
                                       uint8_t imm6, uint8_t rn, uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (uint32_t{s} << 29) | (0b01011u << 24) |
         (uint32_t{shift & 3u} << 22) | (uint32_t{rm} << 16) | (uint32_t{imm6 & 0x3fu} << 10) |
         (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncAddSubWithCarry(bool sf, bool op, bool s, uint8_t rm, uint8_t rn,
                                      uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (uint32_t{s} << 29) | (0b11010000u << 21) |
         (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncLogicalShiftedReg(bool sf, uint8_t opc, uint8_t shift, bool n, uint8_t rm,
                                        uint8_t imm6, uint8_t rn, uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{opc & 3u} << 29) | (0b01010u << 24) |
         (uint32_t{shift & 3u} << 22) | (uint32_t{n} << 21) | (uint32_t{rm} << 16) |
         (uint32_t{imm6 & 0x3fu} << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncMoveWide(bool sf, uint8_t opc, uint8_t hw, uint16_t imm16, uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{opc & 3u} << 29) | (0b100101u << 23) |
         (uint32_t{hw & 3u} << 21) | (uint32_t{imm16} << 5) | rd;
}

constexpr uint32_t EncBitfield(bool sf, uint8_t opc, uint8_t immr, uint8_t imms, uint8_t rn,
                               uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{opc & 3u} << 29) | (0b100110u << 23) |
         (uint32_t{sf} << 22) | (uint32_t{immr & 0x3fu} << 16) | (uint32_t{imms & 0x3fu} << 10) |
         (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncExtr(bool sf, uint8_t rm, uint8_t imms, uint8_t rn, uint8_t rd) {
  return (uint32_t{sf} << 31) | (0b00100111u << 23) | (uint32_t{sf} << 22) | (uint32_t{rm} << 16) |
         (uint32_t{imms & 0x3fu} << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncCondSelect(bool sf, bool op, uint8_t rm, uint8_t cond, uint8_t o2, uint8_t rn,
                                 uint8_t rd) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (0b011010100u << 21) | (uint32_t{rm} << 16) |
         (uint32_t{cond & 0xfu} << 12) | (uint32_t{o2 & 3u} << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncCondCmpReg(bool sf, bool op, uint8_t rm, uint8_t cond, uint8_t rn,
                                 uint8_t nzcv) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (0b111010010u << 21) | (uint32_t{rm} << 16) |
         (uint32_t{cond & 0xfu} << 12) | (uint32_t{rn} << 5) | (nzcv & 0xfu);
}

constexpr uint32_t EncDataProc1Src(bool sf, uint8_t opcode, uint8_t rn, uint8_t rd) {
  return (uint32_t{sf} << 31) | (0b1011010110000000000u << 12) | (uint32_t{opcode & 0x3fu} << 10) |
         (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncDataProc2Src(bool sf, uint8_t opcode, uint8_t rm, uint8_t rn, uint8_t rd) {
  return (uint32_t{sf} << 31) | (0b0011010110u << 21) | (uint32_t{rm} << 16) |
         (uint32_t{opcode & 0x3fu} << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncMaddSub(bool sf, bool sub, uint8_t rm, uint8_t ra, uint8_t rn, uint8_t rd) {
  return (uint32_t{sf} << 31) | (0b0011011000u << 21) | (uint32_t{rm} << 16) |
         (uint32_t{sub} << 15) | (uint32_t{ra} << 10) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncBranchCond(uint8_t cond, int32_t insn_offset) {
  return 0x54000000u | ((static_cast<uint32_t>(insn_offset) & 0x7ffffu) << 5) | (cond & 0xfu);
}

constexpr uint32_t EncCbz(bool sf, bool nz, int32_t insn_offset, uint8_t rt) {
  return (uint32_t{sf} << 31) | (0b011010u << 25) | (uint32_t{nz} << 24) |
         ((static_cast<uint32_t>(insn_offset) & 0x7ffffu) << 5) | rt;
}

constexpr uint32_t EncTbz(bool nz, uint8_t bit, int32_t insn_offset, uint8_t rt) {
  return (uint32_t{(bit >> 5) & 1u} << 31) | (0b011011u << 25) | (uint32_t{nz} << 24) |
         (uint32_t{bit & 0x1fu} << 19) | ((static_cast<uint32_t>(insn_offset) & 0x3fffu) << 5) |
         rt;
}

constexpr uint32_t EncLdrStrUoff(uint8_t size, uint8_t opc, uint32_t uimm12, uint8_t rn,
                                 uint8_t rt) {
  return (uint32_t{size & 3u} << 30) | (0b111001u << 24) | (uint32_t{opc & 3u} << 22) |
         ((uimm12 & 0xfffu) << 10) | (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncLdpStpOff(uint8_t opc, bool is_load, int32_t simm7, uint8_t rt2, uint8_t rn,
                                uint8_t rt) {
  return (uint32_t{opc & 3u} << 30) | (0b1010010u << 23) | (uint32_t{is_load} << 22) |
         ((static_cast<uint32_t>(simm7) & 0x7fu) << 15) | (uint32_t{rt2} << 10) |
         (uint32_t{rn} << 5) | rt;
}

constexpr uint32_t EncFp2Src(bool is_double, uint32_t op_base, uint8_t rm, uint8_t rn, uint8_t rd) {
  return op_base | (uint32_t{is_double} << 22) | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncFp1Src(bool is_double, uint32_t op_base, uint8_t rn, uint8_t rd) {
  return op_base | (uint32_t{is_double} << 22) | (uint32_t{rn} << 5) | rd;
}

constexpr uint32_t EncFp3Src(bool is_double, uint32_t op_base, uint8_t rm, uint8_t ra, uint8_t rn,
                             uint8_t rd) {
  return op_base | (uint32_t{is_double} << 22) | (uint32_t{rm} << 16) | (uint32_t{ra} << 10) |
         (uint32_t{rn} << 5) | rd;
}

struct LockstepOptions {
  bool check_flags = true;
  bool check_fpsr = true;
  uint32_t ignore_gpr_mask = 0;
};

void PopulateInitialState(ThreadState* state, uint64_t seed) {
  auto next = [&seed]() -> uint64_t {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
  };
  std::memset(&state->cpu, 0, sizeof(state->cpu));
  for (int i = 0; i < 31; ++i) {
    state->cpu.x[i] = next();
  }
  state->cpu.sp = 0x00007fff00001000ULL;
  state->tls = 0x0000555512345678ULL;
  state->cpu.flags = NzcvToFlags((next() & 0xfULL) << 28);
  state->cpu.cached_fpcr = 0;
  state->cpu.emulated_fpsr = 0;
  for (int i = 0; i < 32; ++i) {
    uint64_t lo = next();
    uint64_t hi = next();
    state->cpu.v[i] = (static_cast<unsigned __int128>(hi) << 64) | lo;
  }
}

void RunLockstepBlock(const std::vector<uint32_t>& code,
                      const ThreadState& init_state,
                      std::vector<uint8_t>* mem_interp = nullptr,
                      std::vector<uint8_t>* mem_jit = nullptr,
                      LockstepOptions opts = {}) {
  InitBerberis();

  ASSERT_FALSE(code.empty());
  const GuestAddr start_pc = ToGuestAddr(code.data());
  const GuestAddr end_pc = start_pc + code.size() * sizeof(uint32_t);

  // Reference run: Tier-0 C++ interpreter until it leaves the block (or hits end_pc).
  ThreadState interp_state{};
  interp_state.cpu = init_state.cpu;
  interp_state.tls = init_state.tls;
  interp_state.cpu.insn_addr = start_pc;
  if (mem_interp && !mem_interp->empty()) {
    interp_state.cpu.x[20] = ToGuestAddr(mem_interp->data());
  }

  int interp_steps = 0;
  while (interp_state.cpu.insn_addr >= start_pc && interp_state.cpu.insn_addr < end_pc &&
         ++interp_steps < 128) {
    InterpretInsn(&interp_state);
  }

  // Run LiteTranslator with BOTH enable_reg_mapping = true and false.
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

    HostCode host_code = AsHostCode(GetDefaultCodePoolInstance()->Add(&mc));
    ASSERT_NE(host_code, nullptr);

    berberis_RunGeneratedCode(&jit_state, host_code);

    // If the translated block ended early (before end_pc and within [start_pc, end_pc)), step any
    // remaining blocks to match the interpreter's block execution.
    int safety = 0;
    while (jit_state.cpu.insn_addr >= start_pc && jit_state.cpu.insn_addr < end_pc &&
           ++safety < 32) {
      MachineCode next_mc;
      auto [ok2, stop2] = TryLiteTranslateRegion(jit_state.cpu.insn_addr, &next_mc, params);
      ASSERT_TRUE(ok2);
      ASSERT_GT(stop2, jit_state.cpu.insn_addr);
      HostCode next_code = AsHostCode(GetDefaultCodePoolInstance()->Add(&next_mc));
      berberis_RunGeneratedCode(&jit_state, next_code);
    }

    EXPECT_EQ(jit_state.cpu.insn_addr, interp_state.cpu.insn_addr);
    EXPECT_EQ(jit_state.cpu.sp, interp_state.cpu.sp);
    EXPECT_EQ(jit_state.tls, interp_state.tls);
    if (opts.check_flags) {
      EXPECT_EQ(jit_state.cpu.flags, interp_state.cpu.flags)
          << "NZCV mismatch: jit=0x" << std::hex << jit_state.cpu.flags << " interp=0x"
          << interp_state.cpu.flags;
    }
    if (opts.check_fpsr) {
      EXPECT_EQ(jit_state.cpu.emulated_fpsr, interp_state.cpu.emulated_fpsr);
    }
    for (int i = 0; i < 31; ++i) {
      if ((mem_interp && i == 20) || ((opts.ignore_gpr_mask >> i) & 1u)) {
        continue;  // Base/derived pointers to distinct memory buffers.
      }
      EXPECT_EQ(jit_state.cpu.x[i], interp_state.cpu.x[i]) << "GPR x[" << i << "] mismatch";
    }
    for (int i = 0; i < 32; ++i) {
      uint64_t j_lo = static_cast<uint64_t>(jit_state.cpu.v[i]);
      uint64_t j_hi = static_cast<uint64_t>(jit_state.cpu.v[i] >> 64);
      uint64_t i_lo = static_cast<uint64_t>(interp_state.cpu.v[i]);
      uint64_t i_hi = static_cast<uint64_t>(interp_state.cpu.v[i] >> 64);
      EXPECT_EQ(j_lo, i_lo) << "SIMD v[" << i << "] lo mismatch";
      EXPECT_EQ(j_hi, i_hi) << "SIMD v[" << i << "] hi mismatch";
    }
    if (mem_interp && mem_jit) {
      EXPECT_EQ(jit_mem_copy, *mem_interp) << "Memory buffer mismatch";
    }
  }
}

TEST(LiteTranslatorRv64LockstepTest, ScalarAluAndNzcvBoundaries) {
  const uint64_t kEdgeVals[] = {
      0x0ULL,
      0x1ULL,
      0x7fffffffULL,
      0x80000000ULL,
      0xffffffffULL,
      0x7fffffffffffffffULL,
      0x8000000000000000ULL,
      0xffffffffffffffffULL,
  };

  for (uint64_t a : kEdgeVals) {
    for (uint64_t b : kEdgeVals) {
      ThreadState init{};
      PopulateInitialState(&init, 0x1001ULL ^ a ^ (b * 31));
      init.cpu.x[1] = a;
      init.cpu.x[2] = b;

      // Test 64-bit ADDS, SUBS, CMN, CMP, ADCS, SBCS, ANDS, BICS, and dead-flag lookahead.
      std::vector<uint32_t> code = {
          // Dead flag-setter followed immediately by live flag-setter (exercises dead-flag elision)
          EncAddSubShiftedReg(/*sf=*/true, /*op=*/false, /*s=*/true, 0, 2, 0, 1, 3),  // ADDS X3, X1, X2
          EncAddSubShiftedReg(/*sf=*/true, /*op=*/true, /*s=*/true, 0, 2, 0, 1, 4),   // SUBS X4, X1, X2
          EncAddSubWithCarry(/*sf=*/true, /*op=*/false, /*s=*/true, 2, 1, 5),         // ADCS X5, X1, X2
          EncAddSubWithCarry(/*sf=*/true, /*op=*/true, /*s=*/true, 2, 1, 6),          // SBCS X6, X1, X2
          EncAddSubImm(/*sf=*/true, /*op=*/false, /*s=*/true, 1, 1, 31),              // CMN X1, #1
          EncAddSubWithCarry(/*sf=*/true, /*op=*/false, /*s=*/false, 4, 3, 7),        // ADC X7, X3, X4
          EncAddSubImm(/*sf=*/true, /*op=*/true, /*s=*/true, 0xfff, 2, 31),           // CMP X2, #4095
          EncAddSubWithCarry(/*sf=*/true, /*op=*/true, /*s=*/true, 5, 6, 8),          // SBCS X8, X6, X5
          kArm64Ret,
      };
      init.cpu.x[30] = 0x10000ULL;
      RunLockstepBlock(code, init);

      // 32-bit equivalents.
      std::vector<uint32_t> code32 = {
          EncAddSubShiftedReg(/*sf=*/false, /*op=*/false, /*s=*/true, 0, 2, 0, 1, 3),  // ADDS W3, W1, W2
          EncAddSubWithCarry(/*sf=*/false, /*op=*/false, /*s=*/true, 2, 1, 4),         // ADCS W4, W1, W2
          EncAddSubShiftedReg(/*sf=*/false, /*op=*/true, /*s=*/true, 0, 2, 0, 1, 5),   // SUBS W5, W1, W2
          EncAddSubWithCarry(/*sf=*/false, /*op=*/true, /*s=*/true, 2, 1, 6),          // SBCS W6, W1, W2
          EncLogicalShiftedReg(/*sf=*/false, 3, 0, true, 2, 0, 1, 7),                  // BICS W7, W1, W2
          kArm64Ret,
      };
      RunLockstepBlock(code32, init);
    }
  }
}

TEST(LiteTranslatorRv64LockstepTest, LogicalBitfieldExtrMulDivAndCondOps) {
  ThreadState init{};
  PopulateInitialState(&init, 0xdeadbeef12345678ULL);
  init.cpu.x[1] = 0x0123456789abcdefULL;
  init.cpu.x[2] = 0xfedcba9876543210ULL;
  init.cpu.x[3] = 0ULL;                  // zero divisor test
  init.cpu.x[4] = 0x8000000000000000ULL; // INT64_MIN
  init.cpu.x[5] = 0xffffffffffffffffULL; // -1
  init.cpu.x[6] = 0x0000000080000000ULL; // INT32_MIN
  init.cpu.x[30] = 0x20000ULL;

  std::vector<uint32_t> code = {
      // Zbb logicals: BIC, ORN, EON + shifts
      EncLogicalShiftedReg(true, 0, 0, true, 2, 5, 1, 10),   // BIC X10, X1, X2, LSL #5
      EncLogicalShiftedReg(true, 1, 1, true, 2, 7, 1, 11),   // ORN X11, X1, X2, LSR #7
      EncLogicalShiftedReg(true, 2, 2, true, 2, 3, 1, 12),   // EON X12, X1, X2, ASR #3
      EncLogicalShiftedReg(false, 3, 3, false, 2, 9, 1, 13), // ANDS W13, W1, W2, ROR #9
      // MoveWide: MOVZ, MOVN, MOVK
      EncMoveWide(true, 2, 0, 0x1234, 14),                   // MOVZ X14, #0x1234
      EncMoveWide(true, 3, 1, 0x5678, 14),                   // MOVK X14, #0x5678, LSL #16
      EncMoveWide(true, 3, 3, 0xabcd, 14),                   // MOVK X14, #0xabcd, LSL #48
      EncMoveWide(false, 0, 1, 0x00ff, 15),                  // MOVN W15, #0x00ff, LSL #16
      // Bitfields: UBFM, SBFM, BFM + EXTR / ROR
      EncBitfield(true, 2, 8, 23, 1, 16),                    // UBFX X16, X1, #8, #16
      EncBitfield(true, 0, 4, 19, 2, 17),                    // SBFX X17, X2, #4, #16
      EncBitfield(true, 1, 48, 15, 1, 14),                   // BFI X14, X1, #16, #16
      EncBitfield(false, 0, 0, 7, 2, 18),                    // SXTB W18, W2
      EncExtr(true, 1, 13, 1, 19),                           // ROR X19, X1, #13
      EncExtr(true, 2, 19, 1, 20),                           // EXTR X20, X1, X2, #19
      EncExtr(false, 2, 7, 1, 21),                           // EXTR W21, W1, W2, #7
      // DataProc1Src: CLZ, CLS, REV, REV32
      EncDataProc1Src(true, 4, 1, 22),                       // CLZ X22, X1
      EncDataProc1Src(true, 5, 2, 23),                       // CLS X23, X2
      EncDataProc1Src(true, 3, 1, 24),                       // REV X24, X1
      EncDataProc1Src(false, 2, 2, 25),                      // REV W25, W2
      // DataProc2Src: UDIV/SDIV including /0 and INT_MIN/-1
      EncDataProc2Src(true, 2, 3, 1, 26),                    // UDIV X26, X1, X3 (div by 0 -> 0)
      EncDataProc2Src(true, 3, 5, 4, 27),                    // SDIV X27, X4, X5 (INT64_MIN/-1)
      EncDataProc2Src(false, 3, 5, 6, 28),                   // SDIV W28, W6, W5 (INT32_MIN/-1)
      EncDataProc2Src(true, 11, 10, 1, 29),                  // RORV X29, X1, X10
      // MADD/MSUB/SMULH/UMULH
      EncMaddSub(true, false, 2, 10, 1, 7),                  // MADD X7, X1, X2, X10
      EncMaddSub(false, true, 2, 11, 1, 8),                  // MSUB W8, W1, W2, W11
      0x9b407c00u | (2u << 16) | (1u << 5) | 9u,             // SMULH X9, X1, X2
      // CSEL / CSINC / CSINV / CSNEG / CCMP / CCMN
      EncCondCmpReg(true, true, 2, /*LT*/ 0xb, 1, 0b0101),   // CCMP X1, X2, #5, LT
      EncCondSelect(true, false, 2, /*GE*/ 0xa, 0, 1, 10),   // CSEL X10, X1, X2, GE
      EncCondSelect(true, false, 2, /*EQ*/ 0x0, 1, 1, 11),   // CSINC X11, X1, X2, EQ
      EncCondSelect(true, true, 2, /*NE*/ 0x1, 0, 1, 12),    // CSINV X12, X1, X2, NE
      EncCondSelect(true, true, 2, /*HI*/ 0x8, 1, 1, 13),    // CSNEG X13, X1, X2, HI
      kArm64Ret,
  };

  RunLockstepBlock(code, init);
}

TEST(LiteTranslatorRv64LockstepTest, ControlFlowBranchesAndSystemRegs) {
  // Verify all 14 B.cond conditions across all 16 NZCV states, plus CBZ/CBNZ/TBZ/TBNZ/MRS/MSR.
  for (uint32_t nzcv = 0; nzcv < 16; ++nzcv) {
    for (uint8_t cond = 0; cond < 14; ++cond) {
      ThreadState init{};
      PopulateInitialState(&init, 0x3333ULL + nzcv * 17 + cond);
      init.cpu.flags = NzcvToFlags(nzcv << 28);
      init.cpu.x[30] = 0x40000ULL;

      std::vector<uint32_t> code = {
          EncBranchCond(cond, 2),  // B.cond +8 (taken -> index 2)
          EncAddSubImm(true, false, false, 1, 0, 0),
          EncAddSubImm(true, false, false, 2, 0, 0),
          kArm64Ret,
      };
      RunLockstepBlock(code, init);
    }
  }

  // Test MRS/MSR TPIDR_EL0 and MRS/MSR NZCV + CBZ/CBNZ/TBZ/TBNZ.
  ThreadState init{};
  PopulateInitialState(&init, 0x9999ULL);
  init.cpu.x[1] = 0x0000112233445566ULL;
  init.cpu.x[2] = 0xa0000000ULL;  // N=1, Z=0, C=1, V=0
  init.cpu.x[3] = 1ULL << 42;
  init.cpu.x[30] = 0x50000ULL;

  std::vector<uint32_t> code = {
      0xd53bd040u | 4u,           // MRS X4, TPIDR_EL0
      0xd51bd040u | 1u,           // MSR TPIDR_EL0, X1
      0xd53bd040u | 5u,           // MRS X5, TPIDR_EL0
      0xd51b4200u | 2u,           // MSR NZCV, X2
      0xd53b4200u | 6u,           // MRS X6, NZCV
      EncTbz(/*nz=*/true, 42, 2, 3),  // TBNZ X3, #42, +8
      kArm64Nop,
      EncCbz(/*sf=*/true, /*nz=*/false, 1, 3),  // CBZ X3, +4
      kArm64Ret,
  };
  RunLockstepBlock(code, init);
}

TEST(LiteTranslatorRv64LockstepTest, MemoryOpsAndLseAtomics) {
  std::vector<uint8_t> mem_interp(256, 0);
  for (size_t i = 0; i < mem_interp.size(); ++i) {
    mem_interp[i] = static_cast<uint8_t>((i * 37 + 13) & 0xffu);
  }
  // Place bit-31-set 32-bit value at offset 64 to stress RV64 GCC PR104831 sign-extension!
  uint32_t bit31_val = 0x80000020u;
  std::memcpy(mem_interp.data() + 64, &bit31_val, sizeof(bit31_val));
  std::vector<uint8_t> mem_jit = mem_interp;

  ThreadState init{};
  PopulateInitialState(&init, 0x7777ULL);
  init.cpu.x[1] = 0x80000020ULL;            // expected for 32-bit CASAL (succeeds)
  init.cpu.x[2] = 0x80000099ULL;            // new value for 32-bit CASAL
  init.cpu.x[3] = 0x0000000000000005ULL;    // addend / mask
  init.cpu.x[4] = 0x0000000000000004ULL;    // index for reg-offset load/store
  init.cpu.x[30] = 0x60000ULL;

  // x[20] is set by RunLockstepBlock to each memory buffer base.
  std::vector<uint32_t> code = {
      // Scalar unsigned-offset loads/stores + pair load/store
      EncLdrStrUoff(3, 1, 0, 20, 5),            // LDR X5, [X20, #0]
      EncLdrStrUoff(2, 1, 2, 20, 6),            // LDR W6, [X20, #8]
      EncLdrStrUoff(1, 2, 6, 20, 7),            // LDRSH X7, [X20, #12]
      EncLdrStrUoff(0, 3, 15, 20, 8),           // LDRSB W8, [X20, #15]
      EncLdrStrUoff(3, 0, 4, 20, 5),            // STR X5, [X20, #32]
      EncLdpStpOff(2, false, 6, 6, 20, 5),      // STP X5, X6, [X20, #48]
      EncLdpStpOff(2, true, 6, 10, 20, 9),      // LDP X9, X10, [X20, #48]
      // Compute offset pointer X21 = X20 + 64 for atomics
      EncAddSubImm(true, false, false, 64, 20, 21),
      // 32-bit CASAL on 0x80000020 (bit 31 set!) -> must succeed
      0x88e0fc00u | (1u << 16) | (21u << 5) | 2u,  // CASAL W1, W2, [X21]
      // 32-bit CASAL with mismatching expected -> must fail and return old value
      0x88e0fc00u | (3u << 16) | (21u << 5) | 1u,  // CASAL W3, W1, [X21]
      // LSE 32-bit LDADDAL, LDCLRAL, LDSETAL, LDEORAL, SWPAL, LDSMAXAL, LDUMAXAL
      0xb8e00000u | (3u << 16) | (21u << 5) | 11u, // LDADDAL W3, W11, [X21]
      0xb8e01000u | (3u << 16) | (21u << 5) | 12u, // LDCLRAL W3, W12, [X21]
      0xb8e03000u | (3u << 16) | (21u << 5) | 13u, // LDSETAL W3, W13, [X21]
      0xb8e02000u | (3u << 16) | (21u << 5) | 14u, // LDEORAL W3, W14, [X21]
      0xb8e08000u | (2u << 16) | (21u << 5) | 15u, // SWPAL W2, W15, [X21]
      0xb8e04000u | (1u << 16) | (21u << 5) | 16u, // LDSMAXAL W1, W16, [X21]
      0xb8e06000u | (2u << 16) | (21u << 5) | 17u, // LDUMAXAL W2, W17, [X21]
      // 64-bit atomics at X22 = X20 + 80
      EncAddSubImm(true, false, false, 80, 20, 22),
      0xc8dffc00u | (22u << 5) | 18u,              // LDAR X18, [X22]
      0xc89ffc00u | (22u << 5) | 5u,               // STLR X5, [X22]
      0xc8e0fc00u | (5u << 16) | (22u << 5) | 6u,  // CASAL X5, X6, [X22]
      0xf8e00000u | (3u << 16) | (22u << 5) | 19u, // LDADDAL X3, X19, [X22]
      0xf8e05000u | (1u << 16) | (22u << 5) | 23u, // LDSMINAL X1, X23, [X22]
      0xf8e07000u | (2u << 16) | (22u << 5) | 24u, // LDUMINAL X2, X24, [X22]
      kArm64Ret,
  };

  LockstepOptions mem_opts{};
  mem_opts.ignore_gpr_mask = (1u << 21) | (1u << 22);  // Derived pointers x20+64, x20+80
  RunLockstepBlock(code, init, &mem_interp, &mem_jit, mem_opts);
}

TEST(LiteTranslatorRv64LockstepTest, ScalarFloatingPointAndConversions) {
  ThreadState init{};
  PopulateInitialState(&init, 0x5555ULL);
  init.cpu.x[30] = 0x70000ULL;

  auto SetDouble = [&](int reg, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    init.cpu.v[reg] = static_cast<unsigned __int128>(bits);
  };
  auto SetFloat = [&](int reg, float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    init.cpu.v[reg] = static_cast<unsigned __int128>(bits);
  };

  SetDouble(0, 3.5);
  SetDouble(1, -2.25);
  SetDouble(2, 16.0);
  SetFloat(3, 1.5f);
  SetFloat(4, -4.75f);
  SetDouble(5, std::nan("1"));  // NaN input to test FCVTZS/FCVTZU -> 0 and FCMP unordered flags
  init.cpu.x[1] = static_cast<uint64_t>(-42LL);
  init.cpu.x[2] = 123456789ULL;

  std::vector<uint32_t> code = {
      // Double arithmetic + FMA + unary
      EncFp2Src(true, 0x1e202800u, 1, 0, 6),       // FADD D6, D0, D1
      EncFp2Src(true, 0x1e203800u, 1, 0, 7),       // FSUB D7, D0, D1
      EncFp2Src(true, 0x1e200800u, 1, 0, 8),       // FMUL D8, D0, D1
      EncFp2Src(true, 0x1e201800u, 1, 0, 9),       // FDIV D9, D0, D1
      EncFp2Src(true, 0x1e208800u, 1, 0, 10),      // FNMUL D10, D0, D1
      EncFp3Src(true, 0x1f000000u, 1, 2, 0, 11),   // FMADD D11, D0, D1, D2
      EncFp3Src(true, 0x1f008000u, 1, 2, 0, 12),   // FMSUB D12, D0, D1, D2
      EncFp3Src(true, 0x1f200000u, 1, 2, 0, 13),   // FNMADD D13, D0, D1, D2
      EncFp3Src(true, 0x1f208000u, 1, 2, 0, 14),   // FNMSUB D14, D0, D1, D2
      EncFp1Src(true, 0x1e20c000u, 1, 15),         // FABS D15, D1
      EncFp1Src(true, 0x1e214000u, 0, 16),         // FNEG D16, D0
      EncFp1Src(true, 0x1e21c000u, 2, 17),         // FSQRT D17, D2
      // Single arithmetic + cross-precision FCVT
      EncFp2Src(false, 0x1e202800u, 4, 3, 18),     // FADD S18, S3, S4
      0x1e22c000u | (3u << 5) | 19u,               // FCVT D19, S3
      0x1e624000u | (0u << 5) | 20u,               // FCVT S20, D0
      // Int <-> FP conversions + NaN -> 0
      0x9e620000u | (1u << 5) | 21u,               // SCVTF D21, X1
      0x9e630000u | (2u << 5) | 22u,               // UCVTF D22, X2
      0x9e780000u | (0u << 5) | 10u,               // FCVTZS X10, D0
      0x9e790000u | (5u << 5) | 11u,               // FCVTZU X11, D5 (NaN -> 0)
      0x9e780000u | (5u << 5) | 12u,               // FCVTZS X12, D5 (NaN -> 0)
      // FMOV GP <-> FP
      0x9e660000u | (6u << 5) | 13u,               // FMOV X13, D6
      0x9e670000u | (13u << 5) | 23u,              // FMOV D23, X13
      // FCMP + FCSEL
      0x1e602000u | (1u << 16) | (0u << 5),        // FCMP D0, D1
      0x1e600c00u | (1u << 16) | (0xcu << 12) | (0u << 5) | 24u,  // FCSEL D24, D0, D1, GT
      // FCMP unordered (NaN) -> sets NZCV = 0011 (C=1, V=1)
      0x1e602000u | (5u << 16) | (0u << 5),        // FCMP D0, D5
      kArm64Ret,
  };

  RunLockstepBlock(code, init);

  // Also test cached_fpcr != 0 deferred fallback path (must still match interpreter bit-for-bit).
  init.cpu.cached_fpcr = 0x01000000u;  // FZ=1
  RunLockstepBlock(code, init);
}

TEST(LiteTranslatorRv64LockstepTest, Neon128BitAndSaturationQcFlag) {
  std::vector<uint8_t> mem_interp(128, 0);
  for (size_t i = 0; i < mem_interp.size(); ++i) {
    mem_interp[i] = static_cast<uint8_t>(i ^ 0x5a);
  }
  std::vector<uint8_t> mem_jit = mem_interp;

  ThreadState init{};
  PopulateInitialState(&init, 0xabcdef01ULL);
  init.cpu.x[1] = 0x11223344ULL;
  init.cpu.x[30] = 0x80000ULL;

  auto SetI32x4 = [&](int reg, int32_t a, int32_t b, int32_t c, int32_t d) {
    int32_t arr[4] = {a, b, c, d};
    std::memcpy(&init.cpu.v[reg], arr, 16);
  };
  auto SetF32x4 = [&](int reg, float a, float b, float c, float d) {
    float arr[4] = {a, b, c, d};
    std::memcpy(&init.cpu.v[reg], arr, 16);
  };

  SetI32x4(0, 10, 2000000000, -2000000000, 42);
  SetI32x4(1, 32, 1000000000, -1000000000, -5);
  SetI32x4(2, 1, 2, 3, 4);
  SetF32x4(3, 1.5f, -2.0f, 4.25f, 8.0f);
  SetF32x4(4, 0.5f, 3.0f, -1.25f, 2.0f);
  SetF32x4(5, 10.0f, 20.0f, 30.0f, 40.0f);
  // Table indices for TBL in v6.
  uint8_t tbl_idx[16] = {15, 14, 13, 12, 3, 2, 1, 0, 16, 255, 7, 6, 5, 4, 8, 9};
  std::memcpy(&init.cpu.v[6], tbl_idx, 16);

  std::vector<uint32_t> code = {
      // SIMD 128-bit load/store
      0x3dc00000u | (0u << 10) | (20u << 5) | 7u,               // LDR Q7, [X20, #0]
      // Integer ALU: ADD, SUB, MUL, MLA, MLS, SMAX, UMIN
      0x4ea08400u | (1u << 16) | (0u << 5) | 8u,                // ADD V8.4S, V0.4S, V1.4S
      0x6ea08400u | (1u << 16) | (0u << 5) | 9u,                // SUB V9.4S, V0.4S, V1.4S
      0x4ea09c00u | (2u << 16) | (0u << 5) | 10u,               // MUL V10.4S, V0.4S, V2.4S
      0x4ea09400u | (2u << 16) | (1u << 5) | 10u,               // MLA V10.4S, V1.4S, V2.4S
      0x6ea09400u | (2u << 16) | (0u << 5) | 10u,               // MLS V10.4S, V0.4S, V2.4S
      0x4ea06400u | (1u << 16) | (0u << 5) | 11u,               // SMAX V11.4S, V0.4S, V1.4S
      0x6ea06c00u | (1u << 16) | (0u << 5) | 12u,               // UMIN V12.4S, V0.4S, V1.4S
      // Bitwise: AND, ORR, EOR, BSL
      0x4e201c00u | (1u << 16) | (0u << 5) | 13u,               // AND V13.16B, V0.16B, V1.16B
      0x4ea01c00u | (1u << 16) | (0u << 5) | 14u,               // ORR V14.16B, V0.16B, V1.16B
      0x6e201c00u | (1u << 16) | (0u << 5) | 15u,               // EOR V15.16B, V0.16B, V1.16B
      0x6e601c00u | (1u << 16) | (0u << 5) | 15u,               // BSL V15.16B, V0.16B, V1.16B
      // Compares: CMEQ, CMGT
      0x6ea08c00u | (1u << 16) | (0u << 5) | 16u,               // CMEQ V16.4S, V0.4S, V1.4S
      0x4ea03400u | (1u << 16) | (0u << 5) | 17u,               // CMGT V17.4S, V0.4S, V1.4S
      // Saturating arithmetic: SQADD triggers QC bit (bit 27) in emulated_fpsr!
      0x4ea00c00u | (1u << 16) | (0u << 5) | 18u,               // SQADD V18.4S, V0.4S, V1.4S
      0x6ea02c00u | (1u << 16) | (0u << 5) | 19u,               // UQSUB V19.4S, V0.4S, V1.4S
      // FP vector: FADD, FMUL, FMLA
      0x4e20d400u | (4u << 16) | (3u << 5) | 20u,               // FADD V20.4S, V3.4S, V4.4S
      0x6e20dc00u | (4u << 16) | (3u << 5) | 21u,               // FMUL V21.4S, V3.4S, V4.4S
      0x4e20cc00u | (4u << 16) | (3u << 5) | 5u,                // FMLA V5.4S, V3.4S, V4.4S
      // DUP, EXT, TBL
      0x4e040c00u | (1u << 5) | 22u,                            // DUP V22.4S, W1
      0x6e000000u | (1u << 16) | (5u << 11) | (0u << 5) | 23u,  // EXT V23.16B, V0.16B, V1.16B, #5
      0x4e000000u | (6u << 16) | (7u << 5) | 24u,               // TBL V24.16B, {V7.16B}, V6.16B
      // Store result back to memory
      0x3d800000u | (2u << 10) | (20u << 5) | 18u,              // STR Q18, [X20, #32]
      kArm64Ret,
  };

  RunLockstepBlock(code, init, &mem_interp, &mem_jit);
}

TEST(LiteTranslatorRv64LockstepTest, RandomizedScalarFuzzer) {
  uint64_t rng = 0xcafebabe13370001ULL;
  auto next = [&rng]() -> uint64_t {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };

  for (int trial = 0; trial < 32; ++trial) {
    ThreadState init{};
    PopulateInitialState(&init, next());
    init.cpu.x[30] = 0x90000ULL;

    std::vector<uint32_t> code;
    code.reserve(24);
    for (int i = 0; i < 20; ++i) {
      uint64_t r = next();
      bool sf = (r & 1) != 0;
      uint8_t rn = static_cast<uint8_t>((r >> 1) & 15);
      uint8_t rm = static_cast<uint8_t>((r >> 5) & 15);
      uint8_t rd = static_cast<uint8_t>((r >> 9) & 15);
      uint8_t imm6 = static_cast<uint8_t>((r >> 13) & (sf ? 63 : 31));
      switch ((r >> 20) % 7) {
        case 0:
          code.push_back(EncAddSubImm(sf, (r >> 24) & 1, (r >> 25) & 1,
                                      static_cast<uint32_t>((r >> 26) & 0xfff), rn, rd));
          break;
        case 1:
          code.push_back(EncAddSubShiftedReg(sf, (r >> 24) & 1, (r >> 25) & 1,
                                             static_cast<uint8_t>((r >> 26) % 3), rm, imm6, rn,
                                             rd));
          break;
        case 2:
          code.push_back(EncLogicalShiftedReg(sf, static_cast<uint8_t>((r >> 24) & 3),
                                              static_cast<uint8_t>((r >> 26) & 3), (r >> 28) & 1,
                                              rm, imm6, rn, rd));
          break;
        case 3:
          code.push_back(EncAddSubWithCarry(sf, (r >> 24) & 1, (r >> 25) & 1, rm, rn, rd));
          break;
        case 4:
          code.push_back(EncCondSelect(sf, (r >> 24) & 1, rm, static_cast<uint8_t>((r >> 25) % 14),
                                       static_cast<uint8_t>((r >> 29) & 1), rn, rd));
          break;
        case 5:
          code.push_back(EncExtr(sf, rm, imm6, rn, rd));
          break;
        case 6:
          code.push_back(EncMaddSub(sf, (r >> 24) & 1, rm, static_cast<uint8_t>((r >> 25) & 15), rn,
                                    rd));
          break;
      }
    }
    code.push_back(kArm64Ret);
    RunLockstepBlock(code, init);
  }
}

TEST(LiteTranslatorRv64LockstepTest, IcIvauAndIsbSelfModifyingCode) {
  constexpr uint32_t kIcIvauX0 = 0xd50b'7520u;    // ic ivau, x0
  constexpr uint32_t kIcIvauXzr = 0xd50b'753fu;   // ic ivau, xzr
  constexpr uint32_t kIcIallu = 0xd508'751fu;     // ic iallu
  constexpr uint32_t kIsb = 0xd503'3fdfu;         // isb sy
  constexpr uint32_t kDsbIsh = 0xd503'3b9fu;      // dsb ish

  alignas(64) uint32_t target_a[2] = {
      EncAddSubImm(false, false, false, 7, 0, 0),  // add w0, w0, #7
      kArm64Ret,
  };
  alignas(64) uint32_t target_b[2] = {
      EncAddSubImm(false, false, false, 9, 0, 0),  // add w0, w0, #9
      kArm64Ret,
  };

  TranslationCache* cache = TranslationCache::GetInstance();
  auto install_dummy = [&](GuestAddr pc, uint32_t guest_size) {
    cache->InvalidateGuestRange(pc, pc + guest_size);
    GuestCodeEntry* entry = cache->AddAndLockForTranslation(pc, 0);
    ASSERT_NE(entry, nullptr);
    cache->SetTranslatedAndUnlock(
        pc, entry, guest_size, GuestCodeEntry::Kind::kLiteTranslated,
        HostCodePiece{kEntryExitGeneratedCode, 4});
    ASSERT_NE(cache->GetHostCodePtr(pc)->load(), kEntryNotTranslated);
  };

  const GuestAddr pc_a = ToGuestAddr(target_a);
  const GuestAddr pc_b = ToGuestAddr(target_b);
  ASSERT_NE(pc_a & ~GuestAddr{63}, pc_b & ~GuestAddr{63});

  // 1) IC IVAU, X0 invalidates only target_a's 64-byte line and terminates region at pc + 4.
  {
    install_dummy(pc_a, sizeof(target_a));
    install_dummy(pc_b, sizeof(target_b));

    alignas(16) uint32_t flush_seq[] = {
        kIcIvauXzr,  // must be ignored (no-op, does not end region)
        kIcIvauX0,   // invalidates [line, line+64) and exits region
        kArm64Nop,   // must NOT be included in the same translated region
    };
    GuestAddr start_pc = ToGuestAddr(flush_seq);
    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(start_pc, &mc, params);
    ASSERT_TRUE(ok);
    EXPECT_EQ(stop_pc, start_pc + 8);  // stopped right after kIcIvauX0

    HostCodeAddr host_code = GetDefaultCodePoolInstance()->Add(&mc);
    ASSERT_NE(host_code, kNullHostCodeAddr);

    ThreadState state{};
    state.cpu.x[0] = pc_a + 4;  // unaligned address inside target_a's 64-byte line
    state.cpu.insn_addr = start_pc;
    berberis_RunGeneratedCode(&state, AsHostCode(host_code));

    EXPECT_EQ(state.cpu.insn_addr, start_pc + 8);
    EXPECT_EQ(cache->GetHostCodePtr(pc_a)->load(), kEntryNotTranslated);
    EXPECT_NE(cache->GetHostCodePtr(pc_b)->load(), kEntryNotTranslated);
  }

  // 2) IC IALLU invalidates all cached entries and exits region at pc + 4.
  {
    install_dummy(pc_a, sizeof(target_a));
    install_dummy(pc_b, sizeof(target_b));

    alignas(16) uint32_t iallu_seq[] = {kIcIallu, kArm64Nop};
    GuestAddr start_pc = ToGuestAddr(iallu_seq);
    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(start_pc, &mc, params);
    ASSERT_TRUE(ok);
    EXPECT_EQ(stop_pc, start_pc + 4);

    HostCodeAddr host_code = GetDefaultCodePoolInstance()->Add(&mc);
    ASSERT_NE(host_code, kNullHostCodeAddr);

    ThreadState state{};
    state.cpu.insn_addr = start_pc;
    berberis_RunGeneratedCode(&state, AsHostCode(host_code));

    EXPECT_EQ(state.cpu.insn_addr, start_pc + 4);
    EXPECT_EQ(cache->GetHostCodePtr(pc_a)->load(), kEntryNotTranslated);
    EXPECT_EQ(cache->GetHostCodePtr(pc_b)->load(), kEntryNotTranslated);
  }

  // 3) ISB terminates region cleanly at pc + 4 and preserves live NZCV flags across the barrier.
  {
    alignas(16) uint32_t isb_seq[] = {
        EncAddSubImm(true, true, true, 1, 0, 1),  // subs x1, x0, #1 (sets Z=1 when x0==1)
        kDsbIsh,
        kIsb,
        EncAddSubImm(true, true, true, 2, 0, 2),  // subs x2, x0, #2 (must NOT kill earlier flags!)
    };
    GuestAddr start_pc = ToGuestAddr(isb_seq);
    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(start_pc, &mc, params);
    ASSERT_TRUE(ok);
    EXPECT_EQ(stop_pc, start_pc + 12);  // terminated right after kIsb

    HostCodeAddr host_code = GetDefaultCodePoolInstance()->Add(&mc);
    ASSERT_NE(host_code, kNullHostCodeAddr);

    ThreadState state{};
    state.cpu.x[0] = 1;
    state.cpu.insn_addr = start_pc;
    berberis_RunGeneratedCode(&state, AsHostCode(host_code));

    EXPECT_EQ(state.cpu.insn_addr, start_pc + 12);
    EXPECT_EQ(state.cpu.x[1], 0u);
    EXPECT_NE(state.cpu.flags & kFlagZMask, 0u);  // Z flag preserved across ISB
  }

  cache->InvalidateGuestRange(pc_a, pc_a + sizeof(target_a));
  cache->InvalidateGuestRange(pc_b, pc_b + sizeof(target_b));
}

#endif  // defined(__riscv) && (__riscv_xlen == 64)

}  // namespace

}  // namespace berberis
