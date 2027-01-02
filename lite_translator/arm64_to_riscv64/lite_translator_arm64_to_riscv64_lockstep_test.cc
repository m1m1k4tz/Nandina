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

#include <sys/mman.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/indirect_branch_pic.h"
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
      RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);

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
      RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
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
    RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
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

constexpr uint32_t EncMrsNzcv(uint8_t rt) {
  return 0xd53b'4200u | (rt & 0x1fu);
}

constexpr uint32_t EncMsrNzcv(uint8_t rt) {
  return 0xd51b'4200u | (rt & 0x1fu);
}

constexpr uint32_t EncCondCmpImm(bool sf, bool op, uint8_t imm5, uint8_t cond, uint8_t rn,
                                 uint8_t nzcv) {
  return (uint32_t{sf} << 31) | (uint32_t{op} << 30) | (0b111010010u << 21) |
         (uint32_t{imm5 & 0x1fu} << 16) | (uint32_t{cond & 0xfu} << 12) | (1u << 11) |
         (uint32_t{rn} << 5) | (nzcv & 0xfu);
}

// Helper: check if emitted RV64 MachineCode contains a Zicond czero.{eqz,nez} instruction.
bool MachineCodeContainsZicond(const MachineCode& mc) {
  const uint8_t* bytes = mc.AddrAs<const uint8_t>(0);
  size_t size = mc.install_size();
  for (size_t off = 0; off + 4 <= size; off += 4) {
    uint32_t insn = 0;
    std::memcpy(&insn, bytes + off, sizeof(insn));
    // czero.eqz: funct7=0000111, funct3=101, opcode=0110011
    // czero.nez: funct7=0000111, funct3=111, opcode=0110011
    uint32_t opcode = insn & 0x7fu;
    uint32_t funct3 = (insn >> 12) & 0x7u;
    uint32_t funct7 = (insn >> 25) & 0x7fu;
    if (opcode == 0x33u && funct7 == 0x07u && (funct3 == 0x5u || funct3 == 0x7u)) {
      return true;
    }
  }
  return false;
}

// Helper: check if emitted RV64 MachineCode stores to ThreadState::cpu.flags (`sh rs, off(fp)`).
bool MachineCodeStoresCpuFlags(const MachineCode& mc) {
  const uint8_t* bytes = mc.AddrAs<const uint8_t>(0);
  size_t size = mc.install_size();
  const int32_t flags_off = static_cast<int32_t>(offsetof(ThreadState, cpu.flags));
  for (size_t off = 0; off + 4 <= size; off += 4) {
    uint32_t insn = 0;
    std::memcpy(&insn, bytes + off, sizeof(insn));
    uint32_t opcode = insn & 0x7fu;
    uint32_t funct3 = (insn >> 12) & 0x7u;
    uint32_t rs1 = (insn >> 15) & 0x1fu;
    if (opcode == 0x23u && funct3 == 0x1u && rs1 == 8u) {  // sh *, imm(fp/s0)
      int32_t imm = static_cast<int32_t>(((insn >> 7) & 0x1fu) | (((insn >> 25) & 0x7fu) << 5));
      if (imm & 0x800) {
        imm |= ~0xfff;
      }
      if (imm == flags_off) {
        return true;
      }
    }
  }
  return false;
}

TEST(LiteTranslatorRv64LockstepTest, LazyNzcvSignedOverflowAndAllConditions) {
  const uint64_t kPairs[][2] = {
      {0x8000'0000'0000'0000ULL, 1ULL},                    // 64-bit signed sub underflow (V=1, C=1, N=0)
      {0x7fff'ffff'ffff'ffffULL, 0xffff'ffff'ffff'ffffULL},  // 64-bit signed sub overflow (V=1, C=0, N=1)
      {0x7fff'ffff'ffff'ffffULL, 1ULL},                    // 64-bit signed add overflow (V=1, N=1)
      {0x8000'0000ULL, 1ULL},                              // 32-bit signed sub underflow (V=1)
      {0x7fff'ffffULL, 1ULL},                              // 32-bit signed add overflow (V=1)
      {0ULL, 0ULL},                                        // Z=1
      {0ULL, 1ULL},                                        // N=1, C=0 on sub
      {5ULL, 5ULL},                                        // Z=1, C=1 on sub
      {0xffff'ffff'ffff'ffffULL, 1ULL},                    // C=1, Z=1 on add
      {0x0000'0000'8000'0000ULL, 0x0000'0000'8000'0000ULL},  // 32-bit add carry+overflow+zero
  };

  for (bool is_64 : {true, false}) {
    for (const auto& pair : kPairs) {
      ThreadState init{};
      PopulateInitialState(&init, pair[0] ^ (pair[1] << 3) ^ (is_64 ? 1u : 2u));
      init.cpu.x[0] = pair[0];
      init.cpu.x[1] = pair[1];
      init.cpu.x[2] = 0x1111'2222'3333'4444ULL;
      init.cpu.x[3] = 0x5555'6666'7777'8888ULL;

      // Test all 14 non-trivial ARM64 conditions for SUBS (CMP), ADDS (CMN), and ANDS (TST)
      // with intervening non-flag ALU instructions so lazy flags live across instructions.
      for (uint8_t cond = 0; cond < 14; ++cond) {
        // 1) SUBS + intervening ADD + CSEL/CSINC/CSINV/CSNEG + B.cond
        std::vector<uint32_t> sub_code = {
            EncAddSubShiftedReg(is_64, true, true, 0, 1, 0, 0, 4),   // subs x4/w4, x0, x1
            EncAddSubImm(true, false, false, 7, 2, 5),               // add x5, x2, #7 (preserves lazy flags)
            EncCondSelect(is_64, false, 3, cond, 0, 2, 6),           // csel x6, x2, x3, cond
            EncCondSelect(is_64, false, 3, cond, 1, 2, 7),           // csinc x7, x2, x3, cond
            EncCondSelect(is_64, true, 3, cond, 0, 2, 8),            // csinv x8, x2, x3, cond
            EncCondSelect(is_64, true, 3, cond, 1, 2, 9),            // csneg x9, x2, x3, cond
            EncBranchCond(cond, 2),                                  // b.cond +8 (skip next insn)
            EncAddSubImm(true, false, false, 1, 5, 5),               // fallthrough: add x5, x5, #1
            kArm64Ret,
        };
        RunLockstepBlock(sub_code, init);

        // 2) ADDS + intervening ADD + CSEL + B.cond
        std::vector<uint32_t> add_code = {
            EncAddSubShiftedReg(is_64, false, true, 0, 1, 0, 0, 4),  // adds x4/w4, x0, x1
            EncAddSubImm(true, false, false, 3, 2, 5),               // add x5, x2, #3
            EncCondSelect(is_64, false, 3, cond, 0, 2, 6),           // csel
            EncBranchCond(cond, 2),                                  // b.cond +8
            EncAddSubImm(true, false, false, 9, 5, 5),
            kArm64Ret,
        };
        RunLockstepBlock(add_code, init);

        // 3) ANDS (TST) + intervening ADD + CSEL + B.cond
        std::vector<uint32_t> logic_code = {
            EncLogicalShiftedReg(is_64, 3, 0, false, 1, 0, 0, 31),   // tst x0/w0, x1/w1
            EncAddSubImm(true, false, false, 5, 2, 5),               // add x5, x2, #5
            EncCondSelect(is_64, false, 3, cond, 1, 2, 6),           // csinc
            EncBranchCond(cond, 2),                                  // b.cond +8
            EncAddSubImm(true, false, false, 11, 5, 5),
            kArm64Ret,
        };
        RunLockstepBlock(logic_code, init);
      }
    }
  }
}

TEST(LiteTranslatorRv64LockstepTest, LazyNzcvInvertedSubCarrySbcAndAdc) {
  const uint64_t kCases[][4] = {
      // {a_lo, b_lo, a_hi, b_hi}
      {0ULL, 1ULL, 5ULL, 2ULL},                             // borrow (C=0) -> a_hi - b_hi - 1 = 2
      {5ULL, 5ULL, 10ULL, 3ULL},                            // no borrow (C=1) -> a_hi - b_hi = 7
      {10ULL, 3ULL, 0ULL, 1ULL},                            // no borrow on lo, borrow on hi
      {0xffff'ffff'ffff'ffffULL, 1ULL, 0x8000'0000'0000'0000ULL, 1ULL},
      {0x8000'0000'0000'0000ULL, 0x8000'0000'0000'0001ULL, 0ULL, 0ULL},
  };

  for (bool is_64 : {true, false}) {
    for (const auto& c : kCases) {
      ThreadState init{};
      PopulateInitialState(&init, c[0] ^ c[1] ^ c[2] ^ (is_64 ? 0x10ULL : 0x20ULL));
      init.cpu.x[0] = c[0];
      init.cpu.x[1] = c[1];
      init.cpu.x[2] = c[2];
      init.cpu.x[3] = c[3];

      // Multi-word SUBS -> intervening ALU -> SBCS -> MRS NZCV
      std::vector<uint32_t> sub_chain = {
          EncAddSubShiftedReg(is_64, true, true, 0, 1, 0, 0, 4),   // subs x4, x0, x1 (lazy)
          EncAddSubImm(true, false, false, 13, 4, 10),             // add x10, x4, #13
          EncAddSubWithCarry(is_64, true, true, 3, 2, 5),          // sbcs x5, x2, x3 (materializes C!)
          EncMrsNzcv(6),                                           // mrs x6, nzcv
          kArm64Ret,
      };
      RunLockstepBlock(sub_chain, init);

      // Multi-word ADDS -> intervening ALU -> ADCS -> MRS NZCV
      std::vector<uint32_t> add_chain = {
          EncAddSubShiftedReg(is_64, false, true, 0, 1, 0, 0, 4),  // adds x4, x0, x1 (lazy)
          EncAddSubImm(true, false, false, 17, 4, 10),             // add x10, x4, #17
          EncAddSubWithCarry(is_64, false, true, 3, 2, 5),         // adcs x5, x2, x3
          EncMrsNzcv(6),                                           // mrs x6, nzcv
          kArm64Ret,
      };
      RunLockstepBlock(add_chain, init);
    }
  }
}

TEST(LiteTranslatorRv64LockstepTest, LazyNzcvCcmpAndMrsNzcv) {
  ThreadState init{};
  PopulateInitialState(&init, 0xfeedfaceULL);
  init.cpu.x[0] = 0x8000'0000'0000'0000ULL;
  init.cpu.x[1] = 1ULL;
  init.cpu.x[2] = 42ULL;
  init.cpu.x[3] = 42ULL;
  init.cpu.x[4] = 0x7fff'ffffULL;
  init.cpu.x[5] = 1ULL;

  // 1) Lazy SUBS -> MRS NZCV -> CCMP (cond true) -> MRS NZCV -> CCMP (cond false, imm nzcv=0b1010) -> MRS NZCV
  std::vector<uint32_t> code = {
      EncAddSubShiftedReg(true, true, true, 0, 1, 0, 0, 10),  // subs x10, x0, x1 (V=1, C=1)
      EncMrsNzcv(11),                                         // mrs x11, nzcv (materializes lazy!)
      EncCondCmpReg(true, false, 3, 6 /*VS*/, 2, 0b0101),     // ccmp x2, x3, #5, vs (true -> cmp 42,42 -> Z=1,C=1)
      EncMrsNzcv(12),                                         // mrs x12, nzcv
      EncCondCmpImm(true, true, 5, 1 /*NE*/, 2, 0b1010),      // ccmn x2, #5, #10, ne (false -> nzcv=0b1010)
      EncMrsNzcv(13),                                         // mrs x13, nzcv
      EncMsrNzcv(11),                                         // msr nzcv, x11
      EncMrsNzcv(14),                                         // mrs x14, nzcv
      kArm64Ret,
  };
  RunLockstepBlock(code, init);

  // 2) Lazy ADDS (32-bit overflow) -> CCMP directly without intermediate MRS!
  std::vector<uint32_t> code2 = {
      EncAddSubShiftedReg(false, false, true, 0, 5, 0, 4, 10),  // adds w10, w4, w5 (32-bit V=1, N=1)
      EncCondCmpReg(true, false, 3, 11 /*LT*/, 2, 0b0011),      // ccmp x2, x3, #3, lt (N==V -> false -> #3!)
      EncMrsNzcv(11),
      EncAddSubShiftedReg(false, false, true, 0, 5, 0, 4, 12),  // adds w12, w4, w5 (32-bit V=1, N=1)
      EncCondCmpReg(true, false, 3, 10 /*GE*/, 2, 0b0011),      // ccmp x2, x3, #3, ge (N==V -> true -> Z=1,C=1)
      EncMrsNzcv(13),
      kArm64Ret,
  };
  RunLockstepBlock(code2, init);
}

TEST(LiteTranslatorRv64LockstepTest, DirectSelectFusionZicondAndFallback) {
  InitBerberis();

  // CMP + CSEL/CSINC/CSINV/CSNEG followed by SUBS that kills earlier CMP flags!
  // Neither path should pack cpu.flags for the first CMP.
  std::vector<uint32_t> code = {
      EncAddSubShiftedReg(true, true, true, 0, 1, 0, 0, 31),  // cmp x0, x1 (lazy; killed by subs below)
      EncCondSelect(true, false, 3, 11 /*LT*/, 0, 2, 6),      // csel x6, x2, x3, lt
      EncCondSelect(true, false, 3, 11 /*LT*/, 1, 2, 7),      // csinc x7, x2, x3, lt
      EncCondSelect(true, true, 3, 11 /*LT*/, 0, 2, 8),       // csinv x8, x2, x3, lt
      EncCondSelect(true, true, 3, 11 /*LT*/, 1, 2, 9),       // csneg x9, x2, x3, lt
      EncAddSubImm(true, true, true, 1, 0, 10),               // subs x10, x0, #1 (kills earlier cmp)
      kArm64Ret,
  };

  ThreadState init{};
  PopulateInitialState(&init, 0x12345678ULL);
  init.cpu.x[0] = 10;
  init.cpu.x[1] = 20;

  // 1) Zicond disabled (baseline RV64GC fallback): no czero instructions emitted, lockstep passes.
  {
    auto caps = device_arch_info::GetRiscv64Capabilities();
    caps.has_zicond = false;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps);

    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc, params);
    ASSERT_TRUE(ok);
    EXPECT_FALSE(MachineCodeContainsZicond(mc));

    RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
    init.cpu.x[0] = 30;
    RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
  }

  // 2) Zicond enabled: verify czero.{eqz,nez} codegen; execute lockstep if host CPU supports Zicond.
  {
    const bool host_has_zicond = device_arch_info::ProbeRiscv64HardwareCapabilities().has_zicond;
    auto caps = device_arch_info::GetRiscv64Capabilities();
    caps.has_zicond = true;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps);

    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc, params);
    ASSERT_TRUE(ok);
    EXPECT_TRUE(MachineCodeContainsZicond(mc));

    if (host_has_zicond) {
      RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
      init.cpu.x[0] = 5;
      RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
    }
  }
}

TEST(LiteTranslatorRv64LockstepTest, StrictVsAggressiveCrossExitFlagElision) {
  InitBerberis();

  // Case A: CMP x0, x1; RET
  // Strict mode preserves cpu.flags at RET; Aggressive mode elides cpu.flags store completely!
  std::vector<uint32_t> ret_code = {
      EncAddSubShiftedReg(true, true, true, 0, 1, 0, 0, 31),  // cmp x0, x1
      kArm64Ret,
  };
  {
    MachineCode mc_strict;
    LiteTranslateParams p_strict;
    p_strict.allow_dispatch = false;
    p_strict.flag_liveness_mode = FlagLivenessMode::kStrict;
    auto [ok_s, stop_s] = TryLiteTranslateRegion(ToGuestAddr(ret_code.data()), &mc_strict, p_strict);
    ASSERT_TRUE(ok_s);
    EXPECT_TRUE(MachineCodeStoresCpuFlags(mc_strict));

    MachineCode mc_aggr;
    LiteTranslateParams p_aggr;
    p_aggr.allow_dispatch = false;
    p_aggr.flag_liveness_mode = FlagLivenessMode::kAggressive;
    auto [ok_a, stop_a] = TryLiteTranslateRegion(ToGuestAddr(ret_code.data()), &mc_aggr, p_aggr);
    ASSERT_TRUE(ok_a);
    EXPECT_FALSE(MachineCodeStoresCpuFlags(mc_aggr));
    EXPECT_LT(mc_aggr.install_size(), mc_strict.install_size());
  }

  // Case B: CMP x0, x1; B.lt +8; SUBS x2, x2, #1; RET; SUBS x3, x3, #1; RET
  // Both fallthrough and taken paths overwrite all 4 NZCV bits before any read!
  std::vector<uint32_t> bcond_code = {
      EncAddSubShiftedReg(true, true, true, 0, 1, 0, 0, 31),  // cmp x0, x1
      EncBranchCond(11 /*LT*/, 3),                            // b.lt -> index 4
      EncAddSubImm(true, true, true, 1, 2, 2),                // fallthrough: subs x2, x2, #1
      kArm64Ret,
      EncAddSubImm(true, true, true, 1, 3, 3),                // taken: subs x3, x3, #1
      kArm64Ret,
  };
  {
    MachineCode mc_strict;
    LiteTranslateParams p_strict;
    p_strict.allow_dispatch = false;
    p_strict.flag_liveness_mode = FlagLivenessMode::kStrict;
    auto [ok_s, stop_s] =
        TryLiteTranslateRegion(ToGuestAddr(bcond_code.data()), &mc_strict, p_strict);
    ASSERT_TRUE(ok_s);
    EXPECT_TRUE(MachineCodeStoresCpuFlags(mc_strict));

    MachineCode mc_aggr;
    LiteTranslateParams p_aggr;
    p_aggr.allow_dispatch = false;
    p_aggr.flag_liveness_mode = FlagLivenessMode::kAggressive;
    auto [ok_a, stop_a] =
        TryLiteTranslateRegion(ToGuestAddr(bcond_code.data()), &mc_aggr, p_aggr);
    ASSERT_TRUE(ok_a);
    EXPECT_FALSE(MachineCodeStoresCpuFlags(mc_aggr));

    // Execute both strict and aggressive translated first blocks and verify branch target matches!
    for (int64_t x0 : {-5, 5}) {
      ThreadState st_s{};
      st_s.cpu.x[0] = static_cast<uint64_t>(x0);
      st_s.cpu.x[1] = 0;
      st_s.cpu.insn_addr = ToGuestAddr(bcond_code.data());
      berberis_RunGeneratedCode(&st_s, AsHostCode(GetDefaultCodePoolInstance()->Add(&mc_strict)));

      ThreadState st_a{};
      st_a.cpu.x[0] = static_cast<uint64_t>(x0);
      st_a.cpu.x[1] = 0;
      st_a.cpu.insn_addr = ToGuestAddr(bcond_code.data());
      berberis_RunGeneratedCode(&st_a, AsHostCode(GetDefaultCodePoolInstance()->Add(&mc_aggr)));

      EXPECT_EQ(st_a.cpu.insn_addr, st_s.cpu.insn_addr);
    }
  }
}

TEST(LiteTranslatorRv64LockstepTest, LazyNzcvTrapReconstructionMatchesInterpreter) {
  InitBerberis();

  // 1) Verify ReconstructFlagsFromRv64LazyState matches Tier-0 interpreter for all 6 ops.
  const uint64_t kVals[] = {
      0ULL, 1ULL, 0x7fff'ffffULL, 0x8000'0000ULL, 0xffff'ffffULL,
      0x7fff'ffff'ffff'ffffULL, 0x8000'0000'0000'0000ULL, 0xffff'ffff'ffff'ffffULL,
  };
  for (uint64_t a : kVals) {
    for (uint64_t b : kVals) {
      for (bool is_64 : {true, false}) {
        // SUBS
        {
          uint32_t insn = EncAddSubShiftedReg(is_64, true, true, 0, 1, 0, 0, 2);
          ThreadState st{};
          st.cpu.x[0] = a;
          st.cpu.x[1] = b;
          st.cpu.insn_addr = ToGuestAddr(&insn);
          InterpretInsn(&st);
          uint16_t reconstructed = ReconstructFlagsFromRv64LazyState(
              is_64 ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32, a, b);
          EXPECT_EQ(reconstructed, st.cpu.flags);
        }
        // ADDS
        {
          uint32_t insn = EncAddSubShiftedReg(is_64, false, true, 0, 1, 0, 0, 2);
          ThreadState st{};
          st.cpu.x[0] = a;
          st.cpu.x[1] = b;
          st.cpu.insn_addr = ToGuestAddr(&insn);
          InterpretInsn(&st);
          uint16_t reconstructed = ReconstructFlagsFromRv64LazyState(
              is_64 ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32, a, b);
          EXPECT_EQ(reconstructed, st.cpu.flags);
        }
        // ANDS
        {
          uint32_t insn = EncLogicalShiftedReg(is_64, 3, 0, false, 1, 0, 0, 2);
          ThreadState st{};
          st.cpu.x[0] = a;
          st.cpu.x[1] = b;
          st.cpu.insn_addr = ToGuestAddr(&insn);
          InterpretInsn(&st);
          uint64_t res = is_64 ? (a & b) : ((a & b) & 0xffff'ffffULL);
          uint16_t reconstructed = ReconstructFlagsFromRv64LazyState(
              is_64 ? Rv64LazyFlagOp::kLogic64 : Rv64LazyFlagOp::kLogic32, res, 0);
          EXPECT_EQ(reconstructed, st.cpu.flags);
        }
      }
    }
  }

  // 2) Verify that a recovery stub after a live lazy SUBS has a recovery map entry
  // and stores reconstructed cpu.flags in its recovery code path.
  std::vector<uint32_t> trap_code = {
      EncAddSubShiftedReg(true, true, true, 0, 1, 0, 0, 2),  // subs x2, x0, x1 (lazy)
      EncLdrStrUoff(3, 1, 0, 3, 4),                          // ldr x4, [x3] (can fault!)
      EncCondSelect(true, false, 1, 11 /*LT*/, 0, 0, 5),     // csel x5, x0, x1, lt
      kArm64Ret,
  };
  MachineCode mc;
  LiteTranslateParams params;
  params.allow_dispatch = false;
  auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(trap_code.data()), &mc, params);
  ASSERT_TRUE(ok);
  EXPECT_TRUE(MachineCodeStoresCpuFlags(mc));
  RecoveryMap recovery_map;
  std::vector<uint8_t> installed(mc.install_size());
  mc.InstallUnsafe(installed.data(), &recovery_map);
  EXPECT_FALSE(recovery_map.empty());
}

// ============================================================================
// PR 2/4 Tests: BigBlock Trace Merging, Shadow BL/RET, Zicfilp lpad, 2-Entry PIC
// ============================================================================

constexpr uint32_t EncBranch(bool link, int32_t insn_offset) {
  return (link ? 0x9400'0000u : 0x1400'0000u) | (static_cast<uint32_t>(insn_offset) & 0x03ff'ffffu);
}

constexpr uint32_t EncBr(uint8_t rn) {
  return 0xd61f'0000u | (static_cast<uint32_t>(rn) << 5);
}

constexpr uint32_t EncBlr(uint8_t rn) {
  return 0xd63f'0000u | (static_cast<uint32_t>(rn) << 5);
}

constexpr uint32_t EncStpPre64(uint8_t rt1, uint8_t rt2, uint8_t rn, int32_t imm7_scaled8) {
  uint32_t imm7 = static_cast<uint32_t>(imm7_scaled8 / 8) & 0x7fu;
  return 0xa980'0000u | (imm7 << 15) | (static_cast<uint32_t>(rt2) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt1;
}

constexpr uint32_t EncLdpPost64(uint8_t rt1, uint8_t rt2, uint8_t rn, int32_t imm7_scaled8) {
  uint32_t imm7 = static_cast<uint32_t>(imm7_scaled8 / 8) & 0x7fu;
  return 0xa8c0'0000u | (imm7 << 15) | (static_cast<uint32_t>(rt2) << 10) |
         (static_cast<uint32_t>(rn) << 5) | rt1;
}

constexpr uint32_t EncLdrRegLsl3(uint8_t rt, uint8_t rn, uint8_t rm) {
  // LDR Xt, [Xn, Xm, LSL #3]
  return 0xf860'7800u | (static_cast<uint32_t>(rm) << 16) | (static_cast<uint32_t>(rn) << 5) | rt;
}

TEST(LiteTranslatorRv64LockstepTest, BigBlockTraceMergingPreservesRegsAndLazyFlags) {
  InitBerberis();

  // Multi-block trace:
  //   0: CMP X0, X1                (sets lazy NZCV)
  //   1: B.EQ +4 (idx 5)           (conditional branch; fallthrough merged!)
  //   2: ADD X2, X0, #10           (uses cached X0)
  //   3: B +2 (idx 5 -> skip idx 4)(forward unconditional B; merged inline!)
  //   4: ADD X2, X2, #999          (skipped by B)
  //   5: CSEL X3, X2, X1, GT       (consumes lazy NZCV from idx 0 across BOTH merges!)
  //   6: RET
  alignas(4096) const std::array<uint32_t, 7> code = {
      EncAddSubShiftedReg(true, true, true, 0, 1, 0, 0, 31),   // 0: cmp x0, x1
      EncBranchCond(0 /*EQ*/, 4),                               // 1: b.eq -> idx 5
      EncAddSubImm(true, false, false, 10, 0, 2),               // 2: add x2, x0, #10
      EncBranch(/*link=*/false, 2),                             // 3: b -> idx 5
      EncAddSubImm(true, false, false, 999, 2, 2),              // 4: add x2, x2, #999 (dead)
      EncCondSelect(true, false, 1, 12 /*GT*/, 0, 2, 3),        // 5: csel x3, x2, x1, gt
      kArm64Ret,                                                // 6: ret
  };

  // Verify BigBlock merges across both B.EQ fallthrough and forward B into a single region.
  {
    MachineCode mc_merged;
    LiteTranslateParams p_merged;
    p_merged.allow_dispatch = false;
    p_merged.enable_trace_merging = true;
    auto [ok_m, stop_m] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc_merged, p_merged);
    ASSERT_TRUE(ok_m);
    EXPECT_EQ(stop_m, ToGuestAddr(code.data() + code.size()));

    // With configurable cap max_trace_insns = 2, stops after idx 1 (B.EQ).
    MachineCode mc_capped;
    LiteTranslateParams p_capped;
    p_capped.allow_dispatch = false;
    p_capped.enable_trace_merging = true;
    p_capped.max_trace_insns = 2;
    auto [ok_c, stop_c] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc_capped, p_capped);
    ASSERT_TRUE(ok_c);
    EXPECT_EQ(stop_c, ToGuestAddr(code.data() + 2));
  }

  // Execute lockstep against Tier-0 interpreter for GT (fallthrough), LT (fallthrough), EQ (taken).
  for (auto [x0, x1] : std::array<std::pair<int64_t, int64_t>, 3>{{{15, 5}, {3, 9}, {7, 7}}}) {
    ThreadState init{};
    PopulateInitialState(&init, 0x2468ULL ^ static_cast<uint64_t>(x0));
    init.cpu.x[0] = static_cast<uint64_t>(x0);
    init.cpu.x[1] = static_cast<uint64_t>(x1);
    init.cpu.x[2] = 0x55;
    init.cpu.x[30] = 0x90000ULL;
    RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
  }
}

TEST(LiteTranslatorRv64LockstepTest, ZicfilpLpadGatedByCapabilities) {
  InitBerberis();

  std::vector<uint32_t> code = {
      EncAddSubImm(true, false, false, 7, 0, 0),  // add x0, x0, #7
      kArm64Ret,
  };

  // Disabled: first instruction must NOT be lpad 0 (0x00000017).
  {
    auto caps = device_arch_info::GetRiscv64Capabilities();
    caps.has_zicfilp = false;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps);

    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc, params);
    ASSERT_TRUE(ok);
    uint32_t first_insn = 0;
    std::memcpy(&first_insn, mc.code_data(), sizeof(first_insn));
    EXPECT_NE(first_insn, 0x0000'0017u);
  }

  // Enabled: first instruction MUST be lpad 0 (0x00000017) and execute cleanly.
  {
    auto caps = device_arch_info::GetRiscv64Capabilities();
    caps.has_zicfilp = true;
    device_arch_info::ScopedRiscv64CapabilitiesOverride guard(caps);

    MachineCode mc;
    LiteTranslateParams params;
    params.allow_dispatch = false;
    auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc, params);
    ASSERT_TRUE(ok);
    uint32_t first_insn = 0;
    std::memcpy(&first_insn, mc.code_data(), sizeof(first_insn));
    EXPECT_EQ(first_insn, 0x0000'0017u);

    ThreadState init{};
    init.cpu.x[0] = 35;
    init.cpu.x[30] = 0x80000ULL;
    RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
  }
}

TEST(LiteTranslatorRv64LockstepTest, ShadowBlRetRecursiveAndLongjmpUnwind) {
  InitBerberis();

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  GuestAddr base = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(base, 4096);

  // Part 1: Recursive sum_rec(n) = (n == 0) ? 0 : n + sum_rec(n - 1)
  // Part 2: longjmp-style unwind (outer -> BL mid -> BL inner -> unwinds past mid, RET to outer!)
  const uint32_t kProg[] = {
      // sum_rec (idx 0..7)
      EncCbz(true, false, 7, 0),
      EncStpPre64(19, 30, 31, -16),
      EncAddSubImm(true, false, false, 0, 0, 19),
      EncAddSubImm(true, true, false, 1, 0, 0),
      EncBranch(/*link=*/true, -4),
      EncAddSubShiftedReg(true, false, false, 0, 19, 0, 0, 0),
      EncLdpPost64(19, 30, 31, 16),
      kArm64Ret,
      // outer (idx 8..11)
      EncStpPre64(29, 30, 31, -16),
      EncBranch(/*link=*/true, 3),
      EncLdpPost64(29, 30, 31, 16),
      kArm64Ret,
      // mid (idx 12..16)
      EncStpPre64(29, 30, 31, -16),
      EncBranch(/*link=*/true, 4),
      EncMoveWide(true, 2, 0, 0x0bad, 0),
      EncLdpPost64(29, 30, 31, 16),
      kArm64Ret,
      // inner (idx 17..20)
      EncAddSubImm(true, false, false, 16, 31, 31),
      EncLdpPost64(29, 30, 31, 16),
      EncMoveWide(true, 2, 0, 0x1337, 0),
      kArm64Ret,
  };
  std::memcpy(page, kProg, sizeof(kProg));

  auto sum_rec = WrapGuestFunction(GuestType<uint64_t (*)(uint64_t)>(base), "sum_rec");
  ASSERT_NE(sum_rec, nullptr);
  // Depth 10 (fits in 16-entry shadow return stack).
  EXPECT_EQ(sum_rec(10), 55u);
  // Warm run (all return sites already translated -> direct native shadow RET hits).
  EXPECT_EQ(sum_rec(12), 78u);
  // Depth 24 (> 16-entry shadow stack -> exercises circular wrap-around + mismatch fallback).
  EXPECT_EQ(sum_rec(24), 300u);

  // longjmp-style stack unwind: inner's RET mismatches mid's expected_guest_lr and
  // must cleanly fall back to TranslationCache to return 0x1337 to outer's caller.
  auto outer_longjmp =
      WrapGuestFunction(GuestType<uint64_t (*)()>(base + 8 * 4), "outer_longjmp");
  ASSERT_NE(outer_longjmp, nullptr);
  EXPECT_EQ(outer_longjmp(), 0x1337u);
  EXPECT_EQ(outer_longjmp(), 0x1337u);
  EXPECT_EQ(sum_rec(10), 55u);

  InvalidateGuestRange(base, base + 4096);
  munmap(page, 4096);
}

TEST(LiteTranslatorRv64LockstepTest, IndirectPicMonomorphicAndBimorphicBlrLoops) {
  InitBerberis();
  struct ScopedJitThreshold {
    ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
    ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
  } jit_threshold_guard;

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  GuestAddr base = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(base, 4096);

  const uint32_t kProg[] = {
      // vfunc_a (idx 0..1): ADD X0, X0, #3 ; RET
      EncAddSubImm(true, false, false, 3, 0, 0),
      kArm64Ret,
      // vfunc_b (idx 2..3): ADD X0, X0, #7 ; RET
      EncAddSubImm(true, false, false, 7, 0, 0),
      kArm64Ret,
      // driver(n=x0, fn0=x1, fn1=x2, mode=x3) (idx 4..23)
      EncStpPre64(19, 30, 31, -16),
      EncStpPre64(20, 21, 31, -16),
      EncStpPre64(22, 23, 31, -16),
      EncAddSubImm(true, false, false, 0, 0, 19),
      EncAddSubImm(true, false, false, 0, 1, 20),
      EncAddSubImm(true, false, false, 0, 2, 21),
      EncAddSubImm(true, false, false, 0, 3, 22),
      EncMoveWide(true, 2, 0, 0, 0),
      EncCbz(true, false, 8, 19),
      EncLogicalShiftedReg(true, 0, 0, false, 22, 0, 19, 23),
      EncAddSubImm(true, true, true, 0, 23, 31),
      EncCondSelect(true, false, 21, 0 /*EQ*/, 0, 20, 9),
      EncBlr(9),  // idx 16
      EncAddSubImm(true, true, false, 1, 19, 19),
      EncBranch(/*link=*/false, -6),
      kArm64Nop,
      EncLdpPost64(22, 23, 31, 16),
      EncLdpPost64(20, 21, 31, 16),
      EncLdpPost64(19, 30, 31, 16),
      kArm64Ret,
  };
  std::memcpy(page, kProg, sizeof(kProg));

  const GuestAddr vfunc_a = base;
  const GuestAddr vfunc_b = base + 2 * 4;
  const GuestAddr driver_pc = base + 4 * 4;
  const GuestAddr blr_site_pc = base + 16 * 4;
  const uint32_t pic_idx = IndirectBranchPicTable::SiteIndexForGuestPc(blr_site_pc);

  auto driver = WrapGuestFunction(
      GuestType<uint64_t (*)(uint64_t, uint64_t, uint64_t, uint64_t)>(driver_pc), "vcall_driver");
  ASSERT_NE(driver, nullptr);

  auto* pic = IndirectBranchPicTable::GetInstance();

  // 1) Monomorphic virtual call loop (BLR): must populate slot 0 and hit 100% in steady state.
  pic->ResetForTesting();
  EXPECT_EQ(driver(100, vfunc_a, vfunc_b, 0), 300u);
  const auto mono_stats_before = pic->GetStats();
  auto mono_site = pic->InspectSite(pic_idx);
  EXPECT_GT(mono_stats_before.updates, 0u);
  EXPECT_EQ(mono_site.guest_pc_0, static_cast<uint64_t>(vfunc_a));
  EXPECT_NE(mono_site.host_addr_0, 0u);
  EXPECT_EQ(driver(200, vfunc_a, vfunc_b, 0), 600u);
  const auto mono_stats_after = pic->GetStats();
  EXPECT_EQ(mono_stats_after.misses, mono_stats_before.misses);

  // 2) Bimorphic virtual call loop (BLR): must populate BOTH slots 0 & 1 and hit 100% steady state.
  pic->ResetForTesting();
  EXPECT_EQ(driver(100, vfunc_a, vfunc_b, 1), 500u);  // 50*3 + 50*7 = 500
  auto bi_site = pic->InspectSite(pic_idx);
  bool has_a = (bi_site.guest_pc_0 == vfunc_a && bi_site.host_addr_0 != 0) ||
               (bi_site.guest_pc_1 == vfunc_a && bi_site.host_addr_1 != 0);
  bool has_b = (bi_site.guest_pc_0 == vfunc_b && bi_site.host_addr_0 != 0) ||
               (bi_site.guest_pc_1 == vfunc_b && bi_site.host_addr_1 != 0);
  EXPECT_TRUE(has_a);
  EXPECT_TRUE(has_b);
  const auto bi_stats_before = pic->GetStats();
  EXPECT_EQ(driver(200, vfunc_a, vfunc_b, 1), 1000u);  // 100*3 + 100*7 = 1000
  const auto bi_stats_after = pic->GetStats();
  EXPECT_EQ(bi_stats_after.misses, bi_stats_before.misses);

  // 3) SMC invalidation of vfunc_a must clear vfunc_a from the PIC site while preserving vfunc_b.
  InvalidateGuestRange(vfunc_a, vfunc_a + 8);
  auto after_inv = pic->InspectSite(pic_idx);
  EXPECT_NE(after_inv.guest_pc_0, static_cast<uint64_t>(vfunc_a));
  EXPECT_NE(after_inv.guest_pc_1, static_cast<uint64_t>(vfunc_a));
  EXPECT_TRUE(after_inv.guest_pc_0 == vfunc_b || after_inv.guest_pc_1 == vfunc_b);

  InvalidateGuestRange(base, base + 4096);
  munmap(page, 4096);
}

TEST(LiteTranslatorRv64LockstepTest, IndirectPicDenseJumpTableBr) {
  InitBerberis();

  void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  GuestAddr base = ToGuestAddr(page);
  GuestMapShadow::GetInstance()->SetExecutable(base, 4096);

  const uint32_t kProg[] = {
      EncMoveWide(true, 2, 0, 0, 3),               // 0: acc = 0
      EncMoveWide(true, 2, 0, 0, 2),               // 1: case_idx = 0
      EncCbz(true, false, 20, 0),                  // 2: loop_head
      EncLdrRegLsl3(9, 1, 2),                      // 3: ldr x9, [x1, x2, lsl #3]
      EncBr(9),                                    // 4: br x9 (2-entry inline PIC!)
      EncAddSubImm(true, false, false, 10, 3, 3),  // 5: case 0
      EncBranch(false, 11),                        // 6
      EncAddSubImm(true, false, false, 20, 3, 3),  // 7: case 1
      EncBranch(false, 9),                         // 8
      EncAddSubImm(true, false, false, 30, 3, 3),  // 9: case 2
      EncBranch(false, 7),                         // 10
      EncAddSubImm(true, false, false, 40, 3, 3),  // 11: case 3
      EncBranch(false, 5),                         // 12
      EncAddSubImm(true, false, false, 50, 3, 3),  // 13: case 4
      EncBranch(false, 3),                         // 14
      EncAddSubImm(true, false, false, 60, 3, 3),  // 15: case 5
      EncBranch(false, 1),                         // 16
      EncAddSubImm(true, false, false, 1, 2, 2),   // 17: latch
      EncAddSubImm(true, true, true, 6, 2, 31),    // 18: cmp x2, #6
      EncCondSelect(true, false, 2, 0 /*EQ*/, 0, 31, 2),  // 19: csel x2, xzr, x2, eq
      EncAddSubImm(true, true, false, 1, 0, 0),    // 20: sub x0, x0, #1
      EncBranch(false, -19),                       // 21: b loop_head
      EncAddSubImm(true, false, false, 0, 3, 0),   // 22: mov x0, x3
      kArm64Ret,                                   // 23: ret
  };
  std::memcpy(page, kProg, sizeof(kProg));

  uint64_t jump_table[6] = {
      base + 5 * 4,
      base + 7 * 4,
      base + 9 * 4,
      base + 11 * 4,
      base + 13 * 4,
      base + 15 * 4,
  };

  auto jt_driver = WrapGuestFunction(
      GuestType<uint64_t (*)(uint64_t, uint64_t)>(base), "dense_jump_table");
  ASSERT_NE(jt_driver, nullptr);

  EXPECT_EQ(jt_driver(60, reinterpret_cast<uint64_t>(jump_table)), 2100u);
  EXPECT_EQ(jt_driver(7, reinterpret_cast<uint64_t>(jump_table)), 220u);

  InvalidateGuestRange(base, base + 4096);
  munmap(page, 4096);
}

TEST(LiteTranslatorRv64LockstepTest, W32DeadHiLivenessPreservesZeroExtensionAtExit) {
  // Regression test: `add w1, w2, w3; add w4, w1, w5` reads w1 in 32-bit mode
  // without overwriting w1 before exit. x1 MUST be zero-extended (x1[63:32] == 0),
  // never sign-extended to 0xffffffff_8xxxxxxx.
  alignas(4096) const std::array<uint32_t, 3> code = {
      0x0b03'0041u,  // add w1, w2, w3 (bit 31 set -> negative as int32_t!)
      0x0b05'0024u,  // add w4, w1, w5 (reads w1, does NOT overwrite w1)
      kArm64Ret,     // ret
  };
  ThreadState init{};
  PopulateInitialState(&init, 0x314159ULL);
  init.cpu.x[2] = 0x8000'0000ULL;
  init.cpu.x[3] = 0x1234'5678ULL;
  init.cpu.x[5] = 0x0000'0001ULL;
  init.cpu.x[1] = 0xdead'beef'0000'0000ULL;
  init.cpu.x[30] = 0x1000u;

  RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);

  // Also execute directly from page-aligned `code` to assert exact zero-extended x[1].
  MachineCode mc;
  LiteTranslateParams params;
  params.allow_dispatch = false;
  params.enable_reg_mapping = true;
  auto [ok, stop_pc] = TryLiteTranslateRegion(ToGuestAddr(code.data()), &mc, params);
  ASSERT_TRUE(ok);
  ASSERT_GT(stop_pc, ToGuestAddr(code.data()));
  HostCode host_code = AsHostCode(GetDefaultCodePoolInstance()->Add(&mc));
  ASSERT_NE(host_code, nullptr);
  ThreadState jit_state{};
  jit_state.cpu = init.cpu;
  jit_state.tls = init.tls;
  jit_state.cpu.insn_addr = ToGuestAddr(code.data());
  berberis_RunGeneratedCode(&jit_state, host_code);
  EXPECT_EQ(jit_state.cpu.x[1], 0x0000'0000'9234'5678ULL);
  EXPECT_EQ(jit_state.cpu.x[4], 0x0000'0000'9234'5679ULL);
}

TEST(LiteTranslatorRv64LockstepTest, FcmpNanSideExitAndAllCondsLockstep) {
  // Regression test:
  // 1. FCMP D0, D1 + B.cond across ALL 14 condition codes for ordered & NaN inputs,
  //    verifying both branch direction (LT/GE/HI/LS on NaN!) and cold side-exit
  //    materialization of kFlagsFpUnordered (0x0101, C=1, V=1).
  // 2. Non-default FPCR (FZ=1) flushing subnormals to 0.0 during FCMP + B.EQ.
  const double kNan = std::nan("1");
  const std::array<std::pair<double, double>, 5> kPairs = {{
      {kNan, 1.0},
      {1.0, kNan},
      {1.0, 2.0},
      {2.0, 1.0},
      {1.0, 1.0},
  }};
  for (uint8_t cond = 0; cond < 14; ++cond) {
    alignas(4096) const std::array<uint32_t, 5> code = {
        0x1e61'2000u,                               // 0: fcmp d0, d1
        EncBranchCond(cond, 3),                     // 1: b.<cond> -> idx 4
        EncAddSubImm(true, false, false, 1, 0, 0),  // 2: add x0, x0, #1 (fallthrough)
        kArm64Ret,                                  // 3: ret
        kArm64Ret,                                  // 4: ret (taken side-exit)
    };
    for (const auto& [a, b] : kPairs) {
      ThreadState init{};
      PopulateInitialState(&init, 0x55aaULL ^ (uint64_t{cond} << 8));
      std::memcpy(&init.cpu.v[0], &a, sizeof(a));
      std::memcpy(&init.cpu.v[1], &b, sizeof(b));
      init.cpu.x[30] = 0x2000u;

      LockstepOptions opts;
      opts.check_fpsr = false;
      RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init, nullptr, nullptr,
                       opts);
    }
  }

  // Verify non-default FPCR (FZ=1, bit 24) is NOT bypassed by PendingFpCompare fusion.
  alignas(4096) const std::array<uint32_t, 5> fz_code = {
      0x1e61'2000u,                               // 0: fcmp d0, d1
      EncBranchCond(0 /*EQ*/, 3),                 // 1: b.eq -> idx 4
      EncAddSubImm(true, false, false, 1, 0, 0),  // 2: add x0, x0, #1
      kArm64Ret,                                  // 3: ret
      kArm64Ret,                                  // 4: ret
  };
  ThreadState fz_init{};
  PopulateInitialState(&fz_init, 0x9999ULL);
  uint64_t subnormal_bits = 0x0000'0000'0000'0001ULL;
  uint64_t zero_bits = 0ULL;
  std::memcpy(&fz_init.cpu.v[0], &subnormal_bits, sizeof(subnormal_bits));
  std::memcpy(&fz_init.cpu.v[1], &zero_bits, sizeof(zero_bits));
  fz_init.cpu.cached_fpcr = 1u << 24;  // FPCR.FZ = 1
  fz_init.cpu.x[30] = 0x2100u;
  LockstepOptions fz_opts;
  fz_opts.check_fpsr = false;
  RunLockstepBlock(std::vector<uint32_t>(fz_code.begin(), fz_code.end()), fz_init, nullptr, nullptr,
                   fz_opts);
}

TEST(LiteTranslatorRv64LockstepTest, IfElseDiamondAndFlagIdleS9S10BorrowLockstep) {
  // Exercises: (a) 16-register flag-free ALU chain borrowing s9/s10,
  // (b) ADDS followed immediately by CMP + B.HI (verifying DiscardLazyFlags),
  // and (c) short 1-insn forward B.HI if-else diamond on both taken and not-taken paths.
  alignas(4096) const std::array<uint32_t, 12> code = {
      0x0b01'0000u,                // 0: add w0, w0, w1
      0x4a00'0042u,                // 1: eor w2, w2, w0
      0x1382'4042u,                // 2: ror w2, w2, #16
      0x0b02'0063u,                // 3: add w3, w3, w2
      0xab04'0065u,                // 4: adds x5, x3, x4 (sets lazy flags)
      0x6b06'00bfu,                // 5: cmp w5, w6      (must discard stale ADDS lazy flags!)
      EncBranchCond(8 /*HI*/, 4),  // 6: b.hi -> idx 10 (diamond taken arm)
      0xaa00'03e7u,                // 7: mov x7, x0     (diamond else arm)
      0x8b07'0108u,                // 8: add x8, x8, x7 (merge point)
      kArm64Ret,                   // 9: ret
      0x9100'0407u,                // 10: add x7, x0, #1 (taken arm)
      EncBranch(false, -3),        // 11: b -> idx 8    (merge point)
  };
  for (int trial = 0; trial < 2; ++trial) {
    ThreadState init{};
    PopulateInitialState(&init, 0x7777ULL + static_cast<uint64_t>(trial));
    for (int r = 0; r < 18; ++r) {
      init.cpu.x[r] = 0x100u + static_cast<uint64_t>(r) * 17u;
    }
    init.cpu.x[6] = (trial == 0) ? 10u : 0xffff'ffffULL;  // trial 0: HI taken; trial 1: else
    init.cpu.x[30] = 0x3000u;

    RunLockstepBlock(std::vector<uint32_t>(code.begin(), code.end()), init);
  }
}

#endif  // defined(__riscv) && (__riscv_xlen == 64)

}  // namespace

}  // namespace berberis
