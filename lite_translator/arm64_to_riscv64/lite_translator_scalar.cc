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

#include "lite_translator/arm64_to_riscv64/lite_translator.h"

#include <cstdint>
#include <cstring>

#include "berberis/base/checks.h"
#include "berberis/base/host_rva23_caps.h"
#include "berberis/guest_state/guest_state_arch.h"

namespace berberis {

void LiteTranslator::EmitZext32(Register dst, Register src) {
  as_.AddUw(dst, src, as_.zero);
}

void LiteTranslator::EmitSext32(Register dst, Register src) {
  as_.SextW(dst, src);
}

void LiteTranslator::EmitExtendValue(Register dst,
                                     Register src,
                                     uint8_t extend_type,
                                     uint8_t shift_amount) {
  switch (extend_type & 0x7u) {
    case 0b000:  // UXTB
      as_.Andi(dst, src, 0xff);
      break;
    case 0b001:  // UXTH
      as_.ZextH(dst, src);
      break;
    case 0b010:  // UXTW
      EmitZext32(dst, src);
      break;
    case 0b011:  // UXTX / LSL
      if (dst != src) {
        as_.Mv(dst, src);
      }
      break;
    case 0b100:  // SXTB
      as_.SextB(dst, src);
      break;
    case 0b101:  // SXTH
      as_.SextH(dst, src);
      break;
    case 0b110:  // SXTW
      EmitSext32(dst, src);
      break;
    case 0b111:  // SXTX
      if (dst != src) {
        as_.Mv(dst, src);
      }
      break;
  }
  if (shift_amount != 0) {
    as_.Slli(dst, dst, shift_amount);
  }
}

void LiteTranslator::EmitComputeAddress(Register dst, Register base, int64_t offset) {
  if (offset == 0) {
    if (dst != base) {
      as_.Mv(dst, base);
    }
    return;
  }
  if (offset >= -2048 && offset <= 2047) {
    as_.Addi(dst, base, static_cast<int32_t>(offset));
    return;
  }
  if (dst != base) {
    as_.Li(dst, offset);
    as_.Add(dst, base, dst);
  } else {
    as_.Li(Rv64RegisterCache::kScratchReg, offset);
    as_.Add(dst, base, Rv64RegisterCache::kScratchReg);
  }
}

void LiteTranslator::EmitComputeRegAddress(Register dst,
                                           Register base,
                                           Register offset_reg,
                                           uint8_t extend_type,
                                           uint8_t shift_amount) {
  // Fast Zba paths for common addressing modes: [base, idx, lsl #1/#2/#3] & UXTW.
  uint8_t ext = extend_type & 0x7u;
  if (ext == 0b011 || ext == 0b111) {
    if (shift_amount == 0) {
      as_.Add(dst, base, offset_reg);
      return;
    }
    if (shift_amount == 1) {
      as_.Sh1add(dst, offset_reg, base);
      return;
    }
    if (shift_amount == 2) {
      as_.Sh2add(dst, offset_reg, base);
      return;
    }
    if (shift_amount == 3) {
      as_.Sh3add(dst, offset_reg, base);
      return;
    }
  } else if (ext == 0b010) {
    if (shift_amount == 0) {
      as_.AddUw(dst, offset_reg, base);
      return;
    }
    if (shift_amount == 1) {
      as_.Sh1addUw(dst, offset_reg, base);
      return;
    }
    if (shift_amount == 2) {
      as_.Sh2addUw(dst, offset_reg, base);
      return;
    }
    if (shift_amount == 3) {
      as_.Sh3addUw(dst, offset_reg, base);
      return;
    }
  }
  EmitExtendValue(Rv64RegisterCache::kScratchReg, offset_reg, ext, shift_amount);
  as_.Add(dst, base, Rv64RegisterCache::kScratchReg);
}

// Evaluates ARM64 condition `cond` from canonical 0xC101 `cpu.flags` into `dst` (0 or 1).
// Uses only `dst` and `kScratchReg` (zero extra ScopedTemps required!).
void LiteTranslator::EmitEvalCondition(Register dst, Condition cond) {
  if (cond == Condition::kAl || cond == Condition::kNv) {
    as_.Li(dst, int64_t{1});
    return;
  }
  Register f = Rv64RegisterCache::kScratchReg;
  as_.Lhu(f, {.base = Rv64RegisterCache::kStateReg,
              .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});

  switch (cond) {
    case Condition::kEq:  // Z == 1
      as_.Srli(dst, f, kFlagZBit);
      as_.Andi(dst, dst, 1);
      break;
    case Condition::kNe:  // Z == 0
      as_.Srli(dst, f, kFlagZBit);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kCs:  // C == 1
      as_.Srli(dst, f, kFlagCBit);
      as_.Andi(dst, dst, 1);
      break;
    case Condition::kCc:  // C == 0
      as_.Srli(dst, f, kFlagCBit);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kMi:  // N == 1
      as_.Srli(dst, f, kFlagNBit);
      as_.Andi(dst, dst, 1);
      break;
    case Condition::kPl:  // N == 0
      as_.Srli(dst, f, kFlagNBit);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kVs:  // V == 1
      as_.Andi(dst, f, 1);
      break;
    case Condition::kVc:  // V == 0
      as_.Andi(dst, f, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kHi:  // C == 1 && Z == 0
      as_.Srli(dst, f, kFlagZBit);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      as_.Srli(f, f, kFlagCBit);
      as_.And(dst, dst, f);
      as_.Andi(dst, dst, 1);
      break;
    case Condition::kLs:  // C == 0 || Z == 1  <=> !(C == 1 && Z == 0)
      as_.Srli(dst, f, kFlagZBit);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      as_.Srli(f, f, kFlagCBit);
      as_.And(dst, dst, f);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kGe:  // N == V  <=> (N ^ V) == 0
      as_.Srli(dst, f, kFlagNBit);
      as_.Xor(dst, dst, f);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kLt:  // N != V  <=> (N ^ V) == 1
      as_.Srli(dst, f, kFlagNBit);
      as_.Xor(dst, dst, f);
      as_.Andi(dst, dst, 1);
      break;
    case Condition::kGt:  // Z == 0 && N == V  <=> (Z | (N ^ V)) == 0
      as_.Srli(dst, f, kFlagNBit);
      as_.Xor(dst, dst, f);
      as_.Srli(f, f, kFlagZBit);
      as_.Or(dst, dst, f);
      as_.Andi(dst, dst, 1);
      as_.Xori(dst, dst, 1);
      break;
    case Condition::kLe:  // Z == 1 || N != V  <=> (Z | (N ^ V)) == 1
      as_.Srli(dst, f, kFlagNBit);
      as_.Xor(dst, dst, f);
      as_.Srli(f, f, kFlagZBit);
      as_.Or(dst, dst, f);
      as_.Andi(dst, dst, 1);
      break;
    case Condition::kAl:
    case Condition::kNv:
      as_.Li(dst, int64_t{1});
      break;
  }
}

// Packs NZCV into canonical 0xC101 (N=bit15, Z=bit14, C=bit8, V=bit0) for ADD (res = lhs + rhs).
// Precondition: for 32-bit, lhs, rhs, res are already zero-extended to 64 bits (upper 32 bits = 0).
// Uses only 1 ScopedTemp + kScratchReg.
void LiteTranslator::EmitPackNzcvAdd(Register lhs, Register rhs, Register res, bool is_64bit) {
  if (!flags_live_) {
    return;
  }
  ScopedTemp flags(&reg_cache_);
  Register scr = Rv64RegisterCache::kScratchReg;

  // V = ((lhs ^ res) & (rhs ^ res)) >> (width - 1) & 1
  as_.Xor(flags, lhs, res);
  as_.Xor(scr, rhs, res);
  as_.And(flags, flags, scr);
  as_.Srli(flags, flags, is_64bit ? 63 : 31);
  as_.Andi(flags, flags, 1);

  // C = (res < lhs) unsigned (for 32-bit, both are zero-extended so sltu works directly!).
  as_.Sltu(scr, res, lhs);
  as_.Slli(scr, scr, kFlagCBit);
  as_.Or(flags, flags, scr);

  // Z = (res == 0) << 14
  as_.Seqz(scr, res);
  as_.Slli(scr, scr, kFlagZBit);
  as_.Or(flags, flags, scr);

  // N = (res >> (width - 1) & 1) << 15
  as_.Srli(scr, res, is_64bit ? 63 : 31);
  as_.Andi(scr, scr, 1);
  as_.Slli(scr, scr, kFlagNBit);
  as_.Or(flags, flags, scr);

  as_.Sh(flags, {.base = Rv64RegisterCache::kStateReg,
                 .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
}

// Packs NZCV into canonical 0xC101 for SUB (res = lhs - rhs).
// ARM64 SUB carry = !borrow = (lhs >= rhs) unsigned = 1 - (lhs < rhs).
// Precondition: for 32-bit, lhs, rhs, res are already zero-extended to 64 bits.
// Uses only 1 ScopedTemp + kScratchReg.
void LiteTranslator::EmitPackNzcvSub(Register lhs, Register rhs, Register res, bool is_64bit) {
  if (!flags_live_) {
    return;
  }
  ScopedTemp flags(&reg_cache_);
  Register scr = Rv64RegisterCache::kScratchReg;

  // V = ((lhs ^ rhs) & (lhs ^ res)) >> (width - 1) & 1
  as_.Xor(flags, lhs, rhs);
  as_.Xor(scr, lhs, res);
  as_.And(flags, flags, scr);
  as_.Srli(flags, flags, is_64bit ? 63 : 31);
  as_.Andi(flags, flags, 1);

  // C = (lhs >= rhs) unsigned = (lhs < rhs) ^ 1
  as_.Sltu(scr, lhs, rhs);
  as_.Xori(scr, scr, 1);
  as_.Slli(scr, scr, kFlagCBit);
  as_.Or(flags, flags, scr);

  // Z = (res == 0) << 14
  as_.Seqz(scr, res);
  as_.Slli(scr, scr, kFlagZBit);
  as_.Or(flags, flags, scr);

  // N = (res >> (width - 1) & 1) << 15
  as_.Srli(scr, res, is_64bit ? 63 : 31);
  as_.Andi(scr, scr, 1);
  as_.Slli(scr, scr, kFlagNBit);
  as_.Or(flags, flags, scr);

  as_.Sh(flags, {.base = Rv64RegisterCache::kStateReg,
                 .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
}

// Packs NZCV into canonical 0xC101 for logical ops (ANDS/BICS/TST): C=0, V=0.
void LiteTranslator::EmitPackNzcvLogic(Register res, bool is_64bit) {
  if (!flags_live_) {
    return;
  }
  ScopedTemp flags(&reg_cache_);
  Register scr = Rv64RegisterCache::kScratchReg;

  as_.Seqz(flags, res);
  as_.Slli(flags, flags, kFlagZBit);
  as_.Srli(scr, res, is_64bit ? 63 : 31);
  as_.Andi(scr, scr, 1);
  as_.Slli(scr, scr, kFlagNBit);
  as_.Or(flags, flags, scr);

  as_.Sh(flags, {.base = Rv64RegisterCache::kStateReg,
                 .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
}

LiteTranslator::Register LiteTranslator::AddImm(Register src, int64_t imm) {
  Register dst = reg_cache_.AllocTemp();
  EmitComputeAddress(dst, src, imm);
  return dst;
}

LiteTranslator::Register LiteTranslator::AddSubImm(bool is_sub,
                                                   bool set_flags,
                                                   bool is_64bit,
                                                   Register src,
                                                   uint32_t imm) {
  Register res = reg_cache_.AllocTemp();
  if (!set_flags || !flags_live_) {
    int64_t simm = is_sub ? -static_cast<int64_t>(imm) : static_cast<int64_t>(imm);
    if (is_64bit) {
      if (simm >= -2048 && simm <= 2047) {
        as_.Addi(res, src, static_cast<int32_t>(simm));
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, simm);
        as_.Add(res, src, Rv64RegisterCache::kScratchReg);
      }
    } else {
      if (simm >= -2048 && simm <= 2047) {
        as_.Addiw(res, src, static_cast<int32_t>(simm));
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, simm);
        as_.Addw(res, src, Rv64RegisterCache::kScratchReg);
      }
      EmitZext32(res, res);
    }
    return res;
  }

  ScopedTemp lhs(&reg_cache_);
  ScopedTemp rhs(&reg_cache_);
  if (is_64bit) {
    as_.Mv(lhs, src);
  } else {
    EmitZext32(lhs, src);
  }
  as_.Li(rhs, static_cast<int64_t>(static_cast<uint64_t>(imm)));

  if (is_sub) {
    if (is_64bit) {
      as_.Sub(res, lhs, rhs);
    } else {
      as_.Subw(res, lhs, rhs);
      EmitZext32(res, res);
    }
    EmitPackNzcvSub(lhs, rhs, res, is_64bit);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs);
    } else {
      as_.Addw(res, lhs, rhs);
      EmitZext32(res, res);
    }
    EmitPackNzcvAdd(lhs, rhs, res, is_64bit);
  }
  return res;
}

LiteTranslator::Register LiteTranslator::AddSubImmTags(bool /*is_sub*/,
                                                       Register /*src*/,
                                                       uint8_t /*uimm6*/,
                                                       uint8_t /*uimm4*/) {
  EmitInterpreterFallback(/*ends_region=*/false);
  uint32_t insn = 0;
  std::memcpy(&insn, ToHostAddr<const void>(pc_), sizeof(insn));
  uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
  return rd == 31 ? GetSp() : GetReg(rd);
}

void LiteTranslator::CompareImm(bool is_64bit, Register src, uint32_t imm) {
  if (!flags_live_) {
    return;
  }
  // Note: SemanticsPlayer may pass `0u - imm` (which is a negative 32-bit int
  // when CMN #k is lowered to CompareImm). Wait: CMN #k (k != 0) computes
  // `src + k` (NOT `src - (-k)` for 64-bit unsigned carry if sign-extended)!
  // Check: in ARM64, CMN Xn, #k sets C = carry_out(Xn + k) = (Xn + k < Xn).
  // For CMP Xn, #(-k) in 64-bit, `0u - k` as uint32_t is `0xFFFF_FFFF - k + 1`,
  // which is NOT `-k` in 64-bit! Let's decode `is_sub` directly from the
  // instruction word at `pc_` (bit 30: 1 = SUBS/CMP, 0 = ADDS/CMN) so both
  // 32-bit and 64-bit CMN/CMP are 100% bit-exact!
  uint32_t insn = 0;
  std::memcpy(&insn, ToHostAddr<const void>(pc_), sizeof(insn));
  bool is_sub = ((insn >> 30) & 1u) != 0;
  uint32_t real_imm = is_sub ? imm : (0u - imm);

  ScopedTemp lhs(&reg_cache_);
  ScopedTemp rhs(&reg_cache_);
  ScopedTemp res(&reg_cache_);
  if (is_64bit) {
    as_.Mv(lhs, src);
  } else {
    EmitZext32(lhs, src);
  }
  as_.Li(rhs, static_cast<int64_t>(static_cast<uint64_t>(real_imm)));
  if (is_sub) {
    if (is_64bit) {
      as_.Sub(res, lhs, rhs);
    } else {
      as_.Subw(res, lhs, rhs);
      EmitZext32(res, res);
    }
    EmitPackNzcvSub(lhs, rhs, res, is_64bit);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs);
    } else {
      as_.Addw(res, lhs, rhs);
      EmitZext32(res, res);
    }
    EmitPackNzcvAdd(lhs, rhs, res, is_64bit);
  }
}

void LiteTranslator::CompareReg(bool is_64bit, Register src1, Register src2) {
  if (!flags_live_) {
    return;
  }
  ScopedTemp lhs(&reg_cache_);
  ScopedTemp rhs(&reg_cache_);
  ScopedTemp res(&reg_cache_);
  if (is_64bit) {
    as_.Mv(lhs, src1);
    as_.Mv(rhs, src2);
    as_.Sub(res, lhs, rhs);
  } else {
    EmitZext32(lhs, src1);
    EmitZext32(rhs, src2);
    as_.Subw(res, lhs, rhs);
    EmitZext32(res, res);
  }
  EmitPackNzcvSub(lhs, rhs, res, is_64bit);
}

void LiteTranslator::TestBits(bool is_64bit, Register src, uint64_t imm) {
  if (!flags_live_) {
    return;
  }
  ScopedTemp res(&reg_cache_);
  uint64_t mask = is_64bit ? imm : (imm & 0xffff'ffffULL);
  int64_t simm = static_cast<int64_t>(mask);
  if (simm >= -2048 && simm <= 2047) {
    as_.Andi(res, src, static_cast<int32_t>(simm));
  } else {
    as_.Li(Rv64RegisterCache::kScratchReg, simm);
    as_.And(res, src, Rv64RegisterCache::kScratchReg);
  }
  if (!is_64bit) {
    EmitZext32(res, res);
  }
  EmitPackNzcvLogic(res, is_64bit);
}

LiteTranslator::Register LiteTranslator::LogicalImm(LogicalImmOpcode opcode,
                                                    bool is_64bit,
                                                    Register src,
                                                    uint64_t imm) {
  Register res = reg_cache_.AllocTemp();
  uint64_t mask = is_64bit ? imm : (imm & 0xffff'ffffULL);
  int64_t simm = static_cast<int64_t>(mask);
  bool fits_i12 = (simm >= -2048 && simm <= 2047);

  switch (opcode) {
    case LogicalImmOpcode::kAnd:
    case LogicalImmOpcode::kAnds:
      if (fits_i12) {
        as_.Andi(res, src, static_cast<int32_t>(simm));
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, simm);
        as_.And(res, src, Rv64RegisterCache::kScratchReg);
      }
      break;
    case LogicalImmOpcode::kOrr:
      if (fits_i12) {
        as_.Ori(res, src, static_cast<int32_t>(simm));
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, simm);
        as_.Or(res, src, Rv64RegisterCache::kScratchReg);
      }
      break;
    case LogicalImmOpcode::kEor:
      if (fits_i12) {
        as_.Xori(res, src, static_cast<int32_t>(simm));
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, simm);
        as_.Xor(res, src, Rv64RegisterCache::kScratchReg);
      }
      break;
  }

  if (!is_64bit) {
    EmitZext32(res, res);
  }
  if (opcode == LogicalImmOpcode::kAnds) {
    EmitPackNzcvLogic(res, is_64bit);
  }
  return res;
}

LiteTranslator::Register LiteTranslator::LogicalShiftedReg(LogicalShiftedRegOpcode opcode,
                                                           bool is_64bit,
                                                           bool invert,
                                                           Register src1,
                                                           Register src2,
                                                           ShiftType shift_type,
                                                           uint8_t shift_amount) {
  Register res = reg_cache_.AllocTemp();
  Register op2 = src2;

  if (shift_amount != 0) {
    op2 = Rv64RegisterCache::kScratchReg;
    if (is_64bit) {
      switch (shift_type) {
        case ShiftType::kLsl:
          as_.Slli(op2, src2, shift_amount);
          break;
        case ShiftType::kLsr:
          as_.Srli(op2, src2, shift_amount);
          break;
        case ShiftType::kAsr:
          as_.Srai(op2, src2, shift_amount);
          break;
        case ShiftType::kRor:
          as_.Rori(op2, src2, shift_amount);
          break;
      }
    } else {
      switch (shift_type) {
        case ShiftType::kLsl:
          as_.Slliw(op2, src2, shift_amount);
          break;
        case ShiftType::kLsr:
          as_.Srliw(op2, src2, shift_amount);
          break;
        case ShiftType::kAsr:
          as_.Sraiw(op2, src2, shift_amount);
          break;
        case ShiftType::kRor:
          as_.Roriw(op2, src2, shift_amount);
          break;
      }
    }
  }

  // Zbb gives us native single-instruction ANDN / ORN / XNOR!
  switch (opcode) {
    case LogicalShiftedRegOpcode::kAnd:
    case LogicalShiftedRegOpcode::kAnds:
      if (invert) {
        as_.Andn(res, src1, op2);
      } else {
        as_.And(res, src1, op2);
      }
      break;
    case LogicalShiftedRegOpcode::kOrr:
      if (invert) {
        as_.Orn(res, src1, op2);
      } else {
        as_.Or(res, src1, op2);
      }
      break;
    case LogicalShiftedRegOpcode::kEor:
      if (invert) {
        as_.Xnor(res, src1, op2);
      } else {
        as_.Xor(res, src1, op2);
      }
      break;
  }

  if (!is_64bit) {
    EmitZext32(res, res);
  }
  if (opcode == LogicalShiftedRegOpcode::kAnds) {
    EmitPackNzcvLogic(res, is_64bit);
  }
  return res;
}

LiteTranslator::Register LiteTranslator::AddSubShiftedReg(bool is_sub,
                                                          bool set_flags,
                                                          bool is_64bit,
                                                          Register src1,
                                                          Register src2,
                                                          ShiftType shift_type,
                                                          uint8_t shift_amount) {
  Register res = reg_cache_.AllocTemp();
  Register rhs = Rv64RegisterCache::kScratchReg;
  if (shift_amount == 0) {
    if (is_64bit) {
      as_.Mv(rhs, src2);
    } else {
      EmitZext32(rhs, src2);
    }
  } else if (is_64bit) {
    switch (shift_type) {
      case ShiftType::kLsl:
        as_.Slli(rhs, src2, shift_amount);
        break;
      case ShiftType::kLsr:
        as_.Srli(rhs, src2, shift_amount);
        break;
      case ShiftType::kAsr:
        as_.Srai(rhs, src2, shift_amount);
        break;
      case ShiftType::kRor:
        as_.Rori(rhs, src2, shift_amount);
        break;
    }
  } else {
    switch (shift_type) {
      case ShiftType::kLsl:
        as_.Slliw(rhs, src2, shift_amount);
        break;
      case ShiftType::kLsr:
        as_.Srliw(rhs, src2, shift_amount);
        break;
      case ShiftType::kAsr:
        as_.Sraiw(rhs, src2, shift_amount);
        break;
      case ShiftType::kRor:
        as_.Roriw(rhs, src2, shift_amount);
        break;
    }
    EmitZext32(rhs, rhs);
  }

  if (!set_flags || !flags_live_) {
    if (is_sub) {
      if (is_64bit) {
        as_.Sub(res, src1, rhs);
      } else {
        as_.Subw(res, src1, rhs);
        EmitZext32(res, res);
      }
    } else {
      if (is_64bit) {
        as_.Add(res, src1, rhs);
      } else {
        as_.Addw(res, src1, rhs);
        EmitZext32(res, res);
      }
    }
    return res;
  }

  // Flag-setting path: preserve zero-extended lhs/rhs without exhausting 6-temp pool.
  ScopedTemp lhs(&reg_cache_);
  ScopedTemp rhs_saved(&reg_cache_);
  if (is_64bit) {
    as_.Mv(lhs, src1);
  } else {
    EmitZext32(lhs, src1);
  }
  as_.Mv(rhs_saved, rhs);

  if (is_sub) {
    if (is_64bit) {
      as_.Sub(res, lhs, rhs_saved);
    } else {
      as_.Subw(res, lhs, rhs_saved);
      EmitZext32(res, res);
    }
    EmitPackNzcvSub(lhs, rhs_saved, res, is_64bit);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs_saved);
    } else {
      as_.Addw(res, lhs, rhs_saved);
      EmitZext32(res, res);
    }
    EmitPackNzcvAdd(lhs, rhs_saved, res, is_64bit);
  }
  return res;
}

LiteTranslator::Register LiteTranslator::AddSubExtendedReg(bool is_sub,
                                                           bool set_flags,
                                                           bool is_64bit,
                                                           Register src1,
                                                           Register src2,
                                                           uint8_t extend_type,
                                                           uint8_t shift_amount) {
  Register res = reg_cache_.AllocTemp();
  Register rhs = Rv64RegisterCache::kScratchReg;
  EmitExtendValue(rhs, src2, extend_type, shift_amount);
  if (!is_64bit) {
    EmitZext32(rhs, rhs);
  }

  if (!set_flags || !flags_live_) {
    if (is_sub) {
      if (is_64bit) {
        as_.Sub(res, src1, rhs);
      } else {
        as_.Subw(res, src1, rhs);
        EmitZext32(res, res);
      }
    } else {
      if (is_64bit) {
        as_.Add(res, src1, rhs);
      } else {
        as_.Addw(res, src1, rhs);
        EmitZext32(res, res);
      }
    }
    return res;
  }

  ScopedTemp lhs(&reg_cache_);
  ScopedTemp rhs_saved(&reg_cache_);
  if (is_64bit) {
    as_.Mv(lhs, src1);
  } else {
    EmitZext32(lhs, src1);
  }
  as_.Mv(rhs_saved, rhs);

  if (is_sub) {
    if (is_64bit) {
      as_.Sub(res, lhs, rhs_saved);
    } else {
      as_.Subw(res, lhs, rhs_saved);
      EmitZext32(res, res);
    }
    EmitPackNzcvSub(lhs, rhs_saved, res, is_64bit);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs_saved);
    } else {
      as_.Addw(res, lhs, rhs_saved);
      EmitZext32(res, res);
    }
    EmitPackNzcvAdd(lhs, rhs_saved, res, is_64bit);
  }
  return res;
}

LiteTranslator::Register LiteTranslator::AddSubWithCarry(Register src1,
                                                         Register src2,
                                                         bool is_64bit,
                                                         bool is_sub,
                                                         bool set_flags) {
  // ARM64 ADC/SBC semantics (AddWithCarry(op1, op2, carry_in)):
  //   ADC: op2 = src2,  carry_in = C
  //   SBC: op2 = ~src2, carry_in = C  (since a - b - !C == a + ~b + C)
  Register res = reg_cache_.AllocTemp();
  ScopedTemp lhs(&reg_cache_);
  ScopedTemp op2(&reg_cache_);
  ScopedTemp cin(&reg_cache_);

  if (is_64bit) {
    as_.Mv(lhs, src1);
    if (is_sub) {
      as_.Not(op2, src2);
    } else {
      as_.Mv(op2, src2);
    }
  } else {
    EmitZext32(lhs, src1);
    if (is_sub) {
      as_.Not(op2, src2);
      EmitZext32(op2, op2);
    } else {
      EmitZext32(op2, src2);
    }
  }

  // Load C bit (0 or 1) from canonical 0xC101 cpu.flags.
  as_.Lhu(cin, {.base = Rv64RegisterCache::kStateReg,
                .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
  as_.Srli(cin, cin, kFlagCBit);
  as_.Andi(cin, cin, 1);

  Register sum1 = Rv64RegisterCache::kScratchReg;
  if (is_64bit) {
    as_.Add(sum1, lhs, op2);
    as_.Add(res, sum1, cin);
  } else {
    as_.Addw(sum1, lhs, op2);
    EmitZext32(sum1, sum1);
    as_.Addw(res, sum1, cin);
    EmitZext32(res, res);
  }

  if (set_flags && flags_live_) {
    // Carry out of (lhs + op2 + cin): (sum1 < lhs) || (res < sum1) unsigned!
    // Reuse `cin` for flags word!
    as_.Sltu(cin, sum1, lhs);
    as_.Sltu(sum1, res, sum1);
    as_.Or(cin, cin, sum1);
    as_.Slli(cin, cin, kFlagCBit);

    // Overflow V = ((lhs ^ res) & (op2 ^ res)) >> (width - 1) & 1
    as_.Xor(lhs, lhs, res);
    as_.Xor(op2, op2, res);
    as_.And(lhs, lhs, op2);
    as_.Srli(lhs, lhs, is_64bit ? 63 : 31);
    as_.Andi(lhs, lhs, 1);
    as_.Or(cin, cin, lhs);

    // Z = (res == 0) << 14
    as_.Seqz(lhs, res);
    as_.Slli(lhs, lhs, kFlagZBit);
    as_.Or(cin, cin, lhs);

    // N = (res >> (width - 1) & 1) << 15
    as_.Srli(lhs, res, is_64bit ? 63 : 31);
    as_.Andi(lhs, lhs, 1);
    as_.Slli(lhs, lhs, kFlagNBit);
    as_.Or(cin, cin, lhs);

    as_.Sh(cin, {.base = Rv64RegisterCache::kStateReg,
                 .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
  }
  return res;
}

LiteTranslator::Register LiteTranslator::MoveWide(MoveWideOpcode opcode,
                                                  bool is_64bit,
                                                  uint16_t imm,
                                                  uint8_t shift) {
  uint64_t val = static_cast<uint64_t>(imm) << shift;
  if (opcode == MoveWideOpcode::kMovn) {
    val = ~val;
  }
  if (!is_64bit) {
    val &= 0xffff'ffffULL;
  }
  return GetImm(val);
}

LiteTranslator::Register LiteTranslator::MoveWideKeep(Register current,
                                                      uint16_t imm,
                                                      uint8_t shift,
                                                      bool is_64bit) {
  Register dst = reg_cache_.AllocTemp();
  uint64_t clear_mask = ~(uint64_t{0xffff} << shift);
  if (!is_64bit) {
    clear_mask &= 0xffff'ffffULL;
  }
  as_.Li(Rv64RegisterCache::kScratchReg, static_cast<int64_t>(clear_mask));
  as_.And(dst, current, Rv64RegisterCache::kScratchReg);
  if (imm != 0) {
    uint64_t ins_val = static_cast<uint64_t>(imm) << shift;
    as_.Li(Rv64RegisterCache::kScratchReg, static_cast<int64_t>(ins_val));
    as_.Or(dst, dst, Rv64RegisterCache::kScratchReg);
  }
  return dst;
}

LiteTranslator::Register LiteTranslator::PcRelAddr(bool is_adrp, int64_t offset) {
  Register dst = reg_cache_.AllocTemp();
  if (is_adrp) {
    EmitLoadGuestPageAddr(dst, static_cast<uint32_t>(pc_ - start_pc_), offset);
  } else {
    EmitLoadGuestAddr(dst, pc_ + static_cast<uint64_t>(offset));
  }
  return dst;
}

LiteTranslator::Register LiteTranslator::Bitfield(BitfieldOpcode opcode,
                                                  bool is_64bit,
                                                  Register dst_val,
                                                  Register src,
                                                  uint8_t immr,
                                                  uint8_t imms) {
  Register dst = reg_cache_.AllocTemp();
  uint8_t width = is_64bit ? 64 : 32;

  if (opcode == BitfieldOpcode::kUbfm) {
    if (imms >= immr) {
      uint8_t len = static_cast<uint8_t>(imms - immr + 1);
      uint8_t lshift = static_cast<uint8_t>(64 - (imms + 1));
      uint8_t rshift = static_cast<uint8_t>(64 - len);
      if (lshift != 0) {
        as_.Slli(dst, src, lshift);
      } else {
        as_.Mv(dst, src);
      }
      if (rshift != 0) {
        as_.Srli(dst, dst, rshift);
      }
    } else {
      uint8_t len = static_cast<uint8_t>(imms + 1);
      uint8_t shift = static_cast<uint8_t>(width - immr);
      uint8_t lshift = static_cast<uint8_t>(64 - len);
      uint8_t rshift = static_cast<uint8_t>(64 - len - shift);
      as_.Slli(dst, src, lshift);
      if (rshift != 0) {
        as_.Srli(dst, dst, rshift);
      }
    }
    if (!is_64bit) {
      EmitZext32(dst, dst);
    }
    return dst;
  }

  if (opcode == BitfieldOpcode::kSbfm) {
    if (imms >= immr) {
      uint8_t len = static_cast<uint8_t>(imms - immr + 1);
      uint8_t lshift = static_cast<uint8_t>(64 - (imms + 1));
      uint8_t rshift = static_cast<uint8_t>(64 - len);
      if (lshift != 0) {
        as_.Slli(dst, src, lshift);
      } else {
        as_.Mv(dst, src);
      }
      if (rshift != 0) {
        as_.Srai(dst, dst, rshift);
      }
    } else {
      uint8_t len = static_cast<uint8_t>(imms + 1);
      uint8_t shift = static_cast<uint8_t>(width - immr);
      uint8_t lshift = static_cast<uint8_t>(64 - len);
      as_.Slli(dst, src, lshift);
      as_.Srai(dst, dst, lshift);
      if (shift != 0) {
        as_.Slli(dst, dst, shift);
      }
    }
    if (!is_64bit) {
      EmitZext32(dst, dst);
    }
    return dst;
  }

  // BFM: BFXIL (imms >= immr) or BFI (imms < immr).
  Register tmp = Rv64RegisterCache::kScratchReg;
  if (imms >= immr) {
    uint8_t len = static_cast<uint8_t>(imms - immr + 1);
    uint64_t field_mask = (len == 64) ? ~uint64_t{0} : ((uint64_t{1} << len) - 1);
    if (immr != 0) {
      as_.Srli(dst, src, immr);
    } else {
      as_.Mv(dst, src);
    }
    as_.Li(tmp, static_cast<int64_t>(field_mask));
    as_.And(dst, dst, tmp);
    as_.Andn(tmp, dst_val, tmp);
    as_.Or(dst, dst, tmp);
  } else {
    uint8_t len = static_cast<uint8_t>(imms + 1);
    uint8_t shift = static_cast<uint8_t>(width - immr);
    uint64_t raw_mask = (len == 64) ? ~uint64_t{0} : ((uint64_t{1} << len) - 1);
    uint64_t placed_mask = raw_mask << shift;
    as_.Li(tmp, static_cast<int64_t>(raw_mask));
    as_.And(dst, src, tmp);
    if (shift != 0) {
      as_.Slli(dst, dst, shift);
    }
    as_.Li(tmp, static_cast<int64_t>(placed_mask));
    as_.Andn(tmp, dst_val, tmp);
    as_.Or(dst, dst, tmp);
  }
  if (!is_64bit) {
    EmitZext32(dst, dst);
  }
  return dst;
}

LiteTranslator::Register LiteTranslator::Extr(Register src_n,
                                              Register src_m,
                                              uint8_t lsb,
                                              bool is_64bit) {
  Register dst = reg_cache_.AllocTemp();
  if (lsb == 0) {
    if (is_64bit) {
      as_.Mv(dst, src_m);
    } else {
      EmitZext32(dst, src_m);
    }
    return dst;
  }
  if (src_n == src_m) {
    // ROR #lsb using Zbb!
    if (is_64bit) {
      as_.Rori(dst, src_m, lsb);
    } else {
      as_.Roriw(dst, src_m, lsb);
      EmitZext32(dst, dst);
    }
    return dst;
  }
  Register hi = Rv64RegisterCache::kScratchReg;
  if (is_64bit) {
    as_.Srli(dst, src_m, lsb);
    as_.Slli(hi, src_n, static_cast<uint8_t>(64 - lsb));
    as_.Or(dst, dst, hi);
  } else {
    as_.Srliw(dst, src_m, lsb);
    as_.Slliw(hi, src_n, static_cast<uint8_t>(32 - lsb));
    as_.Or(dst, dst, hi);
    EmitZext32(dst, dst);
  }
  return dst;
}

LiteTranslator::Register LiteTranslator::ConditionalSelect(ConditionalSelectOpcode opcode,
                                                           bool is_64bit,
                                                           Register src1,
                                                           Register src2,
                                                           Condition cond) {
  Register dst = reg_cache_.AllocTemp();
  if (HostRva23Caps().zicond) {
    ScopedTemp cond_reg(&reg_cache_);
    ScopedTemp false_val(&reg_cache_);
    EmitEvalCondition(cond_reg, cond);
    switch (opcode) {
      case ConditionalSelectOpcode::kCsel:
        as_.Mv(false_val, src2);
        break;
      case ConditionalSelectOpcode::kCsinc:
        as_.Addi(false_val, src2, 1);
        break;
      case ConditionalSelectOpcode::kCsinv:
        as_.Not(false_val, src2);
        break;
      case ConditionalSelectOpcode::kCsneg:
        as_.Neg(false_val, src2);
        break;
    }
    as_.CzeroEqz(dst, src1, cond_reg);
    as_.CzeroNez(false_val, false_val, cond_reg);
    as_.Or(dst, dst, false_val);
    if (!is_64bit) {
      EmitZext32(dst, dst);
    }
    return dst;
  }

  auto* done = as_.MakeLabel();
  auto* take_false = as_.MakeLabel();

  EmitEvalCondition(dst, cond);
  as_.Beqz(dst, *take_false);

  // True branch: dst = src1.
  if (is_64bit) {
    as_.Mv(dst, src1);
  } else {
    EmitZext32(dst, src1);
  }
  as_.Jal(as_.zero, *done);

  // False branch: CSEL=src2, CSINC=src2+1, CSINV=~src2, CSNEG=-src2.
  as_.Bind(take_false);
  switch (opcode) {
    case ConditionalSelectOpcode::kCsel:
      as_.Mv(dst, src2);
      break;
    case ConditionalSelectOpcode::kCsinc:
      as_.Addi(dst, src2, 1);
      break;
    case ConditionalSelectOpcode::kCsinv:
      as_.Not(dst, src2);
      break;
    case ConditionalSelectOpcode::kCsneg:
      as_.Neg(dst, src2);
      break;
  }
  if (!is_64bit) {
    EmitZext32(dst, dst);
  }
  as_.Bind(done);
  return dst;
}

void LiteTranslator::ConditionalCompare(bool is_neg,
                                        bool is_64bit,
                                        Register rn,
                                        Register rm,
                                        Condition cond,
                                        uint8_t nzcv) {
  if (!flags_live_) {
    return;
  }
  auto* cond_false = as_.MakeLabel();
  auto* done = as_.MakeLabel();

  {
    ScopedTemp cond_val(&reg_cache_);
    EmitEvalCondition(cond_val, cond);
    as_.Beqz(cond_val, *cond_false);
  }

  // Condition true: perform CMP (SUBS) or CMN (ADDS).
  {
    ScopedTemp lhs(&reg_cache_);
    ScopedTemp rhs(&reg_cache_);
    ScopedTemp res(&reg_cache_);
    if (is_64bit) {
      as_.Mv(lhs, rn);
      as_.Mv(rhs, rm);
    } else {
      EmitZext32(lhs, rn);
      EmitZext32(rhs, rm);
    }
    if (is_neg) {
      if (is_64bit) {
        as_.Add(res, lhs, rhs);
      } else {
        as_.Addw(res, lhs, rhs);
        EmitZext32(res, res);
      }
      EmitPackNzcvAdd(lhs, rhs, res, is_64bit);
    } else {
      if (is_64bit) {
        as_.Sub(res, lhs, rhs);
      } else {
        as_.Subw(res, lhs, rhs);
        EmitZext32(res, res);
      }
      EmitPackNzcvSub(lhs, rhs, res, is_64bit);
    }
  }
  as_.Jal(as_.zero, *done);

  // Condition false: write 4-bit immediate nzcv -> canonical 0xC101 word.
  as_.Bind(cond_false);
  uint16_t packed = static_cast<uint16_t>(
      ((nzcv & 8u) ? kFlagNMask : 0u) | ((nzcv & 4u) ? kFlagZMask : 0u) |
      ((nzcv & 2u) ? kFlagCMask : 0u) | ((nzcv & 1u) ? kFlagVMask : 0u));
  as_.Li(Rv64RegisterCache::kScratchReg, static_cast<int64_t>(packed));
  as_.Sh(Rv64RegisterCache::kScratchReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
  as_.Bind(done);
}

LiteTranslator::Register LiteTranslator::DataProc1Src(Register src,
                                                      uint8_t opcode2,
                                                      bool is_64bit) {
  if (opcode2 & 0x40u) {
    // PAC/AUT identity (Digitalis/Nandina does not inject PAC tags).
    Register dst = reg_cache_.AllocTemp();
    if (is_64bit) {
      as_.Mv(dst, src);
    } else {
      EmitZext32(dst, src);
    }
    return dst;
  }

  switch (opcode2) {
    case 0b000010: {  // REV32 (64-bit) / REV (32-bit)
      Register dst = reg_cache_.AllocTemp();
      if (!is_64bit) {
        // 32-bit REV: rev8 then srli 32!
        as_.Rev8(dst, src);
        as_.Srli(dst, dst, 32);
      } else {
        // 64-bit REV32: reverse bytes in each 32-bit word = rori(rev8(x), 32)!
        as_.Rev8(dst, src);
        as_.Rori(dst, dst, 32);
      }
      return dst;
    }
    case 0b000011: {  // REV (64-bit)
      Register dst = reg_cache_.AllocTemp();
      as_.Rev8(dst, src);
      return dst;
    }
    case 0b000100: {  // CLZ
      Register dst = reg_cache_.AllocTemp();
      if (is_64bit) {
        as_.Clz(dst, src);
      } else {
        as_.Clzw(dst, src);
        EmitZext32(dst, dst);
      }
      return dst;
    }
    case 0b000101: {  // CLS
      Register dst = reg_cache_.AllocTemp();
      Register scr = Rv64RegisterCache::kScratchReg;
      if (is_64bit) {
        as_.Srai(scr, src, 63);
        as_.Xor(dst, src, scr);
        as_.Clz(dst, dst);
        as_.Addi(dst, dst, -1);
      } else {
        as_.Sraiw(scr, src, 31);
        as_.Xor(dst, src, scr);
        as_.Clzw(dst, dst);
        as_.Addiw(dst, dst, -1);
        EmitZext32(dst, dst);
      }
      return dst;
    }
    default:
      // RBIT / REV16 / rare DP1Src: delegate cleanly to interpreter.
      EmitInterpreterFallback(/*ends_region=*/false);
      uint32_t insn = 0;
      std::memcpy(&insn, ToHostAddr<const void>(pc_), sizeof(insn));
      uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
      return rd == 31 ? GetImm(0) : GetReg(rd);
  }
}

LiteTranslator::Register LiteTranslator::DataProc2Src(DataProc2SrcOpcode opcode,
                                                      bool is_64bit,
                                                      Register src1,
                                                      Register src2) {
  switch (opcode) {
    case DataProc2SrcOpcode::kLslv: {
      Register dst = reg_cache_.AllocTemp();
      if (is_64bit) {
        as_.Sll(dst, src1, src2);
      } else {
        as_.Sllw(dst, src1, src2);
        EmitZext32(dst, dst);
      }
      return dst;
    }
    case DataProc2SrcOpcode::kLsrv: {
      Register dst = reg_cache_.AllocTemp();
      if (is_64bit) {
        as_.Srl(dst, src1, src2);
      } else {
        as_.Srlw(dst, src1, src2);
        EmitZext32(dst, dst);
      }
      return dst;
    }
    case DataProc2SrcOpcode::kAsrv: {
      Register dst = reg_cache_.AllocTemp();
      if (is_64bit) {
        as_.Sra(dst, src1, src2);
      } else {
        as_.Sraw(dst, src1, src2);
        EmitZext32(dst, dst);
      }
      return dst;
    }
    case DataProc2SrcOpcode::kRorv: {
      Register dst = reg_cache_.AllocTemp();
      if (is_64bit) {
        as_.Ror(dst, src1, src2);
      } else {
        as_.Rorw(dst, src1, src2);
        EmitZext32(dst, dst);
      }
      return dst;
    }
    case DataProc2SrcOpcode::kUdiv:
    case DataProc2SrcOpcode::kSdiv: {
      // ARM64 UDIV/SDIV by 0 returns 0 (RV64 div returns -1).
      Register dst = reg_cache_.AllocTemp();
      auto* done = as_.MakeLabel();
      Register rhs = Rv64RegisterCache::kScratchReg;
      if (is_64bit) {
        as_.Mv(rhs, src2);
      } else {
        EmitZext32(rhs, src2);
      }
      as_.Li(dst, int64_t{0});
      as_.Beqz(rhs, *done);
      if (opcode == DataProc2SrcOpcode::kUdiv) {
        if (is_64bit) {
          as_.Divu(dst, src1, rhs);
        } else {
          as_.Divuw(dst, src1, rhs);
          EmitZext32(dst, dst);
        }
      } else {
        if (is_64bit) {
          as_.Div(dst, src1, rhs);
        } else {
          as_.Divw(dst, src1, rhs);
          EmitZext32(dst, dst);
        }
      }
      as_.Bind(done);
      return dst;
    }
    default:
      // CRC32* / PACGA: delegate cleanly to interpreter.
      EmitInterpreterFallback(/*ends_region=*/false);
      uint32_t insn = 0;
      std::memcpy(&insn, ToHostAddr<const void>(pc_), sizeof(insn));
      uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
      return rd == 31 ? GetImm(0) : GetReg(rd);
  }
}

LiteTranslator::Register LiteTranslator::DataProc3Src(DataProc3SrcOpcode opcode,
                                                      bool is_64bit,
                                                      Register src1,
                                                      Register src2,
                                                      Register src3) {
  Register dst = reg_cache_.AllocTemp();
  Register scr = Rv64RegisterCache::kScratchReg;
  switch (opcode) {
    case DataProc3SrcOpcode::kMadd:
      if (is_64bit) {
        as_.Mul(scr, src1, src2);
        as_.Add(dst, src3, scr);
      } else {
        as_.Mulw(scr, src1, src2);
        as_.Addw(dst, src3, scr);
        EmitZext32(dst, dst);
      }
      return dst;
    case DataProc3SrcOpcode::kMsub:
      if (is_64bit) {
        as_.Mul(scr, src1, src2);
        as_.Sub(dst, src3, scr);
      } else {
        as_.Mulw(scr, src1, src2);
        as_.Subw(dst, src3, scr);
        EmitZext32(dst, dst);
      }
      return dst;
    case DataProc3SrcOpcode::kSmaddl:
      EmitSext32(dst, src1);
      EmitSext32(scr, src2);
      as_.Mul(scr, dst, scr);
      as_.Add(dst, src3, scr);
      return dst;
    case DataProc3SrcOpcode::kSmsubl:
      EmitSext32(dst, src1);
      EmitSext32(scr, src2);
      as_.Mul(scr, dst, scr);
      as_.Sub(dst, src3, scr);
      return dst;
    case DataProc3SrcOpcode::kUmaddl:
      EmitZext32(dst, src1);
      EmitZext32(scr, src2);
      as_.Mul(scr, dst, scr);
      as_.Add(dst, src3, scr);
      return dst;
    case DataProc3SrcOpcode::kUmsubl:
      EmitZext32(dst, src1);
      EmitZext32(scr, src2);
      as_.Mul(scr, dst, scr);
      as_.Sub(dst, src3, scr);
      return dst;
    case DataProc3SrcOpcode::kSmulh:
      as_.Mulh(dst, src1, src2);
      return dst;
    case DataProc3SrcOpcode::kUmulh:
      as_.Mulhu(dst, src1, src2);
      return dst;
  }
  return dst;
}

// Scalar memory loads & stores with SIGSEGV recovery points.
LiteTranslator::Register LiteTranslator::Load(LoadStoreSize size,
                                              bool is_signed,
                                              bool is_64bit_target,
                                              Register base,
                                              int64_t offset) {
  Register dst = reg_cache_.AllocTemp();
  Register addr = base;
  int32_t disp = 0;
  if (offset >= -2048 && offset <= 2047) {
    disp = static_cast<int32_t>(offset);
  } else {
    addr = Rv64RegisterCache::kScratchReg;
    EmitComputeAddress(addr, base, offset);
  }

  as_.SetRecoveryPoint(MakeRecoveryLabel());
  switch (size) {
    case LoadStoreSize::k8bit:
      if (is_signed) {
        as_.Lb(dst, {.base = addr, .disp = disp});
        if (!is_64bit_target) {
          EmitZext32(dst, dst);
        }
      } else {
        as_.Lbu(dst, {.base = addr, .disp = disp});
      }
      break;
    case LoadStoreSize::k16bit:
      if (is_signed) {
        as_.Lh(dst, {.base = addr, .disp = disp});
        if (!is_64bit_target) {
          EmitZext32(dst, dst);
        }
      } else {
        as_.Lhu(dst, {.base = addr, .disp = disp});
      }
      break;
    case LoadStoreSize::k32bit:
      if (is_signed) {
        as_.Lw(dst, {.base = addr, .disp = disp});
      } else {
        as_.Lwu(dst, {.base = addr, .disp = disp});
      }
      break;
    case LoadStoreSize::k64bit:
      as_.Ld(dst, {.base = addr, .disp = disp});
      break;
  }
  return dst;
}

void LiteTranslator::Store(LoadStoreSize size, Register base, int64_t offset, Register data) {
  Register addr = base;
  int32_t disp = 0;
  if (offset >= -2048 && offset <= 2047) {
    disp = static_cast<int32_t>(offset);
  } else {
    addr = Rv64RegisterCache::kScratchReg;
    EmitComputeAddress(addr, base, offset);
  }

  as_.SetRecoveryPoint(MakeRecoveryLabel());
  switch (size) {
    case LoadStoreSize::k8bit:
      as_.Sb(data, {.base = addr, .disp = disp});
      break;
    case LoadStoreSize::k16bit:
      as_.Sh(data, {.base = addr, .disp = disp});
      break;
    case LoadStoreSize::k32bit:
      as_.Sw(data, {.base = addr, .disp = disp});
      break;
    case LoadStoreSize::k64bit:
      as_.Sd(data, {.base = addr, .disp = disp});
      break;
  }
}

LiteTranslator::Register LiteTranslator::LoadLiteral(LoadStoreSize size,
                                                     bool is_signed,
                                                     int64_t offset) {
  GuestAddr target = pc_ + static_cast<uint64_t>(offset);
  Register dst = reg_cache_.AllocTemp();
  EmitLoadGuestAddr(Rv64RegisterCache::kScratchReg, target);
  as_.SetRecoveryPoint(MakeRecoveryLabel());
  if (size == LoadStoreSize::k64bit) {
    as_.Ld(dst, {.base = Rv64RegisterCache::kScratchReg, .disp = 0});
  } else if (is_signed) {
    as_.Lw(dst, {.base = Rv64RegisterCache::kScratchReg, .disp = 0});
  } else {
    as_.Lwu(dst, {.base = Rv64RegisterCache::kScratchReg, .disp = 0});
  }
  return dst;
}

void LiteTranslator::LoadPair(LoadStoreSize size,
                              Register base,
                              int64_t offset,
                              uint8_t rt1,
                              uint8_t rt2,
                              uint8_t scale,
                              bool is_signed) {
  Register addr = Rv64RegisterCache::kScratchReg;
  EmitComputeAddress(addr, base, offset);

  ScopedTemp v1(&reg_cache_);
  ScopedTemp v2(&reg_cache_);
  as_.SetRecoveryPoint(MakeRecoveryLabel());
  if (size == LoadStoreSize::k64bit) {
    as_.Ld(v1, {.base = addr, .disp = 0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Ld(v2, {.base = addr, .disp = static_cast<int32_t>(scale)});
  } else if (is_signed) {
    as_.Lw(v1, {.base = addr, .disp = 0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Lw(v2, {.base = addr, .disp = static_cast<int32_t>(scale)});
  } else {
    as_.Lwu(v1, {.base = addr, .disp = 0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Lwu(v2, {.base = addr, .disp = static_cast<int32_t>(scale)});
  }

  if (rt1 != 31) {
    SetReg(rt1, v1);
  }
  if (rt2 != 31) {
    SetReg(rt2, v2);
  }
}

void LiteTranslator::StorePair(LoadStoreSize size,
                               Register base,
                               int64_t offset,
                               Register data1,
                               Register data2,
                               uint8_t scale) {
  Register addr = Rv64RegisterCache::kScratchReg;
  EmitComputeAddress(addr, base, offset);

  as_.SetRecoveryPoint(MakeRecoveryLabel());
  if (size == LoadStoreSize::k64bit) {
    as_.Sd(data1, {.base = addr, .disp = 0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Sd(data2, {.base = addr, .disp = static_cast<int32_t>(scale)});
  } else {
    as_.Sw(data1, {.base = addr, .disp = 0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Sw(data2, {.base = addr, .disp = static_cast<int32_t>(scale)});
  }
}

LiteTranslator::Register LiteTranslator::LoadReg(LoadStoreSize size,
                                                 bool is_signed,
                                                 bool is_64bit_target,
                                                 Register base,
                                                 Register offset_reg,
                                                 uint8_t extend_type,
                                                 uint8_t shift_amount) {
  ScopedTemp addr(&reg_cache_);
  EmitComputeRegAddress(addr, base, offset_reg, extend_type, shift_amount);
  return Load(size, is_signed, is_64bit_target, addr, 0);
}

void LiteTranslator::StoreReg(LoadStoreSize size,
                              Register base,
                              Register offset_reg,
                              uint8_t extend_type,
                              uint8_t shift_amount,
                              Register data) {
  ScopedTemp addr(&reg_cache_);
  EmitComputeRegAddress(addr, base, offset_reg, extend_type, shift_amount);
  Store(size, addr, 0, data);
}

void LiteTranslator::LoadStoreExclusive(const Decoder::LoadStoreExclusiveArgs& args, Register base) {
  using Op = Decoder::AtomicOp;
  const bool is_64 = (args.size == 3);
  const bool is_32 = (args.size == 2);

  // LDAR / STLR for all widths (8/16/32/64-bit).
  if (args.op == Op::kLdar) {
    ScopedTemp dst(&reg_cache_);
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    if (HostRva23Caps().zalasr) {
      switch (args.size) {
        case 0:
          as_.LbAq(dst, base);
          as_.Andi(dst, dst, 0xff);
          break;
        case 1:
          as_.LhAq(dst, base);
          as_.ZextH(dst, dst);
          break;
        case 2:
          as_.LwAq(dst, base);
          EmitZext32(dst, dst);
          break;
        case 3:
          as_.LdAq(dst, base);
          break;
      }
    } else {
      switch (args.size) {
        case 0:
          as_.Lbu(dst, {.base = base, .disp = 0});
          break;
        case 1:
          as_.Lhu(dst, {.base = base, .disp = 0});
          break;
        case 2:
          as_.Lwu(dst, {.base = base, .disp = 0});
          break;
        case 3:
          as_.Ld(dst, {.base = base, .disp = 0});
          break;
      }
      as_.Fence(0b1111, 0b1111);
    }
    if (args.rt != 31) {
      SetReg(args.rt, dst);
    }
    return;
  }

  if (args.op == Op::kStlr) {
    Register val = (args.rt == 31) ? as_.zero : GetReg(args.rt);
    if (HostRva23Caps().zalasr) {
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      switch (args.size) {
        case 0:
          as_.SbRl(val, base);
          break;
        case 1:
          as_.ShRl(val, base);
          break;
        case 2:
          as_.SwRl(val, base);
          break;
        case 3:
          as_.SdRl(val, base);
          break;
      }
    } else {
      as_.Fence(0b1111, 0b1111);
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      switch (args.size) {
        case 0:
          as_.Sb(val, {.base = base, .disp = 0});
          break;
        case 1:
          as_.Sh(val, {.base = base, .disp = 0});
          break;
        case 2:
          as_.Sw(val, {.base = base, .disp = 0});
          break;
        case 3:
          as_.Sd(val, {.base = base, .disp = 0});
          break;
      }
      // RCsc ordering: ARM STLR orders before subsequent LDAR.
      as_.Fence(0b1111, 0b1111);
    }
    return;
  }

  // Native RV64A LSE atomics for 32-bit and 64-bit.
  if (is_32 || is_64) {
    Asm::AqRl ord = Asm::AqRl::kAqRl;
    if (!args.acquire && !args.release) {
      ord = Asm::AqRl::kNone;
    } else if (args.acquire && !args.release) {
      ord = Asm::AqRl::kAq;
    } else if (!args.acquire && args.release) {
      ord = Asm::AqRl::kRl;
    }

    if (args.op == Op::kCas) {
      // CAS Xs, Xt, [Xn]: compare [Xn] with Xs; if equal store Xt; Xs = old.
      Register exp_in = (args.rs == 31) ? as_.zero : GetReg(args.rs);
      Register new_in = (args.rt == 31) ? as_.zero : GetReg(args.rt);
      ScopedTemp exp(&reg_cache_);
      ScopedTemp old(&reg_cache_);
      if (is_64) {
        as_.Mv(exp, exp_in);
      } else {
        // lr.w sign-extends bit 31 to 64 bits!
        EmitSext32(exp, exp_in);
      }
      auto* retry = as_.MakeLabel();
      auto* done = as_.MakeLabel();
      as_.Bind(retry);
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      if (is_64) {
        as_.LrD(old, base, ord);
      } else {
        as_.LrW(old, base, ord);
      }
      as_.Bne(old, exp, *done);
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      if (is_64) {
        as_.ScD(Rv64RegisterCache::kScratchReg, new_in, base, ord);
      } else {
        as_.ScW(Rv64RegisterCache::kScratchReg, new_in, base, ord);
      }
      as_.Bnez(Rv64RegisterCache::kScratchReg, *retry);
      as_.Bind(done);
      if (!is_64) {
        EmitZext32(old, old);
      }
      if (args.rs != 31) {
        SetReg(args.rs, old);
      }
      return;
    }

    if (args.op == Op::kSwp || args.op == Op::kLdadd || args.op == Op::kLdclr ||
        args.op == Op::kLdset || args.op == Op::kLdeor || args.op == Op::kLdsmax ||
        args.op == Op::kLdsmin || args.op == Op::kLdumax || args.op == Op::kLdumin) {
      Register src = (args.rs == 31) ? as_.zero : GetReg(args.rs);
      ScopedTemp old(&reg_cache_);
      Register op_val = src;
      if (args.op == Op::kLdclr) {
        op_val = Rv64RegisterCache::kScratchReg;
        as_.Not(op_val, src);
      }
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      switch (args.op) {
        case Op::kSwp:
          if (is_64) as_.AmoswapD(old, op_val, base, ord);
          else as_.AmoswapW(old, op_val, base, ord);
          break;
        case Op::kLdadd:
          if (is_64) as_.AmoaddD(old, op_val, base, ord);
          else as_.AmoaddW(old, op_val, base, ord);
          break;
        case Op::kLdclr:
          if (is_64) as_.AmoandD(old, op_val, base, ord);
          else as_.AmoandW(old, op_val, base, ord);
          break;
        case Op::kLdset:
          if (is_64) as_.AmoorD(old, op_val, base, ord);
          else as_.AmoorW(old, op_val, base, ord);
          break;
        case Op::kLdeor:
          if (is_64) as_.AmoxorD(old, op_val, base, ord);
          else as_.AmoxorW(old, op_val, base, ord);
          break;
        case Op::kLdsmax:
          if (is_64) as_.AmomaxD(old, op_val, base, ord);
          else as_.AmomaxW(old, op_val, base, ord);
          break;
        case Op::kLdsmin:
          if (is_64) as_.AmominD(old, op_val, base, ord);
          else as_.AmominW(old, op_val, base, ord);
          break;
        case Op::kLdumax:
          if (is_64) as_.AmomaxuD(old, op_val, base, ord);
          else as_.AmomaxuW(old, op_val, base, ord);
          break;
        case Op::kLdumin:
          if (is_64) as_.AmominuD(old, op_val, base, ord);
          else as_.AmominuW(old, op_val, base, ord);
          break;
        default:
          break;
      }
      if (!is_64) {
        EmitZext32(old, old);
      }
      if (args.rt != 31) {
        SetReg(args.rt, old);
      }
      return;
    }
  }

  // LDXR/STXR/LDXP/STXP/CASP and sub-word LSE: delegate cleanly to interpreter
  // (which tracks the global exclusive monitor & sub-word CAS).
  EmitInterpreterFallback(/*ends_region=*/false);
}

}  // namespace berberis
