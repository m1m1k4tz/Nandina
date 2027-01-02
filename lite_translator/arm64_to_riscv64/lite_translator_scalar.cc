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
#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/guest_state/guest_state_arch.h"

namespace berberis {

void LiteTranslator::EmitZext32(Register dst, Register src) {
  as_.AddUw(dst, src, as_.zero);
  reg_cache_.MarkHostRegZext32(dst);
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

void LiteTranslator::SetLazyFlags(Rv64LazyFlagOp op, Register lhs, Register rhs) {
  if (lhs != Rv64RegisterCache::kLazyFlagLhsReg) {
    as_.Mv(Rv64RegisterCache::kLazyFlagLhsReg, lhs);
  }
  if (rhs != Rv64RegisterCache::kLazyFlagRhsReg) {
    as_.Mv(Rv64RegisterCache::kLazyFlagRhsReg, rhs);
  }
  as_.Li(Rv64RegisterCache::kLazyFlagOpReg, static_cast<int64_t>(op));
  lazy_flag_op_ = op;
}

void LiteTranslator::SetLazyLogicFlags(Rv64LazyFlagOp op, Register res) {
  if (res != Rv64RegisterCache::kLazyFlagLhsReg) {
    as_.Mv(Rv64RegisterCache::kLazyFlagLhsReg, res);
  }
  as_.Li(Rv64RegisterCache::kLazyFlagOpReg, static_cast<int64_t>(op));
  lazy_flag_op_ = op;
}

void LiteTranslator::DiscardLazyFlags() {
  if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
    as_.Mv(Rv64RegisterCache::kLazyFlagOpReg, as_.zero);
    lazy_flag_op_ = Rv64LazyFlagOp::kNone;
  }
}

void LiteTranslator::EmitMaterializeLazyFlagsForOp(Rv64LazyFlagOp op) {
  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
  switch (op) {
    case Rv64LazyFlagOp::kAdd64: {
      ScopedTemp res(&reg_cache_);
      as_.Add(res, lhs, rhs);
      EmitPackNzcvAddUnconditional(lhs, rhs, res, /*is_64bit=*/true);
      break;
    }
    case Rv64LazyFlagOp::kAdd32: {
      ScopedTemp res(&reg_cache_);
      as_.Addw(res, lhs, rhs);
      EmitZext32(res, res);
      EmitPackNzcvAddUnconditional(lhs, rhs, res, /*is_64bit=*/false);
      break;
    }
    case Rv64LazyFlagOp::kSub64: {
      ScopedTemp res(&reg_cache_);
      as_.Sub(res, lhs, rhs);
      EmitPackNzcvSubUnconditional(lhs, rhs, res, /*is_64bit=*/true);
      break;
    }
    case Rv64LazyFlagOp::kSub32: {
      ScopedTemp res(&reg_cache_);
      as_.Subw(res, lhs, rhs);
      EmitZext32(res, res);
      EmitPackNzcvSubUnconditional(lhs, rhs, res, /*is_64bit=*/false);
      break;
    }
    case Rv64LazyFlagOp::kLogic64:
      EmitPackNzcvLogicUnconditional(lhs, /*is_64bit=*/true);
      break;
    case Rv64LazyFlagOp::kLogic32:
      EmitPackNzcvLogicUnconditional(lhs, /*is_64bit=*/false);
      break;
    case Rv64LazyFlagOp::kFpOrd: {
      // Ordered FP compare: eq (rhs) -> Z|C, lt (lhs) -> N, else (gt) -> C.
      //   C = !lt, Z = eq, N = lt, V = 0
      ScopedTemp flags(&reg_cache_);
      Register scr = Rv64RegisterCache::kScratchReg;
      as_.Xori(flags, lhs, 1);
      as_.Slli(flags, flags, kFlagCBit);
      as_.Slli(scr, rhs, kFlagZBit);
      as_.Or(flags, flags, scr);
      as_.Slli(scr, lhs, kFlagNBit);
      as_.Or(flags, flags, scr);
      as_.Sh(flags, {.base = Rv64RegisterCache::kStateReg,
                     .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
      break;
    }
    case Rv64LazyFlagOp::kNone:
      return;
  }
  as_.Mv(Rv64RegisterCache::kLazyFlagOpReg, as_.zero);
}

void LiteTranslator::MaterializeLazyFlags() {
  if (lazy_flag_op_ == Rv64LazyFlagOp::kNone) {
    return;
  }
  EmitMaterializeLazyFlagsForOp(lazy_flag_op_);
  lazy_flag_op_ = Rv64LazyFlagOp::kNone;
}

void LiteTranslator::EmitEvalLazyCondition(Register dst, Rv64LazyFlagOp op, Condition cond) {
  if (cond == Condition::kAl || cond == Condition::kNv) {
    as_.Li(dst, int64_t{1});
    return;
  }
  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
  Register scr = Rv64RegisterCache::kScratchReg;

  if (op == Rv64LazyFlagOp::kFpOrd) {
    // Ordered FP compare: lhs = lt (0/1), rhs = eq (0/1), gt = !(lt | eq).
    //   N = lt, Z = eq, C = !lt, V = 0
    switch (cond) {
      case Condition::kEq:
        as_.Mv(dst, rhs);
        return;
      case Condition::kNe:
        as_.Xori(dst, rhs, 1);
        return;
      case Condition::kMi:
      case Condition::kLt:
      case Condition::kCc:
        as_.Mv(dst, lhs);
        return;
      case Condition::kPl:
      case Condition::kGe:
      case Condition::kCs:
        as_.Xori(dst, lhs, 1);
        return;
      case Condition::kHi:
      case Condition::kGt:
        as_.Or(dst, lhs, rhs);
        as_.Seqz(dst, dst);
        return;
      case Condition::kLs:
      case Condition::kLe:
        as_.Or(dst, lhs, rhs);
        return;
      case Condition::kVs:
        as_.Li(dst, int64_t{0});
        return;
      case Condition::kVc:
      case Condition::kAl:
      case Condition::kNv:
        as_.Li(dst, int64_t{1});
        return;
    }
  }

  if (op == Rv64LazyFlagOp::kSub64 || op == Rv64LazyFlagOp::kSub32) {
    bool is_64 = (op == Rv64LazyFlagOp::kSub64);
    switch (cond) {
      case Condition::kEq:
        as_.Xor(dst, lhs, rhs);
        as_.Seqz(dst, dst);
        return;
      case Condition::kNe:
        as_.Xor(dst, lhs, rhs);
        as_.Snez(dst, dst);
        return;
      case Condition::kCs:
        as_.Sltu(dst, lhs, rhs);
        as_.Xori(dst, dst, 1);
        return;
      case Condition::kCc:
        as_.Sltu(dst, lhs, rhs);
        return;
      case Condition::kHi:
        as_.Sltu(dst, rhs, lhs);
        return;
      case Condition::kLs:
        as_.Sltu(dst, rhs, lhs);
        as_.Xori(dst, dst, 1);
        return;
      case Condition::kGe:
      case Condition::kLt:
      case Condition::kGt:
      case Condition::kLe: {
        Register sl = lhs;
        Register sr = rhs;
        if (!is_64) {
          ScopedTemp sl_tmp(&reg_cache_);
          ScopedTemp sr_tmp(&reg_cache_);
          EmitSext32(sl_tmp, lhs);
          EmitSext32(sr_tmp, rhs);
          if (cond == Condition::kGe) {
            as_.Slt(dst, sl_tmp, sr_tmp);
            as_.Xori(dst, dst, 1);
          } else if (cond == Condition::kLt) {
            as_.Slt(dst, sl_tmp, sr_tmp);
          } else if (cond == Condition::kGt) {
            as_.Slt(dst, sr_tmp, sl_tmp);
          } else {
            as_.Slt(dst, sr_tmp, sl_tmp);
            as_.Xori(dst, dst, 1);
          }
          return;
        }
        if (cond == Condition::kGe) {
          as_.Slt(dst, sl, sr);
          as_.Xori(dst, dst, 1);
        } else if (cond == Condition::kLt) {
          as_.Slt(dst, sl, sr);
        } else if (cond == Condition::kGt) {
          as_.Slt(dst, sr, sl);
        } else {
          as_.Slt(dst, sr, sl);
          as_.Xori(dst, dst, 1);
        }
        return;
      }
      case Condition::kMi:
        if (is_64) {
          as_.Sub(dst, lhs, rhs);
        } else {
          as_.Subw(dst, lhs, rhs);
        }
        as_.Srli(dst, dst, 63);
        return;
      case Condition::kPl:
        if (is_64) {
          as_.Sub(dst, lhs, rhs);
        } else {
          as_.Subw(dst, lhs, rhs);
        }
        as_.Srli(dst, dst, 63);
        as_.Xori(dst, dst, 1);
        return;
      case Condition::kVs:
      case Condition::kVc:
        if (is_64) {
          as_.Sub(scr, lhs, rhs);
        } else {
          as_.Subw(scr, lhs, rhs);
        }
        as_.Xor(scr, lhs, scr);
        as_.Xor(dst, lhs, rhs);
        as_.And(dst, dst, scr);
        as_.Srli(dst, dst, is_64 ? 63 : 31);
        if (!is_64) {
          as_.Andi(dst, dst, 1);
        }
        if (cond == Condition::kVc) {
          as_.Xori(dst, dst, 1);
        }
        return;
      case Condition::kAl:
      case Condition::kNv:
        as_.Li(dst, int64_t{1});
        return;
    }
  }

  if (op == Rv64LazyFlagOp::kLogic64 || op == Rv64LazyFlagOp::kLogic32) {
    bool is_64 = (op == Rv64LazyFlagOp::kLogic64);
    switch (cond) {
      case Condition::kEq:
        as_.Seqz(dst, lhs);
        return;
      case Condition::kNe:
        as_.Snez(dst, lhs);
        return;
      case Condition::kCs:
      case Condition::kVs:
      case Condition::kHi:
        as_.Li(dst, int64_t{0});
        return;
      case Condition::kCc:
      case Condition::kVc:
      case Condition::kLs:
        as_.Li(dst, int64_t{1});
        return;
      case Condition::kMi:
      case Condition::kLt:
        as_.Srli(dst, lhs, is_64 ? 63 : 31);
        return;
      case Condition::kPl:
      case Condition::kGe:
        as_.Srli(dst, lhs, is_64 ? 63 : 31);
        as_.Xori(dst, dst, 1);
        return;
      case Condition::kGt:
        if (is_64) {
          as_.Slt(dst, as_.zero, lhs);
        } else {
          EmitSext32(scr, lhs);
          as_.Slt(dst, as_.zero, scr);
        }
        return;
      case Condition::kLe:
        if (is_64) {
          as_.Slt(dst, as_.zero, lhs);
        } else {
          EmitSext32(scr, lhs);
          as_.Slt(dst, as_.zero, scr);
        }
        as_.Xori(dst, dst, 1);
        return;
      case Condition::kAl:
      case Condition::kNv:
        as_.Li(dst, int64_t{1});
        return;
    }
  }

  // kAdd64 / kAdd32.
  bool is_64 = (op == Rv64LazyFlagOp::kAdd64);
  switch (cond) {
    case Condition::kEq:
      if (is_64) {
        as_.Add(dst, lhs, rhs);
      } else {
        as_.Addw(dst, lhs, rhs);
      }
      as_.Seqz(dst, dst);
      return;
    case Condition::kNe:
      if (is_64) {
        as_.Add(dst, lhs, rhs);
      } else {
        as_.Addw(dst, lhs, rhs);
      }
      as_.Snez(dst, dst);
      return;
    case Condition::kMi:
      if (is_64) {
        as_.Add(dst, lhs, rhs);
      } else {
        as_.Addw(dst, lhs, rhs);
      }
      as_.Srli(dst, dst, 63);
      return;
    case Condition::kPl:
      if (is_64) {
        as_.Add(dst, lhs, rhs);
      } else {
        as_.Addw(dst, lhs, rhs);
      }
      as_.Srli(dst, dst, 63);
      as_.Xori(dst, dst, 1);
      return;
    case Condition::kCs:
    case Condition::kCc:
      as_.Add(dst, lhs, rhs);
      if (is_64) {
        as_.Sltu(dst, dst, lhs);
      } else {
        as_.Srli(dst, dst, 32);
      }
      if (cond == Condition::kCc) {
        as_.Xori(dst, dst, 1);
      }
      return;
    case Condition::kHi:
    case Condition::kLs:
      as_.Add(scr, lhs, rhs);
      if (is_64) {
        as_.Sltu(dst, scr, lhs);
        as_.Snez(scr, scr);
      } else {
        as_.Srli(dst, scr, 32);
        as_.Addw(scr, scr, as_.zero);
        as_.Snez(scr, scr);
      }
      as_.And(dst, dst, scr);
      if (cond == Condition::kLs) {
        as_.Xori(dst, dst, 1);
      }
      return;
    case Condition::kVs:
    case Condition::kVc: {
      ScopedTemp res(&reg_cache_);
      if (is_64) {
        as_.Add(res, lhs, rhs);
      } else {
        as_.Addw(res, lhs, rhs);
      }
      as_.Xor(dst, lhs, res);
      as_.Xor(scr, rhs, res);
      as_.And(dst, dst, scr);
      as_.Srli(dst, dst, is_64 ? 63 : 31);
      if (!is_64) {
        as_.Andi(dst, dst, 1);
      }
      if (cond == Condition::kVc) {
        as_.Xori(dst, dst, 1);
      }
      return;
    }
    case Condition::kLt:
    case Condition::kGe: {
      ScopedTemp res(&reg_cache_);
      if (is_64) {
        as_.Add(res, lhs, rhs);
      } else {
        as_.Addw(res, lhs, rhs);
      }
      as_.Xor(dst, lhs, res);
      as_.Xor(scr, rhs, res);
      as_.And(dst, dst, scr);
      as_.Xor(dst, dst, res);
      as_.Srli(dst, dst, is_64 ? 63 : 31);
      if (!is_64) {
        as_.Andi(dst, dst, 1);
      }
      if (cond == Condition::kGe) {
        as_.Xori(dst, dst, 1);
      }
      return;
    }
    case Condition::kGt:
    case Condition::kLe: {
      ScopedTemp res(&reg_cache_);
      if (is_64) {
        as_.Add(res, lhs, rhs);
      } else {
        as_.Addw(res, lhs, rhs);
      }
      as_.Xor(dst, lhs, res);
      as_.Xor(scr, rhs, res);
      as_.And(dst, dst, scr);
      as_.Xor(dst, dst, res);
      as_.Srli(dst, dst, is_64 ? 63 : 31);
      if (!is_64) {
        as_.Andi(dst, dst, 1);
      }
      as_.Seqz(scr, res);
      as_.Or(dst, dst, scr);
      if (cond == Condition::kGt) {
        as_.Xori(dst, dst, 1);
      }
      return;
    }
    case Condition::kAl:
    case Condition::kNv:
      as_.Li(dst, int64_t{1});
      return;
  }
}

void LiteTranslator::EmitBranchOnLazyCondition(Rv64LazyFlagOp op,
                                               Condition cond,
                                               bool invert,
                                               const Asm::Label& target) {
  if (cond == Condition::kAl || cond == Condition::kNv) {
    if (!invert) {
      as_.Jal(as_.zero, target);
    }
    return;
  }
  if (invert) {
    cond = InvertCondition(cond);
  }

  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
  Register scr = Rv64RegisterCache::kScratchReg;

  if (op == Rv64LazyFlagOp::kFpOrd) {
    // Ordered FP compare: lhs = lt (0/1), rhs = eq (0/1), gt = !(lt | eq).
    //   N = lt, Z = eq, C = !lt, V = 0
    switch (cond) {
      case Condition::kEq:
        as_.Bnez(rhs, target);
        return;
      case Condition::kNe:
        as_.Beqz(rhs, target);
        return;
      case Condition::kMi:
      case Condition::kLt:
      case Condition::kCc:
        as_.Bnez(lhs, target);
        return;
      case Condition::kPl:
      case Condition::kGe:
      case Condition::kCs:
        as_.Beqz(lhs, target);
        return;
      case Condition::kHi:
      case Condition::kGt:
        as_.Or(scr, lhs, rhs);
        as_.Beqz(scr, target);
        return;
      case Condition::kLs:
      case Condition::kLe:
        as_.Or(scr, lhs, rhs);
        as_.Bnez(scr, target);
        return;
      case Condition::kVs:
        return;  // Never taken (V == 0).
      case Condition::kVc:
      case Condition::kAl:
      case Condition::kNv:
        as_.Jal(as_.zero, target);
        return;
    }
  }

  if (op == Rv64LazyFlagOp::kSub64 || op == Rv64LazyFlagOp::kSub32) {
    bool is_64 = (op == Rv64LazyFlagOp::kSub64);
    switch (cond) {
      case Condition::kEq:
        as_.Beq(lhs, rhs, target);
        return;
      case Condition::kNe:
        as_.Bne(lhs, rhs, target);
        return;
      case Condition::kCs:
        as_.Bgeu(lhs, rhs, target);
        return;
      case Condition::kCc:
        as_.Bltu(lhs, rhs, target);
        return;
      case Condition::kHi:
        as_.Bltu(rhs, lhs, target);
        return;
      case Condition::kLs:
        as_.Bgeu(rhs, lhs, target);
        return;
      case Condition::kGe:
      case Condition::kLt:
      case Condition::kGt:
      case Condition::kLe: {
        if (!is_64) {
          ScopedTemp sl(&reg_cache_);
          ScopedTemp sr(&reg_cache_);
          EmitSext32(sl, lhs);
          EmitSext32(sr, rhs);
          if (cond == Condition::kGe) {
            as_.Bge(sl, sr, target);
          } else if (cond == Condition::kLt) {
            as_.Blt(sl, sr, target);
          } else if (cond == Condition::kGt) {
            as_.Blt(sr, sl, target);
          } else {
            as_.Bge(sr, sl, target);
          }
          return;
        }
        if (cond == Condition::kGe) {
          as_.Bge(lhs, rhs, target);
        } else if (cond == Condition::kLt) {
          as_.Blt(lhs, rhs, target);
        } else if (cond == Condition::kGt) {
          as_.Blt(rhs, lhs, target);
        } else {
          as_.Bge(rhs, lhs, target);
        }
        return;
      }
      case Condition::kMi:
        if (is_64) {
          as_.Sub(scr, lhs, rhs);
        } else {
          as_.Subw(scr, lhs, rhs);
        }
        as_.Bltz(scr, target);
        return;
      case Condition::kPl:
        if (is_64) {
          as_.Sub(scr, lhs, rhs);
        } else {
          as_.Subw(scr, lhs, rhs);
        }
        as_.Bgez(scr, target);
        return;
      case Condition::kVs:
      case Condition::kVc: {
        ScopedTemp tmp(&reg_cache_);
        if (is_64) {
          as_.Sub(scr, lhs, rhs);
        } else {
          as_.Subw(scr, lhs, rhs);
        }
        as_.Xor(scr, lhs, scr);
        as_.Xor(tmp, lhs, rhs);
        as_.And(scr, scr, tmp);
        if (!is_64) {
          EmitSext32(scr, scr);
        }
        if (cond == Condition::kVs) {
          as_.Bltz(scr, target);
        } else {
          as_.Bgez(scr, target);
        }
        return;
      }
      case Condition::kAl:
      case Condition::kNv:
        as_.Jal(as_.zero, target);
        return;
    }
  }

  if (op == Rv64LazyFlagOp::kLogic64 || op == Rv64LazyFlagOp::kLogic32) {
    bool is_64 = (op == Rv64LazyFlagOp::kLogic64);
    switch (cond) {
      case Condition::kEq:
        as_.Beqz(lhs, target);
        return;
      case Condition::kNe:
        as_.Bnez(lhs, target);
        return;
      case Condition::kCs:
      case Condition::kVs:
      case Condition::kHi:
        return;  // Never taken.
      case Condition::kCc:
      case Condition::kVc:
      case Condition::kLs:
        as_.Jal(as_.zero, target);
        return;
      case Condition::kMi:
      case Condition::kLt:
        if (is_64) {
          as_.Bltz(lhs, target);
        } else {
          EmitSext32(scr, lhs);
          as_.Bltz(scr, target);
        }
        return;
      case Condition::kPl:
      case Condition::kGe:
        if (is_64) {
          as_.Bgez(lhs, target);
        } else {
          EmitSext32(scr, lhs);
          as_.Bgez(scr, target);
        }
        return;
      case Condition::kGt:
        if (is_64) {
          as_.Blt(as_.zero, lhs, target);
        } else {
          EmitSext32(scr, lhs);
          as_.Blt(as_.zero, scr, target);
        }
        return;
      case Condition::kLe:
        if (is_64) {
          as_.Bge(as_.zero, lhs, target);
        } else {
          EmitSext32(scr, lhs);
          as_.Bge(as_.zero, scr, target);
        }
        return;
      case Condition::kAl:
      case Condition::kNv:
        as_.Jal(as_.zero, target);
        return;
    }
  }

  // kAdd64 / kAdd32.
  bool is_64 = (op == Rv64LazyFlagOp::kAdd64);
  switch (cond) {
    case Condition::kEq:
      if (is_64) {
        as_.Add(scr, lhs, rhs);
      } else {
        as_.Addw(scr, lhs, rhs);
      }
      as_.Beqz(scr, target);
      return;
    case Condition::kNe:
      if (is_64) {
        as_.Add(scr, lhs, rhs);
      } else {
        as_.Addw(scr, lhs, rhs);
      }
      as_.Bnez(scr, target);
      return;
    case Condition::kMi:
      if (is_64) {
        as_.Add(scr, lhs, rhs);
      } else {
        as_.Addw(scr, lhs, rhs);
      }
      as_.Bltz(scr, target);
      return;
    case Condition::kPl:
      if (is_64) {
        as_.Add(scr, lhs, rhs);
      } else {
        as_.Addw(scr, lhs, rhs);
      }
      as_.Bgez(scr, target);
      return;
    case Condition::kCs:
      as_.Add(scr, lhs, rhs);
      if (is_64) {
        as_.Bltu(scr, lhs, target);
      } else {
        as_.Srli(scr, scr, 32);
        as_.Bnez(scr, target);
      }
      return;
    case Condition::kCc:
      as_.Add(scr, lhs, rhs);
      if (is_64) {
        as_.Bgeu(scr, lhs, target);
      } else {
        as_.Srli(scr, scr, 32);
        as_.Beqz(scr, target);
      }
      return;
    default: {
      ScopedTemp cond_val(&reg_cache_);
      EmitEvalLazyCondition(cond_val, op, cond);
      as_.Bnez(cond_val, target);
      return;
    }
  }
}

// Evaluates ARM64 condition `cond` into `dst` (0 or 1).
// Uses register-held lazy flags directly when active; otherwise reads canonical
// 0xC101 `cpu.flags`.
void LiteTranslator::EmitEvalCondition(Register dst, Condition cond) {
  if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
    EmitEvalLazyCondition(dst, lazy_flag_op_, cond);
    return;
  }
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

void LiteTranslator::EmitPackNzcvAddUnconditional(Register lhs,
                                                  Register rhs,
                                                  Register res,
                                                  bool is_64bit) {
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

void LiteTranslator::EmitPackNzcvAdd(Register lhs, Register rhs, Register res, bool is_64bit) {
  if (!flags_live_) {
    return;
  }
  EmitPackNzcvAddUnconditional(lhs, rhs, res, is_64bit);
}

void LiteTranslator::EmitPackNzcvSubUnconditional(Register lhs,
                                                  Register rhs,
                                                  Register res,
                                                  bool is_64bit) {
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

void LiteTranslator::EmitPackNzcvSub(Register lhs, Register rhs, Register res, bool is_64bit) {
  if (!flags_live_) {
    return;
  }
  EmitPackNzcvSubUnconditional(lhs, rhs, res, is_64bit);
}

void LiteTranslator::EmitPackNzcvLogicUnconditional(Register res, bool is_64bit) {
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

void LiteTranslator::EmitPackNzcvLogic(Register res, bool is_64bit) {
  if (!flags_live_) {
    return;
  }
  EmitPackNzcvLogicUnconditional(res, is_64bit);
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
    if (set_flags) {
      DiscardLazyFlags();
    }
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

  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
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
    SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32, lhs, rhs);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs);
    } else {
      as_.Addw(res, lhs, rhs);
      EmitZext32(res, res);
    }
    SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32, lhs, rhs);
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

void LiteTranslator::EmitMaterializePendingCompare(const PendingCompare& cmp) {
  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
  if (cmp.is_64bit) {
    if (lhs != cmp.lhs) as_.Mv(lhs, cmp.lhs);
    if (cmp.has_imm) {
      as_.Li(rhs, static_cast<int64_t>(static_cast<uint64_t>(cmp.imm)));
    } else if (rhs != cmp.rhs) {
      as_.Mv(rhs, cmp.rhs);
    }
  } else {
    if (cmp.lhs_zext32) {
      if (lhs != cmp.lhs) as_.Mv(lhs, cmp.lhs);
    } else {
      EmitZext32(lhs, cmp.lhs);
    }
    if (cmp.has_imm) {
      as_.Li(rhs, static_cast<int64_t>(static_cast<uint64_t>(cmp.imm)));
    } else if (cmp.rhs_zext32) {
      if (rhs != cmp.rhs) as_.Mv(rhs, cmp.rhs);
    } else {
      EmitZext32(rhs, cmp.rhs);
    }
  }
  Rv64LazyFlagOp op = cmp.is_sub ? (cmp.is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32)
                                 : (cmp.is_64bit ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32);
  SetLazyFlags(op, lhs, rhs);
}

void LiteTranslator::EmitBranchOnCompare(const PendingCompare& cmp,
                                         Condition cond,
                                         const Asm::Label& target) {
  if (cmp.is_sub &&
      (cond == Condition::kEq || cond == Condition::kNe || cond == Condition::kCs ||
       cond == Condition::kCc || cond == Condition::kHi || cond == Condition::kLs ||
       cond == Condition::kGe || cond == Condition::kLt || cond == Condition::kGt ||
       cond == Condition::kLe)) {
    Register lhs = cmp.lhs;
    Register rhs = cmp.rhs;
    const bool is_unsigned =
        (cond == Condition::kCs || cond == Condition::kCc || cond == Condition::kHi ||
         cond == Condition::kLs);
    const bool is_eq = (cond == Condition::kEq || cond == Condition::kNe);

    if (cmp.has_imm) {
      if (cmp.imm == 0) {
        rhs = as_.zero;
      } else {
        rhs = Rv64RegisterCache::kScratchReg;
        as_.Li(rhs, static_cast<int64_t>(static_cast<uint64_t>(cmp.imm)));
      }
    } else if (!cmp.is_64bit && !cmp.rhs_zext32 && (is_unsigned || is_eq)) {
      rhs = Rv64RegisterCache::kScratchReg;
      EmitZext32(rhs, cmp.rhs);
    }

    if (!cmp.is_64bit) {
      if (is_unsigned || is_eq) {
        if (!cmp.lhs_zext32) {
          lhs = Rv64RegisterCache::kLazyFlagLhsReg;
          EmitZext32(lhs, cmp.lhs);
        }
      } else {
        // Signed 32-bit compare: sign-extend into lazy scratch regs (safe since flags dead).
        lhs = Rv64RegisterCache::kLazyFlagLhsReg;
        EmitSext32(lhs, cmp.lhs);
        if (cmp.has_imm) {
          rhs = Rv64RegisterCache::kLazyFlagRhsReg;
          as_.Li(rhs, static_cast<int64_t>(static_cast<int32_t>(cmp.imm)));
        } else {
          rhs = Rv64RegisterCache::kLazyFlagRhsReg;
          EmitSext32(rhs, cmp.rhs);
        }
      }
    }

    switch (cond) {
      case Condition::kEq:
        as_.Beq(lhs, rhs, target);
        return;
      case Condition::kNe:
        as_.Bne(lhs, rhs, target);
        return;
      case Condition::kCs:
        as_.Bgeu(lhs, rhs, target);
        return;
      case Condition::kCc:
        as_.Bltu(lhs, rhs, target);
        return;
      case Condition::kHi:
        as_.Bltu(rhs, lhs, target);
        return;
      case Condition::kLs:
        as_.Bgeu(rhs, lhs, target);
        return;
      case Condition::kGe:
        as_.Bge(lhs, rhs, target);
        return;
      case Condition::kLt:
        as_.Blt(lhs, rhs, target);
        return;
      case Condition::kGt:
        as_.Blt(rhs, lhs, target);
        return;
      case Condition::kLe:
        as_.Bge(rhs, lhs, target);
        return;
      default:
        break;
    }
  }

  EmitMaterializePendingCompare(cmp);
  EmitBranchOnLazyCondition(lazy_flag_op_, cond, /*invert=*/false, target);
}

void LiteTranslator::CompareImm(bool is_64bit, Register src, uint32_t imm) {
  if (!flags_live_) {
    DiscardLazyFlags();
    return;
  }
  uint32_t insn = 0;
  std::memcpy(&insn, ToHostAddr<const void>(pc_), sizeof(insn));
  bool is_sub = ((insn >> 30) & 1u) != 0;
  uint32_t real_imm = is_sub ? imm : (0u - imm);

  if (is_sub && params_.enable_reg_mapping && !reg_cache_.IsTemp(src) &&
      (((pc_ + 4) & 0xfffu) != 0)) {
    uint32_t next_insn = 0;
    std::memcpy(&next_insn, ToHostAddr<const void>(pc_ + 4), sizeof(next_insn));
    if ((next_insn & 0xff00'0010u) == 0x5400'0000u) {
      pending_cmp_ = PendingCompare{
          .valid = true,
          .is_64bit = is_64bit,
          .is_sub = true,
          .has_imm = true,
          .imm = real_imm,
          .lhs = src,
          .rhs = as_.zero,
          .lhs_zext32 = reg_cache_.IsHostRegZext32(src),
          .rhs_zext32 = true,
      };
      return;
    }
  }

  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
  if (is_64bit || reg_cache_.IsHostRegZext32(src)) {
    as_.Mv(lhs, src);
  } else {
    EmitZext32(lhs, src);
  }
  as_.Li(rhs, static_cast<int64_t>(static_cast<uint64_t>(real_imm)));
  Rv64LazyFlagOp op = is_sub ? (is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32)
                             : (is_64bit ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32);
  SetLazyFlags(op, lhs, rhs);
}

void LiteTranslator::CompareReg(bool is_64bit, Register src1, Register src2) {
  if (!flags_live_) {
    DiscardLazyFlags();
    return;
  }
  if (params_.enable_reg_mapping && !reg_cache_.IsTemp(src1) && !reg_cache_.IsTemp(src2) &&
      (((pc_ + 4) & 0xfffu) != 0)) {
    uint32_t next_insn = 0;
    std::memcpy(&next_insn, ToHostAddr<const void>(pc_ + 4), sizeof(next_insn));
    if ((next_insn & 0xff00'0010u) == 0x5400'0000u) {
      pending_cmp_ = PendingCompare{
          .valid = true,
          .is_64bit = is_64bit,
          .is_sub = true,
          .has_imm = false,
          .imm = 0,
          .lhs = src1,
          .rhs = src2,
          .lhs_zext32 = reg_cache_.IsHostRegZext32(src1),
          .rhs_zext32 = reg_cache_.IsHostRegZext32(src2),
      };
      return;
    }
  }

  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs = Rv64RegisterCache::kLazyFlagRhsReg;
  if (is_64bit) {
    as_.Mv(lhs, src1);
    as_.Mv(rhs, src2);
  } else {
    if (reg_cache_.IsHostRegZext32(src1)) {
      as_.Mv(lhs, src1);
    } else {
      EmitZext32(lhs, src1);
    }
    if (reg_cache_.IsHostRegZext32(src2)) {
      as_.Mv(rhs, src2);
    } else {
      EmitZext32(rhs, src2);
    }
  }
  SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32, lhs, rhs);
}

void LiteTranslator::TestBits(bool is_64bit, Register src, uint64_t imm) {
  if (!flags_live_) {
    DiscardLazyFlags();
    return;
  }
  Register res = Rv64RegisterCache::kLazyFlagLhsReg;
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
  SetLazyLogicFlags(is_64bit ? Rv64LazyFlagOp::kLogic64 : Rv64LazyFlagOp::kLogic32, res);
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
    if (flags_live_) {
      SetLazyLogicFlags(is_64bit ? Rv64LazyFlagOp::kLogic64 : Rv64LazyFlagOp::kLogic32, res);
    } else {
      DiscardLazyFlags();
    }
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
  const bool both_zext = !is_64bit && !invert && shift_amount == 0 &&
                         reg_cache_.IsHostRegZext32(src1) &&
                         reg_cache_.IsHostRegZext32(src2);
  Register res = (opcode == LogicalShiftedRegOpcode::kAnds && flags_live_)
                     ? reg_cache_.AllocTemp()
                     : AllocAluDst();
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
    if (skip_zext32_) {
      // Backward W32-only liveness proves the next consumer ignores bits [63:32].
      reg_cache_.ClearHostRegZext32(res);
    } else if (both_zext) {
      reg_cache_.MarkHostRegZext32(res);
    } else {
      EmitZext32(res, res);
    }
  }
  if (opcode == LogicalShiftedRegOpcode::kAnds) {
    if (flags_live_) {
      SetLazyLogicFlags(is_64bit ? Rv64LazyFlagOp::kLogic64 : Rv64LazyFlagOp::kLogic32, res);
    } else {
      DiscardLazyFlags();
    }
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
  // Zba peephole combine: ADD Xd, Xn, Xm, LSL #{1,2,3} -> sh{1,2,3}add Xd, Xm, Xn.
  if (!is_sub && is_64bit && (!set_flags || !flags_live_) && shift_type == ShiftType::kLsl &&
      shift_amount >= 1 && shift_amount <= 3 &&
      device_arch_info::GetRiscv64Capabilities().has_zba) {
    if (set_flags) {
      DiscardLazyFlags();
    }
    Register res = AllocAluDst();
    if (shift_amount == 1) {
      as_.Sh1add(res, src2, src1);
    } else if (shift_amount == 2) {
      as_.Sh2add(res, src2, src1);
    } else {
      as_.Sh3add(res, src2, src1);
    }
    return res;
  }

  const bool need_flags = (set_flags && flags_live_);
  Register res = need_flags ? reg_cache_.AllocTemp() : AllocAluDst();
  Register rhs = src2;
  if (shift_amount == 0) {
    if (!is_64bit && need_flags && !reg_cache_.IsHostRegZext32(src2)) {
      rhs = Rv64RegisterCache::kScratchReg;
      EmitZext32(rhs, src2);
    }
  } else if (is_64bit) {
    rhs = Rv64RegisterCache::kScratchReg;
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
    rhs = Rv64RegisterCache::kScratchReg;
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
    if (need_flags) {
      EmitZext32(rhs, rhs);
    }
  }

  if (!set_flags || !flags_live_) {
    if (set_flags) {
      DiscardLazyFlags();
    }
    if (is_sub) {
      if (is_64bit) {
        as_.Sub(res, src1, rhs);
      } else {
        as_.Subw(res, src1, rhs);
        if (skip_zext32_) {
          reg_cache_.ClearHostRegZext32(res);
        } else {
          EmitZext32(res, res);
        }
      }
    } else {
      if (is_64bit) {
        as_.Add(res, src1, rhs);
      } else {
        as_.Addw(res, src1, rhs);
        if (skip_zext32_) {
          reg_cache_.ClearHostRegZext32(res);
        } else {
          EmitZext32(res, res);
        }
      }
    }
    return res;
  }

  // Flag-setting path: save zero-extended operands into dedicated lazy-flag regs.
  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs_saved = Rv64RegisterCache::kLazyFlagRhsReg;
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
    SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32, lhs, rhs_saved);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs_saved);
    } else {
      as_.Addw(res, lhs, rhs_saved);
      EmitZext32(res, res);
    }
    SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32, lhs, rhs_saved);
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
    if (set_flags) {
      DiscardLazyFlags();
    }
    if (is_sub) {
      if (is_64bit) {
        as_.Sub(res, src1, rhs);
      } else {
        as_.Subw(res, src1, rhs);
        if (skip_zext32_) {
          reg_cache_.ClearHostRegZext32(res);
        } else {
          EmitZext32(res, res);
        }
      }
    } else {
      if (is_64bit) {
        as_.Add(res, src1, rhs);
      } else {
        as_.Addw(res, src1, rhs);
        if (skip_zext32_) {
          reg_cache_.ClearHostRegZext32(res);
        } else {
          EmitZext32(res, res);
        }
      }
    }
    return res;
  }

  Register lhs = Rv64RegisterCache::kLazyFlagLhsReg;
  Register rhs_saved = Rv64RegisterCache::kLazyFlagRhsReg;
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
    SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32, lhs, rhs_saved);
  } else {
    if (is_64bit) {
      as_.Add(res, lhs, rhs_saved);
    } else {
      as_.Addw(res, lhs, rhs_saved);
      EmitZext32(res, res);
    }
    SetLazyFlags(is_64bit ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32, lhs, rhs_saved);
  }
  return res;
}

LiteTranslator::Register LiteTranslator::AddSubWithCarry(Register src1,
                                                         Register src2,
                                                         bool is_64bit,
                                                         bool is_sub,
                                                         bool set_flags) {
  // Materialize any pending lazy flags before reading C (and before allocating
  // local temps, preserving the 6-register scratch pool invariant).
  MaterializeLazyFlags();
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
  if (src_n == src_m && lsb != 0) {
    // ROR #lsb using Zbb directly into dst!
    Register dst = AllocAluDst();
    if (is_64bit) {
      as_.Rori(dst, src_m, lsb);
    } else {
      as_.Roriw(dst, src_m, lsb);
      if (skip_zext32_) {
        reg_cache_.ClearHostRegZext32(dst);
      } else {
        EmitZext32(dst, dst);
      }
    }
    return dst;
  }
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
      if (skip_zext32_) {
        reg_cache_.ClearHostRegZext32(dst);
      } else {
        EmitZext32(dst, dst);
      }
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
  if (device_arch_info::GetRiscv64Capabilities().has_zicond) {
    // Evaluate condition BEFORE allocating dst/false_val so peak temp usage stays <= 5.
    ScopedTemp cond_reg(&reg_cache_);
    EmitEvalCondition(cond_reg, cond);
    Register dst = reg_cache_.AllocTemp();
    ScopedTemp false_val(&reg_cache_);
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
  Register dst = reg_cache_.AllocTemp();

  if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
    // Fuse directly into native RV64 branch without packing NZCV.
    EmitBranchOnLazyCondition(lazy_flag_op_, cond, /*invert=*/true, *take_false);
  } else {
    EmitEvalCondition(dst, cond);
    as_.Beqz(dst, *take_false);
  }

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
    DiscardLazyFlags();
    return;
  }
  MaterializeLazyFlags();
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
  Register addr = base;
  int32_t disp0 = 0;
  int32_t disp1 = static_cast<int32_t>(scale);
  if (offset >= -2048 && offset + static_cast<int64_t>(scale) <= 2047) {
    disp0 = static_cast<int32_t>(offset);
    disp1 = static_cast<int32_t>(offset + scale);
  } else {
    addr = Rv64RegisterCache::kScratchReg;
    EmitComputeAddress(addr, base, offset);
  }

  ScopedTemp v1(&reg_cache_);
  ScopedTemp v2(&reg_cache_);
  as_.SetRecoveryPoint(MakeRecoveryLabel());
  if (size == LoadStoreSize::k64bit) {
    as_.Ld(v1, {.base = addr, .disp = disp0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Ld(v2, {.base = addr, .disp = disp1});
  } else if (is_signed) {
    as_.Lw(v1, {.base = addr, .disp = disp0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Lw(v2, {.base = addr, .disp = disp1});
  } else {
    as_.Lwu(v1, {.base = addr, .disp = disp0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Lwu(v2, {.base = addr, .disp = disp1});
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
  Register addr = base;
  int32_t disp0 = 0;
  int32_t disp1 = static_cast<int32_t>(scale);
  if (offset >= -2048 && offset + static_cast<int64_t>(scale) <= 2047) {
    disp0 = static_cast<int32_t>(offset);
    disp1 = static_cast<int32_t>(offset + scale);
  } else {
    addr = Rv64RegisterCache::kScratchReg;
    EmitComputeAddress(addr, base, offset);
  }

  as_.SetRecoveryPoint(MakeRecoveryLabel());
  if (size == LoadStoreSize::k64bit) {
    as_.Sd(data1, {.base = addr, .disp = disp0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Sd(data2, {.base = addr, .disp = disp1});
  } else {
    as_.Sw(data1, {.base = addr, .disp = disp0});
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Sw(data2, {.base = addr, .disp = disp1});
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
    const bool elide_acquire_fence =
        (mem_ordering_ == MemOrderingTag::kNoFence || mem_ordering_ == MemOrderingTag::kHardwareTso);
    if (!elide_acquire_fence && device_arch_info::GetRiscv64Capabilities().has_zalasr) {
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
      if (!elide_acquire_fence) {
        as_.Fence(0b1111, 0b1111);
      }
    }
    if (args.rt != 31) {
      SetReg(args.rt, dst);
    }
    return;
  }

  if (args.op == Op::kStlr) {
    Register val = (args.rt == 31) ? as_.zero : GetReg(args.rt);
    if (mem_ordering_ == MemOrderingTag::kNoFence) {
      // Proven non-escaping private stack slot in RVWMO mode: NO_FENCE.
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
    } else if (device_arch_info::GetRiscv64Capabilities().has_zalasr) {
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
      // Under hardware TSO (Ssdtso/Ztso), prior loads/stores are already ordered
      // before this store, so elide the leading fence; keep trailing fence for
      // RCsc Store->Load ordering before subsequent LDAR.
      if (mem_ordering_ != MemOrderingTag::kHardwareTso) {
        as_.Fence(0b1111, 0b1111);
      }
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
    if (mem_ordering_ == MemOrderingTag::kNoFence || (!args.acquire && !args.release)) {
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
