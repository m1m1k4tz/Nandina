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

#include "berberis/base/checks.h"
#include "berberis/base/host_rva23_caps.h"
#include "berberis/guest_state/guest_state_arch.h"

namespace berberis {

namespace {

// RV64 berberis_RunGeneratedCode only saves integer callee-saved registers.
// NEVER use fs0..fs11 in generated code; use only caller-saved ft0..ft3 and v0..v7.
constexpr rv64::Assembler::FpRegister kFpTmp0 = rv64::Assembler::ft0;
constexpr rv64::Assembler::FpRegister kFpTmp1 = rv64::Assembler::ft1;
constexpr rv64::Assembler::FpRegister kFpTmp2 = rv64::Assembler::ft2;
constexpr rv64::Assembler::FpRegister kFpTmp3 = rv64::Assembler::ft3;

// Decode ARM64 8-bit FP immediate (VFPExpandImm) to IEEE-754 single or double bits.
uint64_t ExpandArmFpImm(uint8_t imm8, bool is_double) {
  uint64_t sign = (imm8 >> 7) & 1u;
  uint64_t exp_top = (imm8 >> 6) & 1u;
  uint64_t exp_lo = (imm8 >> 4) & 0x3u;
  uint64_t frac = imm8 & 0xfu;
  if (is_double) {
    uint64_t exp = ((exp_top ^ 1u) << 10) | (exp_top ? 0x3fcULL : 0x0ULL) | exp_lo;
    return (sign << 63) | (exp << 52) | (frac << 48);
  }
  uint64_t exp = ((exp_top ^ 1u) << 7) | (exp_top ? 0x7cULL : 0x0ULL) | exp_lo;
  return (sign << 31) | (exp << 23) | (frac << 19);
}

// Match an IEEE-754 single or double constant against the 32 Zfa FLI table entries.
int FindZfaFliIndex(uint64_t bits, bool is_double) {
  struct FliEntry {
    uint8_t idx;
    uint32_t f32;
    uint64_t f64;
  };
  static constexpr FliEntry kTable[] = {
      {0, 0xbf800000u, 0xbff0000000000000ULL},   // -1.0
      {7, 0x3e000000u, 0x3fc0000000000000ULL},   // 0.125
      {8, 0x3e800000u, 0x3fd0000000000000ULL},   // 0.25
      {9, 0x3ea00000u, 0x3fd4000000000000ULL},   // 0.3125
      {10, 0x3ec00000u, 0x3fd8000000000000ULL},  // 0.375
      {11, 0x3ee00000u, 0x3fdc000000000000ULL},  // 0.4375
      {12, 0x3f000000u, 0x3fe0000000000000ULL},  // 0.5
      {13, 0x3f200000u, 0x3fe4000000000000ULL},  // 0.625
      {14, 0x3f400000u, 0x3fe8000000000000ULL},  // 0.75
      {15, 0x3f600000u, 0x3fec000000000000ULL},  // 0.875
      {16, 0x3f800000u, 0x3ff0000000000000ULL},  // 1.0
      {17, 0x3fa00000u, 0x3ff4000000000000ULL},  // 1.25
      {18, 0x3fc00000u, 0x3ff8000000000000ULL},  // 1.5
      {19, 0x3fe00000u, 0x3ffc000000000000ULL},  // 1.75
      {20, 0x40000000u, 0x4000000000000000ULL},  // 2.0
      {21, 0x40200000u, 0x4004000000000000ULL},  // 2.5
      {22, 0x40400000u, 0x4008000000000000ULL},  // 3.0
      {23, 0x40800000u, 0x4010000000000000ULL},  // 4.0
      {24, 0x41000000u, 0x4020000000000000ULL},  // 8.0
      {25, 0x41800000u, 0x4030000000000000ULL},  // 16.0
  };
  for (const auto& entry : kTable) {
    if (is_double ? (bits == entry.f64) : (bits == entry.f32)) {
      return entry.idx;
    }
  }
  return -1;
}

// Check whether an ARM64 SIMD/FP instruction needs FPCR == 0 (default round-to-nearest-even,
// no FZ/DN/AH) and returns an out-of-line slowpath jump if cached_fpcr != 0.
void EmitGuardDefaultFpcr(rv64::Assembler* as, rv64::Assembler::Label* slow_label) {
  as->Lwu(Rv64RegisterCache::kScratchReg,
          {.base = Rv64RegisterCache::kStateReg,
           .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.cached_fpcr))});
  as->Bnez(Rv64RegisterCache::kScratchReg, *slow_label);
}

// Store 32-bit float from fp_reg into ThreadState::cpu.v[vd] and zero upper 96 bits.
void EmitStoreScalarF32(rv64::Assembler* as, uint8_t vd, rv64::Assembler::FpRegister src) {
  int32_t off = static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                     static_cast<size_t>(vd) * sizeof(__uint128_t));
  as->Fsw(src, {.base = Rv64RegisterCache::kStateReg, .disp = off});
  as->Sw(as->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 4});
  as->Sd(as->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 8});
}

// Store 64-bit double from fp_reg into ThreadState::cpu.v[vd] and zero upper 64 bits.
void EmitStoreScalarF64(rv64::Assembler* as, uint8_t vd, rv64::Assembler::FpRegister src) {
  int32_t off = static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                     static_cast<size_t>(vd) * sizeof(__uint128_t));
  as->Fsd(src, {.base = Rv64RegisterCache::kStateReg, .disp = off});
  as->Sd(as->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 8});
}

// Emit RVV vsetivli for ARM64 NEON (size: 0=8b,1=16b,2=32b,3=64b; q: false=64-bit, true=128-bit).
bool EmitNeonVsetivli(rv64::Assembler* as, uint8_t size, bool q) {
  uint8_t total_bytes = q ? 16 : 8;
  switch (size) {
    case 0:
      as->Vsetivli(as->zero, total_bytes, rv64::Assembler::Vsew::kE8);
      return true;
    case 1:
      as->Vsetivli(as->zero, static_cast<uint8_t>(total_bytes / 2), rv64::Assembler::Vsew::kE16);
      return true;
    case 2:
      as->Vsetivli(as->zero, static_cast<uint8_t>(total_bytes / 4), rv64::Assembler::Vsew::kE32);
      return true;
    case 3:
      if (!q) {
        return false;  // 1D integer forms handled specially or via interpreter.
      }
      as->Vsetivli(as->zero, 2, rv64::Assembler::Vsew::kE64);
      return true;
    default:
      return false;
  }
}

void EmitLoadVReg(rv64::Assembler* as,
                  rv64::Assembler::VRegister vd,
                  uint8_t guest_v,
                  uint8_t size) {
  int32_t off = static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                     static_cast<size_t>(guest_v) * sizeof(__uint128_t));
  as->Addi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kStateReg, off);
  switch (size) {
    case 0:
      as->Vle8V(vd, Rv64RegisterCache::kScratchReg);
      break;
    case 1:
      as->Vle16V(vd, Rv64RegisterCache::kScratchReg);
      break;
    case 2:
      as->Vle32V(vd, Rv64RegisterCache::kScratchReg);
      break;
    case 3:
      as->Vle64V(vd, Rv64RegisterCache::kScratchReg);
      break;
  }
}

void EmitStoreVReg(rv64::Assembler* as,
                   rv64::Assembler::VRegister vs,
                   uint8_t guest_v,
                   uint8_t size,
                   bool q) {
  int32_t off = static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                     static_cast<size_t>(guest_v) * sizeof(__uint128_t));
  as->Addi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kStateReg, off);
  switch (size) {
    case 0:
      as->Vse8V(vs, Rv64RegisterCache::kScratchReg);
      break;
    case 1:
      as->Vse16V(vs, Rv64RegisterCache::kScratchReg);
      break;
    case 2:
      as->Vse32V(vs, Rv64RegisterCache::kScratchReg);
      break;
    case 3:
      as->Vse64V(vs, Rv64RegisterCache::kScratchReg);
      break;
  }
  if (!q) {
    // 64-bit NEON ops always zero bits [127:64] of Vd.
    as->Sd(as->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 8});
  }
}

// Mirror RVV vxsat sticky saturation flag into ARM64 ThreadState::cpu.emulated_fpsr bit 27 (QC).
void EmitMirrorVxsatToFpsrQc(rv64::Assembler* as, rv64::Assembler::Register tmp) {
  as->Csrrs(tmp, rv64::Assembler::Csr::kVxsat, as->zero);
  as->Andi(tmp, tmp, 1);
  as->Slli(tmp, tmp, 27);
  as->Lwu(Rv64RegisterCache::kScratchReg,
          {.base = Rv64RegisterCache::kStateReg,
           .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.emulated_fpsr))});
  as->Or(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, tmp);
  as->Sw(Rv64RegisterCache::kScratchReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.emulated_fpsr))});
}

}  // namespace

// ---- SIMD / FP memory operations (with SIGSEGV recovery points) ----

void LiteTranslator::SimdLoadStoreImm(const Decoder::SimdLoadStoreImmArgs& args, Register base) {
  ScopedTemp addr(&reg_cache_);
  EmitComputeAddress(addr, base, args.offset);
  int32_t voff = SimdRegOffset(args.rt);

  if (args.is_store) {
    ScopedTemp lo(&reg_cache_);
    switch (args.size) {
      case SimdLoadStoreSize::k8bit:
        as_.Lbu(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Sb(lo, {.base = addr, .disp = 0});
        break;
      case SimdLoadStoreSize::k16bit:
        as_.Lhu(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Sh(lo, {.base = addr, .disp = 0});
        break;
      case SimdLoadStoreSize::k32bit:
        as_.Lwu(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Sw(lo, {.base = addr, .disp = 0});
        break;
      case SimdLoadStoreSize::k64bit:
        as_.Ld(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Sd(lo, {.base = addr, .disp = 0});
        break;
      case SimdLoadStoreSize::k128bit: {
        ScopedTemp hi(&reg_cache_);
        as_.Ld(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
        as_.Ld(hi, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Sd(lo, {.base = addr, .disp = 0});
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Sd(hi, {.base = addr, .disp = 8});
        break;
      }
    }
    return;
  }

  // Loads: zero-extend upper bits of V[rt].
  ScopedTemp lo(&reg_cache_);
  as_.SetRecoveryPoint(MakeRecoveryLabel());
  switch (args.size) {
    case SimdLoadStoreSize::k8bit:
      as_.Lbu(lo, {.base = addr, .disp = 0});
      as_.Sd(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
      break;
    case SimdLoadStoreSize::k16bit:
      as_.Lhu(lo, {.base = addr, .disp = 0});
      as_.Sd(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
      break;
    case SimdLoadStoreSize::k32bit:
      as_.Lwu(lo, {.base = addr, .disp = 0});
      as_.Sd(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
      break;
    case SimdLoadStoreSize::k64bit:
      as_.Ld(lo, {.base = addr, .disp = 0});
      as_.Sd(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
      break;
    case SimdLoadStoreSize::k128bit: {
      ScopedTemp hi(&reg_cache_);
      as_.Ld(lo, {.base = addr, .disp = 0});
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      as_.Ld(hi, {.base = addr, .disp = 8});
      as_.Sd(lo, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      as_.Sd(hi, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
      break;
    }
  }
}

void LiteTranslator::SimdLoadLiteral(const Decoder::SimdLoadLiteralArgs& args) {
  GuestAddr target = pc_ + static_cast<uint64_t>(args.offset);
  ScopedTemp addr(&reg_cache_);
  as_.Li(addr, target);
  Decoder::SimdLoadStoreImmArgs imm_args{
      .rt = args.rt, .rn = 0, .offset = 0, .size = args.size, .is_store = false};
  SimdLoadStoreImm(imm_args, addr);
}

void LiteTranslator::SimdLoadStorePair(const Decoder::SimdLoadStorePairArgs& args, Register addr) {
  int64_t elem_size = 0;
  switch (args.size) {
    case SimdLoadStoreSize::k32bit:
      elem_size = 4;
      break;
    case SimdLoadStoreSize::k64bit:
      elem_size = 8;
      break;
    case SimdLoadStoreSize::k128bit:
      elem_size = 16;
      break;
    default:
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
  }

  Decoder::SimdLoadStoreImmArgs first{
      .rt = args.rt1, .rn = args.rn, .offset = 0, .size = args.size, .is_store = args.is_store};
  Decoder::SimdLoadStoreImmArgs second{
      .rt = args.rt2, .rn = args.rn, .offset = elem_size, .size = args.size, .is_store = args.is_store};
  SimdLoadStoreImm(first, addr);
  SimdLoadStoreImm(second, addr);
}

void LiteTranslator::SimdLoadStoreReg(const Decoder::SimdLoadStoreRegArgs& args,
                                      Register base,
                                      Register offset_reg) {
  ScopedTemp addr(&reg_cache_);
  EmitComputeRegAddress(addr, base, offset_reg, args.extend_type, args.shift_amount);
  Decoder::SimdLoadStoreImmArgs imm_args{
      .rt = args.rt, .rn = args.rn, .offset = 0, .size = args.size, .is_store = args.is_store};
  SimdLoadStoreImm(imm_args, addr);
}

// ---- Scalar FP (RV64FD, caller-saved ft0..ft3 only) ----

void LiteTranslator::FpMovImmediate(uint8_t rd, uint8_t imm8, uint8_t ftype) {
  if (ftype != 0b00 && ftype != 0b01) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  bool is_double = (ftype == 0b01);
  uint64_t bits = ExpandArmFpImm(imm8, is_double);
  if (HostRva23Caps().zfa) {
    int fli_idx = FindZfaFliIndex(bits, is_double);
    if (fli_idx >= 0) {
      if (is_double) {
        as_.FliD(kFpTmp0, static_cast<uint8_t>(fli_idx));
        EmitStoreScalarF64(&as_, rd, kFpTmp0);
      } else {
        as_.FliS(kFpTmp0, static_cast<uint8_t>(fli_idx));
        EmitStoreScalarF32(&as_, rd, kFpTmp0);
      }
      return;
    }
  }
  int32_t voff = SimdRegOffset(rd);
  as_.Li(Rv64RegisterCache::kScratchReg, static_cast<int64_t>(bits));
  as_.Sd(Rv64RegisterCache::kScratchReg, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
  as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
}

void LiteTranslator::FpIntConversion(const Decoder::FpIntConvArgs& args) {
  // FMOV GP <-> FP (rmode=00, op=110/111) and top-half D[1] (rmode=01, op=110/111).
  if (args.rmode == 0b00 && args.op == 0b111 && (args.ftype == 0b00 || args.ftype == 0b01)) {
    // FMOV Sd, Wn / FMOV Dd, Xn
    Register src = (args.rn == 31) ? as_.zero : GetReg(args.rn);
    int32_t voff = SimdRegOffset(args.rd);
    if (args.ftype == 0b00) {
      EmitZext32(Rv64RegisterCache::kScratchReg, src);
      as_.Sd(Rv64RegisterCache::kScratchReg, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
    } else {
      as_.Sd(src, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
    }
    as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = voff + 8});
    return;
  }
  if (args.rmode == 0b00 && args.op == 0b110 && (args.ftype == 0b00 || args.ftype == 0b01)) {
    // FMOV Wd, Sn / FMOV Xd, Dn
    if (args.rd != 31) {
      ScopedTemp dst(&reg_cache_);
      int32_t voff = SimdRegOffset(args.rn);
      if (args.ftype == 0b00) {
        as_.Lwu(dst, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      } else {
        as_.Ld(dst, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
      }
      SetReg(args.rd, dst);
    }
    return;
  }
  if (args.rmode == 0b01 && args.op == 0b110) {
    // FMOV Xd, Vn.D[1]
    if (args.rd != 31) {
      ScopedTemp dst(&reg_cache_);
      as_.Ld(dst, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn) + 8});
      SetReg(args.rd, dst);
    }
    return;
  }
  if (args.rmode == 0b01 && args.op == 0b111) {
    // FMOV Vd.D[1], Xn
    Register src = (args.rn == 31) ? as_.zero : GetReg(args.rn);
    as_.Sd(src, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rd) + 8});
    return;
  }

  // SCVTF / UCVTF (rmode=00, op=010/011) for single/double.
  if (args.rmode == 0b00 && (args.op == 0b010 || args.op == 0b011) &&
      (args.ftype == 0b00 || args.ftype == 0b01)) {
    Register src = (args.rn == 31) ? as_.zero : GetReg(args.rn);
    auto* resume = as_.MakeLabel();
    auto* slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(&as_, slow);

    bool is_signed = (args.op == 0b010);
    bool is_double = (args.ftype == 0b01);
    if (is_double) {
      if (args.sf) {
        if (is_signed) as_.FcvtDL(kFpTmp0, src, Asm::Rounding::kRne);
        else as_.FcvtDLu(kFpTmp0, src, Asm::Rounding::kRne);
      } else {
        if (is_signed) as_.FcvtDW(kFpTmp0, src, Asm::Rounding::kRne);
        else as_.FcvtDWu(kFpTmp0, src, Asm::Rounding::kRne);
      }
      EmitStoreScalarF64(&as_, args.rd, kFpTmp0);
    } else {
      if (args.sf) {
        if (is_signed) as_.FcvtSL(kFpTmp0, src, Asm::Rounding::kRne);
        else as_.FcvtSLu(kFpTmp0, src, Asm::Rounding::kRne);
      } else {
        if (is_signed) as_.FcvtSW(kFpTmp0, src, Asm::Rounding::kRne);
        else as_.FcvtSWu(kFpTmp0, src, Asm::Rounding::kRne);
      }
      EmitStoreScalarF32(&as_, args.rd, kFpTmp0);
    }
    as_.Bind(resume);
    return;
  }

  // FCVTZS / FCVTZU (rmode=11, op=000/001) for single/double.
  // RV64 saturates out-of-range inputs identically to ARM64 EXCEPT NaN -> MAX on RV64
  // vs NaN -> 0 on ARM64! Handle NaN branchlessly via feq + sub + and.
  if (args.rmode == 0b11 && (args.op == 0b000 || args.op == 0b001) &&
      (args.ftype == 0b00 || args.ftype == 0b01)) {
    // Ensure destination guest reg is mapped in reg_cache_ BEFORE snapshotting
    // the deferred fallback so slow-path reload populates the exact same host
    // register that SetReg(args.rd, ...) writes on the fast path.
    if (args.rd != 31 && reg_cache_.reg_mapping_enabled()) {
      (void)GetReg(args.rd);
    }
    auto* resume = as_.MakeLabel();
    auto* slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(&as_, slow);

    bool is_signed = (args.op == 0b000);
    bool is_double = (args.ftype == 0b01);
    int32_t voff = SimdRegOffset(args.rn);
    if (is_double) {
      as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
    } else {
      as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = voff});
    }

    if (args.rd != 31) {
      ScopedTemp res(&reg_cache_);
      Register mask = Rv64RegisterCache::kScratchReg;
      // mask = (x == x) ? ~0 : 0  (0 if NaN, all-1s otherwise).
      if (is_double) {
        as_.FeqD(mask, kFpTmp0, kFpTmp0);
      } else {
        as_.FeqS(mask, kFpTmp0, kFpTmp0);
      }
      as_.Neg(mask, mask);

      if (is_double) {
        if (args.sf) {
          if (is_signed) as_.FcvtLD(res, kFpTmp0, Asm::Rounding::kRtz);
          else as_.FcvtLuD(res, kFpTmp0, Asm::Rounding::kRtz);
        } else {
          if (is_signed) as_.FcvtWD(res, kFpTmp0, Asm::Rounding::kRtz);
          else as_.FcvtWuD(res, kFpTmp0, Asm::Rounding::kRtz);
        }
      } else {
        if (args.sf) {
          if (is_signed) as_.FcvtLS(res, kFpTmp0, Asm::Rounding::kRtz);
          else as_.FcvtLuS(res, kFpTmp0, Asm::Rounding::kRtz);
        } else {
          if (is_signed) as_.FcvtWS(res, kFpTmp0, Asm::Rounding::kRtz);
          else as_.FcvtWuS(res, kFpTmp0, Asm::Rounding::kRtz);
        }
      }
      as_.And(res, res, mask);
      if (!args.sf) {
        EmitZext32(res, res);
      }
      SetReg(args.rd, res);
    }
    as_.Bind(resume);
    return;
  }

  // FJCVTZS Wd, Dn (rmode=11, op=110, ftype=01, sf=0) via Zfa fcvtmod.w.d.
  if (HostRva23Caps().zfa && args.rmode == 0b11 && args.op == 0b110 && args.ftype == 0b01 &&
      !args.sf) {
    ScopedTemp res(&reg_cache_);
    ScopedTemp eq(&reg_cache_);
    as_.Fld(kFpTmp0,
            {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
    as_.FcvtmodWD(res, kFpTmp0, Asm::Rounding::kRtz);
    as_.FcvtDW(kFpTmp1, res, Asm::Rounding::kRne);
    as_.FeqD(eq, kFpTmp0, kFpTmp1);
    as_.Slli(eq, eq, kFlagZBit);
    as_.Sh(eq,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
    if (args.rd != 31) {
      EmitZext32(res, res);
      SetReg(args.rd, res);
    }
    return;
  }

  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::FpDataProc1(const Decoder::FpDataProc1Args& args) {
  if (args.ftype != 0b00 && args.ftype != 0b01) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  bool is_double = (args.ftype == 0b01);
  int32_t src_off = SimdRegOffset(args.rn);

  // Bit-level unary ops (FMOV, FABS, FNEG) are FPCR-independent & preserve NaN payloads!
  using Op = Decoder::FpDataProc1Opcode;
  if (args.opcode == static_cast<uint8_t>(Op::kFmov) ||
      args.opcode == static_cast<uint8_t>(Op::kFabs) ||
      args.opcode == static_cast<uint8_t>(Op::kFneg)) {
    int32_t dst_off = SimdRegOffset(args.rd);
    ScopedTemp val(&reg_cache_);
    if (is_double) {
      as_.Ld(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
      if (args.opcode == static_cast<uint8_t>(Op::kFabs)) {
        as_.Slli(val, val, 1);
        as_.Srli(val, val, 1);
      } else if (args.opcode == static_cast<uint8_t>(Op::kFneg)) {
        as_.Li(Rv64RegisterCache::kScratchReg, int64_t{1});
        as_.Slli(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, 63);
        as_.Xor(val, val, Rv64RegisterCache::kScratchReg);
      }
      as_.Sd(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
    } else {
      as_.Lwu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
      if (args.opcode == static_cast<uint8_t>(Op::kFabs)) {
        as_.Li(Rv64RegisterCache::kScratchReg, int64_t{0x7fff'ffff});
        as_.And(val, val, Rv64RegisterCache::kScratchReg);
      } else if (args.opcode == static_cast<uint8_t>(Op::kFneg)) {
        as_.Li(Rv64RegisterCache::kScratchReg, int64_t{0x8000'0000});
        as_.Xor(val, val, Rv64RegisterCache::kScratchReg);
        EmitZext32(val, val);
      }
      as_.Sd(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
    }
    return;
  }

  // FSQRT and FCVT (S<->D): guard FPCR == 0 and non-NaN (ARM propagates NaN payloads
  // whereas RV64 canonicalizes NaN).
  if (args.opcode == static_cast<uint8_t>(Op::kFsqrt) ||
      args.opcode == static_cast<uint8_t>(Op::kFcvtToOther1)) {
    auto* resume = as_.MakeLabel();
    auto* slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(&as_, slow);

    if (is_double) {
      as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
      as_.FeqD(Rv64RegisterCache::kScratchReg, kFpTmp0, kFpTmp0);
      as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    } else {
      as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
      as_.FeqS(Rv64RegisterCache::kScratchReg, kFpTmp0, kFpTmp0);
      as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    }

    if (args.opcode == static_cast<uint8_t>(Op::kFsqrt)) {
      if (is_double) {
        as_.FsqrtD(kFpTmp1, kFpTmp0, Asm::Rounding::kRne);
        // Guard negative non-zero input -> NaN so interpreter updates FPSR.IOC accurately.
        as_.FeqD(Rv64RegisterCache::kScratchReg, kFpTmp1, kFpTmp1);
        as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
        EmitStoreScalarF64(&as_, args.rd, kFpTmp1);
      } else {
        as_.FsqrtS(kFpTmp1, kFpTmp0, Asm::Rounding::kRne);
        as_.FeqS(Rv64RegisterCache::kScratchReg, kFpTmp1, kFpTmp1);
        as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
        EmitStoreScalarF32(&as_, args.rd, kFpTmp1);
      }
    } else {
      // kFcvtToOther1: single -> double if !is_double, double -> single if is_double.
      if (is_double) {
        as_.FcvtSD(kFpTmp1, kFpTmp0, Asm::Rounding::kRne);
        EmitStoreScalarF32(&as_, args.rd, kFpTmp1);
      } else {
        as_.FcvtDS(kFpTmp1, kFpTmp0, Asm::Rounding::kRne);
        EmitStoreScalarF64(&as_, args.rd, kFpTmp1);
      }
    }
    as_.Bind(resume);
    return;
  }

  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::FpDataProc2(const Decoder::FpDataProc2Args& args) {
  if (args.ftype != 0b00 && args.ftype != 0b01) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  using Op = Decoder::FpDataProc2Opcode;
  uint8_t op = args.opcode;
  if (op != static_cast<uint8_t>(Op::kFadd) && op != static_cast<uint8_t>(Op::kFsub) &&
      op != static_cast<uint8_t>(Op::kFmul) && op != static_cast<uint8_t>(Op::kFdiv) &&
      op != static_cast<uint8_t>(Op::kFnmul)) {
    // FMAX/FMIN/FMAXNM/FMINNM have subtle NaN/-0 rules; delegate cleanly to interpreter.
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }

  bool is_double = (args.ftype == 0b01);
  auto* resume = as_.MakeLabel();
  auto* slow = AddDeferredFallback(resume);
  EmitGuardDefaultFpcr(&as_, slow);

  int32_t off_n = SimdRegOffset(args.rn);
  int32_t off_m = SimdRegOffset(args.rm);
  if (is_double) {
    as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = off_n});
    as_.Fld(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = off_m});
    switch (op) {
      case static_cast<uint8_t>(Op::kFadd):
        as_.FaddD(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFsub):
        as_.FsubD(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFmul):
        as_.FmulD(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFdiv):
        as_.FdivD(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFnmul):
        as_.FmulD(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        as_.FnegD(kFpTmp2, kFpTmp2);
        break;
    }
    // If result is NaN (either NaN input payload or 0/0, inf-inf, 0*inf), defer to
    // interpreter for bit-exact ARM NaN propagation and FPSR.IOC updates.
    as_.FeqD(Rv64RegisterCache::kScratchReg, kFpTmp2, kFpTmp2);
    as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    EmitStoreScalarF64(&as_, args.rd, kFpTmp2);
  } else {
    as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = off_n});
    as_.Flw(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = off_m});
    switch (op) {
      case static_cast<uint8_t>(Op::kFadd):
        as_.FaddS(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFsub):
        as_.FsubS(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFmul):
        as_.FmulS(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFdiv):
        as_.FdivS(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFnmul):
        as_.FmulS(kFpTmp2, kFpTmp0, kFpTmp1, Asm::Rounding::kRne);
        as_.FnegS(kFpTmp2, kFpTmp2);
        break;
    }
    as_.FeqS(Rv64RegisterCache::kScratchReg, kFpTmp2, kFpTmp2);
    as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    EmitStoreScalarF32(&as_, args.rd, kFpTmp2);
  }
  as_.Bind(resume);
}

void LiteTranslator::FpDataProc3(uint8_t rd,
                                 uint8_t rn,
                                 uint8_t rm,
                                 uint8_t ra,
                                 uint8_t ftype,
                                 bool o1,
                                 bool o0) {
  if (ftype != 0b00 && ftype != 0b01) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  bool is_double = (ftype == 0b01);
  auto* resume = as_.MakeLabel();
  auto* slow = AddDeferredFallback(resume);
  EmitGuardDefaultFpcr(&as_, slow);

  // ARM64 -> RV64 FMA sign mapping:
  //   FMADD  (o1=0, o0=0): +Ra + Rn*Rm  -> RV64 Fmadd(Rn, Rm, Ra)
  //   FMSUB  (o1=0, o0=1): +Ra - Rn*Rm  -> RV64 Fnmsub(Rn, Rm, Ra)
  //   FNMADD (o1=1, o0=0): -Ra - Rn*Rm  -> RV64 Fnmadd(Rn, Rm, Ra)
  //   FNMSUB (o1=1, o0=1): -Ra + Rn*Rm  -> RV64 Fmsub(Rn, Rm, Ra)
  if (is_double) {
    as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rn)});
    as_.Fld(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rm)});
    as_.Fld(kFpTmp2, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(ra)});
    if (!o1 && !o0) {
      as_.FmaddD(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    } else if (!o1 && o0) {
      as_.FnmsubD(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    } else if (o1 && !o0) {
      as_.FnmaddD(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    } else {
      as_.FmsubD(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    }
    as_.FeqD(Rv64RegisterCache::kScratchReg, kFpTmp3, kFpTmp3);
    as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    EmitStoreScalarF64(&as_, rd, kFpTmp3);
  } else {
    as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rn)});
    as_.Flw(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rm)});
    as_.Flw(kFpTmp2, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(ra)});
    if (!o1 && !o0) {
      as_.FmaddS(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    } else if (!o1 && o0) {
      as_.FnmsubS(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    } else if (o1 && !o0) {
      as_.FnmaddS(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    } else {
      as_.FmsubS(kFpTmp3, kFpTmp0, kFpTmp1, kFpTmp2, Asm::Rounding::kRne);
    }
    as_.FeqS(Rv64RegisterCache::kScratchReg, kFpTmp3, kFpTmp3);
    as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    EmitStoreScalarF32(&as_, rd, kFpTmp3);
  }
  as_.Bind(resume);
}

void LiteTranslator::FpCompare(const Decoder::FpCompareArgs& args) {
  if ((args.ftype != 0b00 && args.ftype != 0b01) || args.signal_nans) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  bool is_double = (args.ftype == 0b01);
  auto* resume = as_.MakeLabel();
  auto* slow = AddDeferredFallback(resume);
  EmitGuardDefaultFpcr(&as_, slow);

  if (is_double) {
    as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
    if (args.with_zero) {
      as_.FmvDX(kFpTmp1, as_.zero);
    } else {
      as_.Fld(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rm)});
    }
  } else {
    as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
    if (args.with_zero) {
      as_.FmvWX(kFpTmp1, as_.zero);
    } else {
      as_.Flw(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rm)});
    }
  }

  // Check for unordered (NaN): if either operand is NaN, branch to slowpath so
  // interpreter sets kFlagsFpUnordered AND FPSR.IOC when applicable.
  ScopedTemp eq(&reg_cache_);
  ScopedTemp lt(&reg_cache_);
  ScopedTemp gt(&reg_cache_);
  if (is_double) {
    as_.FeqD(eq, kFpTmp0, kFpTmp1);
    as_.FltD(lt, kFpTmp0, kFpTmp1);
    as_.FltD(gt, kFpTmp1, kFpTmp0);
  } else {
    as_.FeqS(eq, kFpTmp0, kFpTmp1);
    as_.FltS(lt, kFpTmp0, kFpTmp1);
    as_.FltS(gt, kFpTmp1, kFpTmp0);
  }

  // If eq == 0 && lt == 0 && gt == 0 -> unordered (NaN).
  as_.Or(Rv64RegisterCache::kScratchReg, eq, lt);
  as_.Or(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, gt);
  as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);

  // Ordered FCMP flags (canonical 0xC101):
  //   equal     : Z|C  (eq=1, lt=0, gt=0)
  //   less      : N    (eq=0, lt=1, gt=0)
  //   greater   : C    (eq=0, lt=0, gt=1)
  // Note: C = eq | gt, Z = eq, N = lt, V = 0!
  as_.Or(gt, eq, gt);
  as_.Slli(gt, gt, kFlagCBit);
  as_.Slli(eq, eq, kFlagZBit);
  as_.Slli(lt, lt, kFlagNBit);
  as_.Or(gt, gt, eq);
  as_.Or(gt, gt, lt);
  as_.Sh(gt, {.base = Rv64RegisterCache::kStateReg,
              .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
  as_.Bind(resume);
}

void LiteTranslator::FpCondSelect(uint8_t rd,
                                  uint8_t rn,
                                  uint8_t rm,
                                  uint8_t ftype,
                                  Condition cond) {
  if (ftype != 0b00 && ftype != 0b01) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  bool is_double = (ftype == 0b01);
  auto* take_false = as_.MakeLabel();
  auto* done = as_.MakeLabel();
  ScopedTemp cond_val(&reg_cache_);
  EmitEvalCondition(cond_val, cond);
  as_.Beqz(cond_val, *take_false);

  int32_t dst_off = SimdRegOffset(rd);
  if (is_double) {
    as_.Ld(cond_val, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rn)});
  } else {
    as_.Lwu(cond_val, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rn)});
  }
  as_.Jal(as_.zero, *done);

  as_.Bind(take_false);
  if (is_double) {
    as_.Ld(cond_val, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rm)});
  } else {
    as_.Lwu(cond_val, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rm)});
  }

  as_.Bind(done);
  as_.Sd(cond_val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
  as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
}

void LiteTranslator::FpConditionalCompare(const Decoder::FpConditionalCompareArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::FpFixedPointConversion(const Decoder::FpFixedPointArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}

// ---- 128-bit / 64-bit NEON via RVV 1.0 (gated on rvv128_enabled_) ----

void LiteTranslator::AdvSimdThreeSame(const Decoder::AdvSimdThreeSameArgs& args) {
  if (!rvv128_enabled_ || args.is_fp16) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }

  using Op = Decoder::AdvSimdThreeSameOpcode;

  // Bitwise vector operations operate on 8-bit lanes (16 bytes for Q=1, 8 bytes for Q=0).
  if (args.opcode == Op::kAnd || args.opcode == Op::kOrr || args.opcode == Op::kEor ||
      args.opcode == Op::kBic || args.opcode == Op::kOrn || args.opcode == Op::kBsl ||
      args.opcode == Op::kBit || args.opcode == Op::kBif) {
    as_.Vsetivli(as_.zero, args.q ? 16 : 8, Asm::Vsew::kE8);
    EmitLoadVReg(&as_, as_.v1, args.rn, 0);
    EmitLoadVReg(&as_, as_.v2, args.rm, 0);
    switch (args.opcode) {
      case Op::kAnd:
        as_.VandVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kOrr:
        as_.VorVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kEor:
        as_.VxorVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kBic:
        if (HostRva23Caps().zvbb) {
          as_.VandnVV(as_.v3, as_.v1, as_.v2);
        } else {
          as_.VxorVI(as_.v4, as_.v2, -1);
          as_.VandVV(as_.v3, as_.v1, as_.v4);
        }
        break;
      case Op::kOrn:
        as_.VxorVI(as_.v4, as_.v2, -1);
        as_.VorVV(as_.v3, as_.v1, as_.v4);
        break;
      case Op::kBsl:
        // Vd = (Vd & Vn) | (~Vd & Vm)
        EmitLoadVReg(&as_, as_.v3, args.rd, 0);
        as_.VandVV(as_.v4, as_.v3, as_.v1);
        as_.VxorVI(as_.v5, as_.v3, -1);
        as_.VandVV(as_.v5, as_.v5, as_.v2);
        as_.VorVV(as_.v3, as_.v4, as_.v5);
        break;
      case Op::kBit:
        // Vd = (Vm & Vn) | (~Vm & Vd)
        EmitLoadVReg(&as_, as_.v3, args.rd, 0);
        as_.VandVV(as_.v4, as_.v2, as_.v1);
        as_.VxorVI(as_.v5, as_.v2, -1);
        as_.VandVV(as_.v5, as_.v5, as_.v3);
        as_.VorVV(as_.v3, as_.v4, as_.v5);
        break;
      case Op::kBif:
        // Vd = (~Vm & Vn) | (Vm & Vd)
        EmitLoadVReg(&as_, as_.v3, args.rd, 0);
        as_.VxorVI(as_.v4, as_.v2, -1);
        as_.VandVV(as_.v4, as_.v4, as_.v1);
        as_.VandVV(as_.v5, as_.v2, as_.v3);
        as_.VorVV(as_.v3, as_.v4, as_.v5);
        break;
      default:
        break;
    }
    EmitStoreVReg(&as_, as_.v3, args.rd, 0, args.q);
    return;
  }

  // Integer lane-wise ALU / min-max / mul / mla / mls / compares / saturating add-sub.
  if (args.opcode == Op::kAdd || args.opcode == Op::kSub || args.opcode == Op::kMul ||
      args.opcode == Op::kMla || args.opcode == Op::kMls || args.opcode == Op::kSmax ||
      args.opcode == Op::kSmin || args.opcode == Op::kUmax || args.opcode == Op::kUmin ||
      args.opcode == Op::kCmeq || args.opcode == Op::kCmgt || args.opcode == Op::kCmge ||
      args.opcode == Op::kCmhi || args.opcode == Op::kCmhs || args.opcode == Op::kCmtst ||
      args.opcode == Op::kSqadd || args.opcode == Op::kUqadd || args.opcode == Op::kSqsub ||
      args.opcode == Op::kUqsub) {
    // MUL/MLA/MLS/MIN/MAX don't have 64-bit forms in ARMv8; gate via size.
    if (!EmitNeonVsetivli(&as_, args.size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    EmitLoadVReg(&as_, as_.v1, args.rn, args.size);
    EmitLoadVReg(&as_, as_.v2, args.rm, args.size);

    switch (args.opcode) {
      case Op::kAdd:
        as_.VaddVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kSub:
        as_.VsubVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kMul:
        as_.VmulVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kMla:
        EmitLoadVReg(&as_, as_.v3, args.rd, args.size);
        as_.VmaccVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kMls:
        EmitLoadVReg(&as_, as_.v3, args.rd, args.size);
        as_.VnmsacVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kSmax:
        as_.VmaxVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kSmin:
        as_.VminVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kUmax:
        as_.VmaxuVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kUmin:
        as_.VminuVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kCmeq:
        as_.VmseqVV(as_.v0, as_.v1, as_.v2);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmgt:
        as_.VmsltVV(as_.v0, as_.v2, as_.v1);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmge:
        as_.VmsleVV(as_.v0, as_.v2, as_.v1);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmhi:
        as_.VmsltuVV(as_.v0, as_.v2, as_.v1);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmhs:
        as_.VmsleuVV(as_.v0, as_.v2, as_.v1);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmtst:
        as_.VandVV(as_.v4, as_.v1, as_.v2);
        as_.VmvVI(as_.v5, 0);
        as_.VmsneVV(as_.v0, as_.v4, as_.v5);
        as_.VmergeVIM(as_.v3, as_.v5, -1);
        break;
      case Op::kSqadd:
      case Op::kUqadd:
      case Op::kSqsub:
      case Op::kUqsub: {
        // Clear RVV vxsat, run saturating op, mirror vxsat into ARM64 FPSR.QC (bit 27).
        as_.Csrrwi(as_.zero, Asm::Csr::kVxsat, 0);
        if (args.opcode == Op::kSqadd) as_.VsaddVV(as_.v3, as_.v1, as_.v2);
        else if (args.opcode == Op::kUqadd) as_.VsadduVV(as_.v3, as_.v1, as_.v2);
        else if (args.opcode == Op::kSqsub) as_.VssubVV(as_.v3, as_.v1, as_.v2);
        else as_.VssubuVV(as_.v3, as_.v1, as_.v2);
        ScopedTemp tmp(&reg_cache_);
        EmitMirrorVxsatToFpsrQc(&as_, tmp);
        break;
      }
      default:
        break;
    }
    EmitStoreVReg(&as_, as_.v3, args.rd, args.size, args.q);
    return;
  }

  // Vector FP arithmetic (FADD/FSUB/FMUL/FDIV/FMLA/FMLS) for .2s/.4s/.2d.
  if (args.opcode == Op::kFaddV || args.opcode == Op::kFsubV || args.opcode == Op::kFmulV ||
      args.opcode == Op::kFdivV || args.opcode == Op::kFmlaV || args.opcode == Op::kFmlsV) {
    bool is_double = (args.size == 1);
    if (is_double && !args.q) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    auto* resume = as_.MakeLabel();
    auto* slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(&as_, slow);

    uint8_t lane_size = is_double ? 3 : 2;
    uint8_t vl = is_double ? 2 : (args.q ? 4 : 2);
    as_.Vsetivli(as_.zero, vl, is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32);
    EmitLoadVReg(&as_, as_.v1, args.rn, lane_size);
    EmitLoadVReg(&as_, as_.v2, args.rm, lane_size);

    switch (args.opcode) {
      case Op::kFaddV:
        as_.VfaddVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kFsubV:
        as_.VfsubVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kFmulV:
        as_.VfmulVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kFdivV:
        as_.VfdivVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kFmlaV:
        EmitLoadVReg(&as_, as_.v3, args.rd, lane_size);
        as_.VfmaccVV(as_.v3, as_.v1, as_.v2);
        break;
      case Op::kFmlsV:
        EmitLoadVReg(&as_, as_.v3, args.rd, lane_size);
        as_.VfnmsacVV(as_.v3, as_.v1, as_.v2);
        break;
      default:
        break;
    }

    // Check if any output lane is NaN (v3 != v3 -> mask nonzero) and fall back
    // to interpreter for bit-exact ARM NaN payload propagation and FPSR.IOC.
    as_.VmfneVV(as_.v0, as_.v3, as_.v3);
    // Read v0 low bits via vmv.x.s with e8 (vl=1) to check if any mask bit is set.
    as_.Vsetivli(as_.zero, 1, Asm::Vsew::kE8);
    as_.VmvXS(Rv64RegisterCache::kScratchReg, as_.v0);
    as_.Andi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, (1 << vl) - 1);
    as_.Bnez(Rv64RegisterCache::kScratchReg, *slow);

    as_.Vsetivli(as_.zero, vl, is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32);
    EmitStoreVReg(&as_, as_.v3, args.rd, lane_size, args.q);
    as_.Bind(resume);
    return;
  }

  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::AdvSimdCopy(const Decoder::AdvSimdCopyArgs& args) {
  if (!rvv128_enabled_) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  // Accelerate DUP (general) and DUP (element) with RVV vmv.v.x / vrgather.vi!
  uint8_t imm5 = args.imm5;
  if (imm5 == 0) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  uint8_t size = 0;
  while (((imm5 >> size) & 1u) == 0 && size < 4) {
    ++size;
  }
  uint8_t index = static_cast<uint8_t>(imm5 >> (size + 1));

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kDupGeneral && size <= 3) {
    if (!EmitNeonVsetivli(&as_, size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    Register src = (args.rn == 31) ? as_.zero : GetReg(args.rn);
    as_.VmvVX(as_.v1, src);
    EmitStoreVReg(&as_, as_.v1, args.rd, size, args.q);
    return;
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kDupElement && size <= 3 && index < 32) {
    if (!EmitNeonVsetivli(&as_, size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    // Load full 128-bit source first if index lies in upper half (e.g. Q=0 reading Vn.B[12]).
    uint8_t src_vl = static_cast<uint8_t>(16u >> size);
    as_.Vsetivli(as_.zero, src_vl, static_cast<Asm::Vsew>(size));
    EmitLoadVReg(&as_, as_.v1, args.rn, size);
    EmitNeonVsetivli(&as_, size, args.q);
    as_.VrgatherVI(as_.v2, as_.v1, index);
    EmitStoreVReg(&as_, as_.v2, args.rd, size, args.q);
    return;
  }

  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::AdvSimdExtract(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t index, bool q) {
  if (!rvv128_enabled_) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  uint8_t len = q ? 16 : 8;
  if (index >= len) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  // EXT Vd, Vn, Vm, #index:
  //   low (len - index) bytes = Vn[index .. len-1]  (vslidedown.vi)
  //   high (index) bytes      = Vm[0 .. index-1]    (vslideup.vi by len - index)
  as_.Vsetivli(as_.zero, len, Asm::Vsew::kE8);
  EmitLoadVReg(&as_, as_.v1, rn, 0);
  if (index == 0) {
    EmitStoreVReg(&as_, as_.v1, rd, 0, q);
    return;
  }
  EmitLoadVReg(&as_, as_.v2, rm, 0);
  as_.VslidedownVI(as_.v3, as_.v1, index);
  as_.VslideupVI(as_.v3, as_.v2, static_cast<uint8_t>(len - index));
  EmitStoreVReg(&as_, as_.v3, rd, 0, q);
}

void LiteTranslator::AdvSimdTableLookup(uint8_t rd,
                                        uint8_t rn,
                                        uint8_t rm,
                                        uint8_t len,
                                        uint8_t op,
                                        bool q) {
  // Accelerate single-register TBL (len == 0, op == 0): out-of-range indices >= 16 -> 0,
  // which matches RVV 1.0 `vrgather.vv` at VL=16, e8!
  if (!rvv128_enabled_ || len != 0 || op != 0) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  // Load full 16-byte table from Vn at VL=16 so vrgather sees all 16 table entries.
  as_.Vsetivli(as_.zero, 16, Asm::Vsew::kE8);
  EmitLoadVReg(&as_, as_.v1, rn, 0);
  EmitLoadVReg(&as_, as_.v2, rm, 0);
  as_.VrgatherVV(as_.v3, as_.v1, as_.v2);
  if (!q) {
    as_.Vsetivli(as_.zero, 8, Asm::Vsew::kE8);
  }
  EmitStoreVReg(&as_, as_.v3, rd, 0, q);
}

// Remaining NEON families cleanly fall back per-instruction to the Tier-0 interpreter.
void LiteTranslator::SimdModifiedImm(const Decoder::SimdModifiedImmArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdThreeDiff(const Decoder::AdvSimdThreeDiffArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdPermute(uint8_t, uint8_t, uint8_t, uint8_t, uint8_t, bool) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdTwoRegMisc(const Decoder::AdvSimdTwoRegMiscArgs& args) {
  if (!rvv128_enabled_ || !HostRva23Caps().zvbb || args.is_fp16) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  using Op = Decoder::AdvSimdTwoRegMiscOpcode;
  switch (args.opcode) {
    case Op::kNot:
      if (args.size != 0b01) {
        // Only RBIT (size=01) uses Zvbb vbrev.v; NOT (size=00) falls back.
        EmitInterpreterFallback(/*ends_region=*/false);
        return;
      }
      as_.Vsetivli(as_.zero, args.q ? 16 : 8, Asm::Vsew::kE8);
      EmitLoadVReg(&as_, as_.v1, args.rn, 0);
      as_.VbrevV(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, 0, args.q);
      return;
    case Op::kCnt:
      if (args.size != 0b00) {
        EmitInterpreterFallback(/*ends_region=*/false);
        return;
      }
      as_.Vsetivli(as_.zero, args.q ? 16 : 8, Asm::Vsew::kE8);
      EmitLoadVReg(&as_, as_.v1, args.rn, 0);
      as_.VcpopV(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, 0, args.q);
      return;
    case Op::kClz:
      if (!EmitNeonVsetivli(&as_, args.size, args.q)) {
        EmitInterpreterFallback(/*ends_region=*/false);
        return;
      }
      EmitLoadVReg(&as_, as_.v1, args.rn, args.size);
      as_.VclzV(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, args.size, args.q);
      return;
    case Op::kRev16:
      if (args.size != 0b00) {
        EmitInterpreterFallback(/*ends_region=*/false);
        return;
      }
      as_.Vsetivli(as_.zero, args.q ? 8 : 4, Asm::Vsew::kE16);
      EmitLoadVReg(&as_, as_.v1, args.rn, 1);
      as_.Vrev8V(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, 1, args.q);
      return;
    case Op::kRev32:
      if (args.size == 0b00) {
        as_.Vsetivli(as_.zero, args.q ? 4 : 2, Asm::Vsew::kE32);
        EmitLoadVReg(&as_, as_.v1, args.rn, 2);
        as_.Vrev8V(as_.v2, as_.v1);
        EmitStoreVReg(&as_, as_.v2, args.rd, 2, args.q);
        return;
      }
      if (args.size == 0b01) {
        as_.Vsetivli(as_.zero, args.q ? 4 : 2, Asm::Vsew::kE32);
        EmitLoadVReg(&as_, as_.v1, args.rn, 2);
        as_.VrorVI(as_.v2, as_.v1, 16);
        EmitStoreVReg(&as_, as_.v2, args.rd, 2, args.q);
        return;
      }
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    case Op::kRev64:
      if (args.size == 0b00) {
        as_.Vsetivli(as_.zero, args.q ? 2 : 1, Asm::Vsew::kE64);
        EmitLoadVReg(&as_, as_.v1, args.rn, 3);
        as_.Vrev8V(as_.v2, as_.v1);
        EmitStoreVReg(&as_, as_.v2, args.rd, 3, args.q);
        return;
      }
      if (args.size == 0b10) {
        as_.Vsetivli(as_.zero, args.q ? 2 : 1, Asm::Vsew::kE64);
        EmitLoadVReg(&as_, as_.v1, args.rn, 3);
        as_.VrorVI(as_.v2, as_.v1, 32);
        EmitStoreVReg(&as_, as_.v2, args.rd, 3, args.q);
        return;
      }
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    default:
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
  }
}
void LiteTranslator::AdvSimdScalarTwoRegMisc(const Decoder::AdvSimdScalarTwoRegMiscArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdScalarThreeSame(const Decoder::AdvSimdScalarThreeSameArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdScalarPairwise(const Decoder::AdvSimdScalarPairwiseArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdShiftByImm(const Decoder::AdvSimdShiftImmArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdVecXIndexedElement(const Decoder::AdvSimdVecXIdxArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdScalarXIndexedElement(const Decoder::AdvSimdScalarXIdxArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdMultiStruct(uint8_t,
                                        uint8_t,
                                        uint8_t,
                                        uint8_t,
                                        bool,
                                        bool,
                                        bool,
                                        uint8_t,
                                        bool) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdSingleStruct(const Decoder::AdvSimdSingleStructArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}

}  // namespace berberis
