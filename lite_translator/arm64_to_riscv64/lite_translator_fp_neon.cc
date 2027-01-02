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

// Per-instruction ARM64 NaN payload canonicalization & FPSR.IOC traps require
// extra feq/vmfne + branch checks on every FP op. RV64FD and RVV 1.0 already
// implement IEEE-754-2008 arithmetic, so default to fast-path (matching box64)
// and allow opt-in strict NaN payload parity via NANDINA_STRICT_NAN=1.
// (FCMP unordered NZCV flags, FCVTZS/FCVTZU NaN->0, and FPCR!=0 guards always stay strict.)
bool StrictFpNanGuardsEnabled() {
  static const bool kEnabled = []() {
    const char* env = std::getenv("NANDINA_STRICT_NAN");
    return env != nullptr && env[0] == '1';
  }();
  return kEnabled;
}

}  // namespace

// Check whether an ARM64 SIMD/FP instruction needs FPCR == 0 (default round-to-nearest-even,
// no FZ/DN/AH) and returns an out-of-line slowpath jump if cached_fpcr != 0.
// Once verified within the current straight-line region, subsequent FP ops skip the check;
// deferred slow-path stubs exit cleanly if InterpretSingleInsn finishes with cached_fpcr != 0.
void LiteTranslator::EmitGuardDefaultFpcr(Asm::Label* slow_label) {
  if (fpcr_zero_verified_) {
    return;
  }
  as_.Lwu(Rv64RegisterCache::kScratchReg,
          {.base = Rv64RegisterCache::kStateReg,
           .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.cached_fpcr))});
  as_.Bnez(Rv64RegisterCache::kScratchReg, *slow_label);
  fpcr_zero_verified_ = true;
}

namespace {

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
bool EmitNeonVsetivli(Rv64VectorCache* vcache, uint8_t size, bool q) {
  uint8_t total_bytes = q ? 16 : 8;
  switch (size) {
    case 0:
      vcache->EnsureVtype(total_bytes, rv64::Assembler::Vsew::kE8);
      return true;
    case 1:
      vcache->EnsureVtype(static_cast<uint8_t>(total_bytes / 2), rv64::Assembler::Vsew::kE16);
      return true;
    case 2:
      vcache->EnsureVtype(static_cast<uint8_t>(total_bytes / 4), rv64::Assembler::Vsew::kE32);
      return true;
    case 3:
      if (!q) {
        return false;  // 1D integer forms handled specially or via interpreter.
      }
      vcache->EnsureVtype(2, rv64::Assembler::Vsew::kE64);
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
  int32_t voff = SimdRegOffset(args.rt);
  const bool imm_fits = (args.offset >= -2048 && args.offset <= 2047);

  // Fast scalar FP cached paths (use direct 12-bit disp, zero mv/addi/fmv!).
  if ((args.size == SimdLoadStoreSize::k32bit || args.size == SimdLoadStoreSize::k64bit) &&
      freg_cache_.enabled()) {
    const bool is_double = (args.size == SimdLoadStoreSize::k64bit);
    if (args.is_store) {
      Asm::FpRegister fs = kFpTmp0;
      if (freg_cache_.TryGetCached(args.rt, is_double, &fs)) {
        Register addr = base;
        int32_t disp = 0;
        if (imm_fits) {
          disp = static_cast<int32_t>(args.offset);
        } else {
          addr = Rv64RegisterCache::kScratchReg;
          EmitComputeAddress(addr, base, args.offset);
        }
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        if (is_double) {
          as_.Fsd(fs, {.base = addr, .disp = disp});
        } else {
          as_.Fsw(fs, {.base = addr, .disp = disp});
        }
        return;
      }
    } else {
      vreg_cache_.InvalidateReg(args.rt);
      auto fd = freg_cache_.ReserveForWrite(args.rt, is_double);
      Register addr = base;
      int32_t disp = 0;
      if (imm_fits) {
        disp = static_cast<int32_t>(args.offset);
      } else {
        addr = Rv64RegisterCache::kScratchReg;
        EmitComputeAddress(addr, base, args.offset);
      }
      as_.SetRecoveryPoint(MakeRecoveryLabel());
      if (is_double) {
        as_.Fld(fd, {.base = addr, .disp = disp});
      } else {
        as_.Flw(fd, {.base = addr, .disp = disp});
      }
      freg_cache_.MarkDirty(args.rt);
      return;
    }
  }

  ScopedTemp addr(&reg_cache_);
  EmitComputeAddress(addr, base, args.offset);

  if (args.is_store) {
    if (args.size == SimdLoadStoreSize::k128bit && vreg_cache_.enabled()) {
      freg_cache_.FlushReg(args.rt);
      int slot = vreg_cache_.FindSlot(args.rt);
      if (slot >= 0) {
        vreg_cache_.EnsureVtype(2, Asm::Vsew::kE64);
        as_.SetRecoveryPoint(MakeRecoveryLabel());
        as_.Vse64V(Rv64VectorCache::SlotVReg(static_cast<size_t>(slot)), addr);
        return;
      }
    }
    vreg_cache_.FlushReg(args.rt);
    freg_cache_.FlushReg(args.rt);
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
  if (args.size == SimdLoadStoreSize::k128bit && vreg_cache_.enabled()) {
    freg_cache_.InvalidateReg(args.rt);
    vreg_cache_.EnsureVtype(2, Asm::Vsew::kE64);
    auto dst_v = vreg_cache_.ReserveForWrite128(args.rt, /*elem_size_log2=*/3);
    as_.SetRecoveryPoint(MakeRecoveryLabel());
    as_.Vle64V(dst_v, addr);
    vreg_cache_.MarkDirty(args.rt);
    return;
  }
  vreg_cache_.InvalidateReg(args.rt);
  freg_cache_.InvalidateReg(args.rt);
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
  EmitLoadGuestAddr(addr, target);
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
  vreg_cache_.InvalidateReg(rd);
  freg_cache_.InvalidateReg(rd);
  bool is_double = (ftype == 0b01);
  uint64_t bits = ExpandArmFpImm(imm8, is_double);
  if (device_arch_info::GetRiscv64Capabilities().has_zfa) {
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
  // Flush/invalidate any cached SIMD/FP registers touched by FP<->GP conversion.
  vreg_cache_.InvalidateVtype();
  // `rn`/`rd` may each be either a SIMD/FP or a GP register index depending on the
  // conversion direction, so conservatively write back BOTH from the SIMD caches
  // before invalidating `rd` (never drop a dirty entry that merely aliases a GP index).
  vreg_cache_.FlushReg(args.rn);
  freg_cache_.FlushReg(args.rn);
  vreg_cache_.FlushReg(args.rd);
  freg_cache_.FlushReg(args.rd);
  vreg_cache_.InvalidateReg(args.rd);
  freg_cache_.InvalidateReg(args.rd);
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
    EmitGuardDefaultFpcr(slow);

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
    EmitGuardDefaultFpcr(slow);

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
  if (device_arch_info::GetRiscv64Capabilities().has_zfa && args.rmode == 0b11 && args.op == 0b110 && args.ftype == 0b01 &&
      !args.sf) {
    ScopedTemp res(&reg_cache_);
    ScopedTemp eq(&reg_cache_);
    as_.Fld(kFpTmp0,
            {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
    as_.FcvtmodWD(res, kFpTmp0, Asm::Rounding::kRtz);
    as_.FcvtDW(kFpTmp1, res, Asm::Rounding::kRne);
    as_.FeqD(eq, kFpTmp0, kFpTmp1);
    as_.Slli(eq, eq, kFlagZBit);
    DiscardLazyFlags();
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
  vreg_cache_.FlushReg(args.rn);
  vreg_cache_.InvalidateReg(args.rd);
  bool is_double = (args.ftype == 0b01);
  int32_t src_off = SimdRegOffset(args.rn);
  const bool use_fcache = freg_cache_.enabled();

  // Bit-level unary ops (FMOV, FABS, FNEG) are FPCR-independent & preserve NaN payloads!
  using Op = Decoder::FpDataProc1Opcode;
  if (args.opcode == static_cast<uint8_t>(Op::kFmov) ||
      args.opcode == static_cast<uint8_t>(Op::kFabs) ||
      args.opcode == static_cast<uint8_t>(Op::kFneg)) {
    if (use_fcache) {
      Asm::FpRegister fn = freg_cache_.GetForRead(args.rn, is_double, args.rd);
      Asm::FpRegister fd = freg_cache_.AcquireForWrite(args.rd, is_double, args.rn);
      if (is_double) {
        if (args.opcode == static_cast<uint8_t>(Op::kFmov)) {
          if (fd != fn) as_.FmvD(fd, fn);
        } else if (args.opcode == static_cast<uint8_t>(Op::kFabs)) {
          as_.FabsD(fd, fn);
        } else {
          as_.FnegD(fd, fn);
        }
      } else {
        if (args.opcode == static_cast<uint8_t>(Op::kFmov)) {
          if (fd != fn) as_.FmvS(fd, fn);
        } else if (args.opcode == static_cast<uint8_t>(Op::kFabs)) {
          as_.FabsS(fd, fn);
        } else {
          as_.FnegS(fd, fn);
        }
      }
      return;
    }
    freg_cache_.FlushReg(args.rn);
    freg_cache_.InvalidateReg(args.rd);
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
    const bool dst_is_double = (args.opcode == static_cast<uint8_t>(Op::kFsqrt))
                                   ? is_double
                                   : !is_double;
    const bool strict_nan = StrictFpNanGuardsEnabled();
    const bool direct_fd = use_fcache && (!strict_nan || args.rd != args.rn);
    Asm::FpRegister fn = kFpTmp0;
    Asm::FpRegister fd = kFpTmp1;
    if (use_fcache) {
      fn = freg_cache_.GetForRead(args.rn, is_double, args.rd);
      fd = direct_fd
               ? ((args.rd == args.rn)
                      ? fn
                      : freg_cache_.ReserveForWrite(args.rd, dst_is_double, args.rn))
               : kFpTmp1;
    }
    Asm::Label* resume = nullptr;
    Asm::Label* slow = nullptr;
    if (strict_nan || !fpcr_zero_verified_) {
      resume = as_.MakeLabel();
      slow = AddDeferredFallback(resume);
      EmitGuardDefaultFpcr(slow);
    }

    if (is_double) {
      if (!use_fcache) {
        as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
      }
      if (strict_nan) {
        as_.FeqD(Rv64RegisterCache::kScratchReg, fn, fn);
        as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
      }
    } else {
      if (!use_fcache) {
        as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
      }
      if (strict_nan) {
        as_.FeqS(Rv64RegisterCache::kScratchReg, fn, fn);
        as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
      }
    }

    if (args.opcode == static_cast<uint8_t>(Op::kFsqrt)) {
      if (is_double) {
        as_.FsqrtD(fd, fn, Asm::Rounding::kRne);
        if (strict_nan) {
          // Guard negative non-zero input -> NaN so interpreter updates FPSR.IOC accurately.
          as_.FeqD(Rv64RegisterCache::kScratchReg, fd, fd);
          as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
        }
        if (use_fcache) {
          if (!direct_fd) {
            auto dst = freg_cache_.AcquireForWrite(args.rd, true);
            as_.FmvD(dst, fd);
          } else {
            freg_cache_.MarkDirty(args.rd);
          }
        } else {
          EmitStoreScalarF64(&as_, args.rd, kFpTmp1);
        }
      } else {
        as_.FsqrtS(fd, fn, Asm::Rounding::kRne);
        if (strict_nan) {
          as_.FeqS(Rv64RegisterCache::kScratchReg, fd, fd);
          as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
        }
        if (use_fcache) {
          if (!direct_fd) {
            auto dst = freg_cache_.AcquireForWrite(args.rd, false);
            as_.FmvS(dst, fd);
          } else {
            freg_cache_.MarkDirty(args.rd);
          }
        } else {
          EmitStoreScalarF32(&as_, args.rd, kFpTmp1);
        }
      }
    } else {
      // kFcvtToOther1: single -> double if !is_double, double -> single if is_double.
      if (is_double) {
        as_.FcvtSD(fd, fn, Asm::Rounding::kRne);
        if (use_fcache) {
          if (!direct_fd) {
            auto dst = freg_cache_.AcquireForWrite(args.rd, false);
            as_.FmvS(dst, fd);
          } else {
            freg_cache_.AcquireForWrite(args.rd, false);
            if (args.rd == args.rn) {
              // Result already in `fn`; nothing to move.
            }
          }
        } else {
          EmitStoreScalarF32(&as_, args.rd, kFpTmp1);
        }
      } else {
        as_.FcvtDS(fd, fn, Asm::Rounding::kRne);
        if (use_fcache) {
          if (!direct_fd) {
            auto dst = freg_cache_.AcquireForWrite(args.rd, true);
            as_.FmvD(dst, fd);
          } else {
            freg_cache_.AcquireForWrite(args.rd, true);
          }
        } else {
          EmitStoreScalarF64(&as_, args.rd, kFpTmp1);
        }
      }
    }
    if (resume != nullptr) {
      as_.Bind(resume);
    }
    return;
  }

  freg_cache_.FlushReg(args.rn);
  freg_cache_.InvalidateReg(args.rd);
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
    vreg_cache_.FlushReg(args.rn);
    vreg_cache_.FlushReg(args.rm);
    vreg_cache_.InvalidateReg(args.rd);
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }

  bool is_double = (args.ftype == 0b01);
  const bool use_fcache = freg_cache_.enabled();
  Asm::FpRegister fn = kFpTmp0;
  Asm::FpRegister fm = kFpTmp1;
  Asm::FpRegister fd = kFpTmp2;
  if (use_fcache) {
    // Extract lane 0 directly from vreg_cache_ via vfmv.f.s when resident (avoids
    // flushing the 128-bit vector register to ThreadState::cpu.v[] and reloading).
    auto get_scalar_fp = [&](uint8_t guest_v, uint8_t pin0, uint8_t pin1) -> Asm::FpRegister {
      Asm::FpRegister cached = kFpTmp0;
      if (freg_cache_.TryGetCached(guest_v, is_double, &cached)) {
        return cached;
      }
      int vslot = vreg_cache_.FindSlot(guest_v);
      if (vslot >= 0) {
        vreg_cache_.EnsureVtype(is_double ? 2 : 4,
                                is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32);
        Asm::FpRegister dst = freg_cache_.ReserveForWrite(guest_v, is_double, pin0, pin1);
        as_.VfmvFS(dst, Rv64VectorCache::SlotVReg(static_cast<size_t>(vslot)));
        return dst;
      }
      return freg_cache_.GetForRead(guest_v, is_double, pin0, pin1);
    };
    fn = get_scalar_fp(args.rn, args.rm, args.rd);
    fm = get_scalar_fp(args.rm, args.rn, args.rd);
    fd = freg_cache_.ReserveForWrite(args.rd, is_double, args.rn, args.rm);
  }
  if (!use_fcache || freg_cache_.FindSlot(args.rn) < 0) {
    vreg_cache_.FlushReg(args.rn);
  }
  if (!use_fcache || freg_cache_.FindSlot(args.rm) < 0) {
    vreg_cache_.FlushReg(args.rm);
  }
  vreg_cache_.InvalidateReg(args.rd);
  const bool strict_nan = StrictFpNanGuardsEnabled();
  Asm::Label* resume = nullptr;
  Asm::Label* slow = nullptr;
  if (strict_nan || !fpcr_zero_verified_) {
    resume = as_.MakeLabel();
    slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(slow);
  }
  const bool direct_fd =
      use_fcache && (!strict_nan || (args.rd != args.rn && args.rd != args.rm));
  const Asm::FpRegister fout = direct_fd ? fd : kFpTmp2;

  if (is_double) {
    if (!use_fcache) {
      as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
      as_.Fld(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rm)});
    }
    switch (op) {
      case static_cast<uint8_t>(Op::kFadd):
        as_.FaddD(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFsub):
        as_.FsubD(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFmul):
        as_.FmulD(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFdiv):
        as_.FdivD(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFnmul):
        as_.FmulD(fout, fn, fm, Asm::Rounding::kRne);
        as_.FnegD(fout, fout);
        break;
    }
    if (strict_nan) {
      // If result is NaN (either NaN input payload or 0/0, inf-inf, 0*inf), defer to
      // interpreter for bit-exact ARM NaN propagation and FPSR.IOC updates.
      as_.FeqD(Rv64RegisterCache::kScratchReg, fout, fout);
      as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    }
    if (use_fcache) {
      if (!direct_fd) {
        as_.FmvD(fd, kFpTmp2);
      }
      freg_cache_.MarkDirty(args.rd);
    } else {
      EmitStoreScalarF64(&as_, args.rd, kFpTmp2);
    }
  } else {
    if (!use_fcache) {
      as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
      as_.Flw(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rm)});
    }
    switch (op) {
      case static_cast<uint8_t>(Op::kFadd):
        as_.FaddS(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFsub):
        as_.FsubS(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFmul):
        as_.FmulS(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFdiv):
        as_.FdivS(fout, fn, fm, Asm::Rounding::kRne);
        break;
      case static_cast<uint8_t>(Op::kFnmul):
        as_.FmulS(fout, fn, fm, Asm::Rounding::kRne);
        as_.FnegS(fout, fout);
        break;
    }
    if (strict_nan) {
      as_.FeqS(Rv64RegisterCache::kScratchReg, fout, fout);
      as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    }
    if (use_fcache) {
      if (!direct_fd) {
        as_.FmvS(fd, kFpTmp2);
      }
      freg_cache_.MarkDirty(args.rd);
    } else {
      EmitStoreScalarF32(&as_, args.rd, kFpTmp2);
    }
  }
  if (resume != nullptr) {
    as_.Bind(resume);
  }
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
  const bool use_fcache = freg_cache_.enabled();
  Asm::FpRegister fn = kFpTmp0;
  Asm::FpRegister fm = kFpTmp1;
  Asm::FpRegister fa = kFpTmp2;
  Asm::FpRegister fd = kFpTmp3;
  if (use_fcache) {
    auto get_scalar_fp = [&](uint8_t guest_v,
                             uint8_t pin0,
                             uint8_t pin1,
                             uint8_t pin2) -> Asm::FpRegister {
      Asm::FpRegister cached = kFpTmp0;
      if (freg_cache_.TryGetCached(guest_v, is_double, &cached)) {
        return cached;
      }
      int vslot = vreg_cache_.FindSlot(guest_v);
      if (vslot >= 0) {
        vreg_cache_.EnsureVtype(is_double ? 2 : 4,
                                is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32);
        Asm::FpRegister dst = freg_cache_.ReserveForWrite(guest_v, is_double, pin0, pin1, pin2);
        as_.VfmvFS(dst, Rv64VectorCache::SlotVReg(static_cast<size_t>(vslot)));
        return dst;
      }
      return freg_cache_.GetForRead(guest_v, is_double, pin0, pin1, pin2);
    };
    fn = get_scalar_fp(rn, rm, ra, rd);
    fm = get_scalar_fp(rm, rn, ra, rd);
    fa = get_scalar_fp(ra, rn, rm, rd);
    fd = freg_cache_.ReserveForWrite(rd, is_double, rn, rm, ra);
  }
  if (!use_fcache || freg_cache_.FindSlot(rn) < 0) {
    vreg_cache_.FlushReg(rn);
  }
  if (!use_fcache || freg_cache_.FindSlot(rm) < 0) {
    vreg_cache_.FlushReg(rm);
  }
  if (!use_fcache || freg_cache_.FindSlot(ra) < 0) {
    vreg_cache_.FlushReg(ra);
  }
  vreg_cache_.InvalidateReg(rd);
  const bool strict_nan = StrictFpNanGuardsEnabled();
  Asm::Label* resume = nullptr;
  Asm::Label* slow = nullptr;
  if (strict_nan || !fpcr_zero_verified_) {
    resume = as_.MakeLabel();
    slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(slow);
  }
  const bool direct_fd =
      use_fcache && (!strict_nan || (rd != rn && rd != rm && rd != ra));
  const Asm::FpRegister fout = direct_fd ? fd : kFpTmp3;

  // ARM64 -> RV64 FMA sign mapping:
  //   FMADD  (o1=0, o0=0): +Ra + Rn*Rm  -> RV64 Fmadd(Rn, Rm, Ra)
  //   FMSUB  (o1=0, o0=1): +Ra - Rn*Rm  -> RV64 Fnmsub(Rn, Rm, Ra)
  //   FNMADD (o1=1, o0=0): -Ra - Rn*Rm  -> RV64 Fnmadd(Rn, Rm, Ra)
  //   FNMSUB (o1=1, o0=1): -Ra + Rn*Rm  -> RV64 Fmsub(Rn, Rm, Ra)
  if (is_double) {
    if (!use_fcache) {
      as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rn)});
      as_.Fld(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rm)});
      as_.Fld(kFpTmp2, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(ra)});
    }
    if (!o1 && !o0) {
      as_.FmaddD(fout, fn, fm, fa, Asm::Rounding::kRne);
    } else if (!o1 && o0) {
      as_.FnmsubD(fout, fn, fm, fa, Asm::Rounding::kRne);
    } else if (o1 && !o0) {
      as_.FnmaddD(fout, fn, fm, fa, Asm::Rounding::kRne);
    } else {
      as_.FmsubD(fout, fn, fm, fa, Asm::Rounding::kRne);
    }
    if (strict_nan) {
      as_.FeqD(Rv64RegisterCache::kScratchReg, fout, fout);
      as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    }
    if (use_fcache) {
      if (!direct_fd) {
        as_.FmvD(fd, kFpTmp3);
      }
      freg_cache_.MarkDirty(rd);
    } else {
      EmitStoreScalarF64(&as_, rd, kFpTmp3);
    }
  } else {
    if (!use_fcache) {
      as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rn)});
      as_.Flw(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(rm)});
      as_.Flw(kFpTmp2, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(ra)});
    }
    if (!o1 && !o0) {
      as_.FmaddS(fout, fn, fm, fa, Asm::Rounding::kRne);
    } else if (!o1 && o0) {
      as_.FnmsubS(fout, fn, fm, fa, Asm::Rounding::kRne);
    } else if (o1 && !o0) {
      as_.FnmaddS(fout, fn, fm, fa, Asm::Rounding::kRne);
    } else {
      as_.FmsubS(fout, fn, fm, fa, Asm::Rounding::kRne);
    }
    if (strict_nan) {
      as_.FeqS(Rv64RegisterCache::kScratchReg, fout, fout);
      as_.Beqz(Rv64RegisterCache::kScratchReg, *slow);
    }
    if (use_fcache) {
      if (!direct_fd) {
        as_.FmvS(fd, kFpTmp3);
      }
      freg_cache_.MarkDirty(rd);
    } else {
      EmitStoreScalarF32(&as_, rd, kFpTmp3);
    }
  }
  if (resume != nullptr) {
    as_.Bind(resume);
  }
}

void LiteTranslator::EmitMaterializePendingFpCompare(const PendingFpCompare& cmp) {
  Asm::FpRegister fm = cmp.fm;
  if (cmp.with_zero) {
    fm = kFpTmp1;
    if (cmp.is_double) {
      as_.FmvDX(fm, as_.zero);
    } else {
      as_.FmvWX(fm, as_.zero);
    }
  }
  Register lt = Rv64RegisterCache::kLazyFlagLhsReg;
  Register eq = Rv64RegisterCache::kLazyFlagRhsReg;
  Register gt = Rv64RegisterCache::kScratchReg;
  if (cmp.is_double) {
    as_.FeqD(eq, cmp.fn, fm);
    as_.FltD(lt, cmp.fn, fm);
    as_.FltD(gt, fm, cmp.fn);
  } else {
    as_.FeqS(eq, cmp.fn, fm);
    as_.FltS(lt, cmp.fn, fm);
    as_.FltS(gt, fm, cmp.fn);
  }
  // Handle unordered (NaN) accurately: eq == 0 && lt == 0 && gt == 0 -> kFlagsFpUnordered (0x0101).
  auto* unordered = as_.MakeLabel();
  auto* done = as_.MakeLabel();
  as_.Or(gt, gt, eq);
  as_.Or(gt, gt, lt);
  as_.Beqz(gt, *unordered);
  EmitMaterializeLazyFlagsForOp(Rv64LazyFlagOp::kFpOrd);
  as_.Jal(as_.zero, *done);
  as_.Bind(unordered);
  as_.Li(gt, static_cast<int64_t>(kFlagsFpUnordered));
  as_.Sh(gt,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
  as_.Mv(Rv64RegisterCache::kLazyFlagOpReg, as_.zero);
  as_.Bind(done);
  lazy_flag_op_ = Rv64LazyFlagOp::kNone;
}

void LiteTranslator::EmitBranchOnFpCompare(const PendingFpCompare& cmp,
                                           Condition cond,
                                           const Asm::Label& target) {
  Asm::FpRegister fn = cmp.fn;
  Asm::FpRegister fm = cmp.fm;
  if (cmp.with_zero) {
    fm = kFpTmp1;
    if (cmp.is_double) {
      as_.FmvDX(fm, as_.zero);
    } else {
      as_.FmvWX(fm, as_.zero);
    }
  }
  Register scr = Rv64RegisterCache::kScratchReg;
  auto emit_eq = [&](Asm::FpRegister a, Asm::FpRegister b) {
    if (cmp.is_double) as_.FeqD(scr, a, b);
    else as_.FeqS(scr, a, b);
  };
  auto emit_lt = [&](Asm::FpRegister a, Asm::FpRegister b) {
    if (cmp.is_double) as_.FltD(scr, a, b);
    else as_.FltS(scr, a, b);
  };
  auto emit_le = [&](Asm::FpRegister a, Asm::FpRegister b) {
    if (cmp.is_double) as_.FleD(scr, a, b);
    else as_.FleS(scr, a, b);
  };
  // Exact ARM64 FCMP NZCV semantics across {LT(1000), EQ(0110), GT(0010), UN(0011)}:
  switch (cond) {
    case Condition::kEq:  // Z==1 -> EQ
      emit_eq(fn, fm);
      as_.Bnez(scr, target);
      return;
    case Condition::kNe:  // Z==0 -> LT|GT|UN
      emit_eq(fn, fm);
      as_.Beqz(scr, target);
      return;
    case Condition::kMi:  // N==1 -> LT
    case Condition::kCc:  // C==0 -> LT
      emit_lt(fn, fm);
      as_.Bnez(scr, target);
      return;
    case Condition::kPl:  // N==0 -> EQ|GT|UN
    case Condition::kCs:  // C==1 -> EQ|GT|UN
      emit_lt(fn, fm);
      as_.Beqz(scr, target);
      return;
    case Condition::kLt:  // N!=V -> LT|UN == !(fm <= fn)
      emit_le(fm, fn);
      as_.Beqz(scr, target);
      return;
    case Condition::kGe:  // N==V -> EQ|GT == (fm <= fn)
      emit_le(fm, fn);
      as_.Bnez(scr, target);
      return;
    case Condition::kGt:  // Z==0 && N==V -> GT == (fm < fn)
      emit_lt(fm, fn);
      as_.Bnez(scr, target);
      return;
    case Condition::kLe:  // Z==1 || N!=V -> LT|EQ|UN == !(fm < fn)
      emit_lt(fm, fn);
      as_.Beqz(scr, target);
      return;
    case Condition::kHi:  // C==1 && Z==0 -> GT|UN == !(fn <= fm)
      emit_le(fn, fm);
      as_.Beqz(scr, target);
      return;
    case Condition::kLs:  // C==0 || Z==1 -> LT|EQ == (fn <= fm)
      emit_le(fn, fm);
      as_.Bnez(scr, target);
      return;
    case Condition::kVs:
    case Condition::kVc: {
      // Unordered iff !(eq | lt | gt).
      Register t0 = Rv64RegisterCache::kLazyFlagLhsReg;
      Register t1 = Rv64RegisterCache::kLazyFlagRhsReg;
      if (cmp.is_double) {
        as_.FeqD(t0, fn, fm);
        as_.FltD(t1, fn, fm);
        as_.FltD(scr, fm, fn);
      } else {
        as_.FeqS(t0, fn, fm);
        as_.FltS(t1, fn, fm);
        as_.FltS(scr, fm, fn);
      }
      as_.Or(scr, scr, t0);
      as_.Or(scr, scr, t1);
      if (cond == Condition::kVs) {
        as_.Beqz(scr, target);
      } else {
        as_.Bnez(scr, target);
      }
      return;
    }
    case Condition::kAl:
    case Condition::kNv:
      as_.Jal(as_.zero, target);
      return;
  }
}

void LiteTranslator::FpCompare(const Decoder::FpCompareArgs& args) {
  if (args.ftype != 0b00 && args.ftype != 0b01) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  vreg_cache_.FlushReg(args.rn);
  if (!args.with_zero) {
    vreg_cache_.FlushReg(args.rm);
  }
  // For ordered operands (eq|lt|gt != 0) with default FPCR==0, FCMPE (signal_nans=true)
  // sets the exact same NZCV flags as FCMP without raising FPSR.IOC. Unordered (NaN)
  // operands always branch to *slow so the interpreter sets kFlagsFpUnordered and IOC.
  DiscardLazyFlags();
  bool is_double = (args.ftype == 0b01);
  const bool use_fcache = freg_cache_.enabled();
  const bool strict_nan = StrictFpNanGuardsEnabled();
  Asm::FpRegister fn = kFpTmp0;
  Asm::FpRegister fm = kFpTmp1;
  if (use_fcache) {
    fn = freg_cache_.GetForRead(args.rn, is_double, args.with_zero ? Rv64FpRegCache::kInvalidGuestV : args.rm);
    if (!args.with_zero) {
      fm = freg_cache_.GetForRead(args.rm, is_double, args.rn);
    }
  }
  // Fast fusion path: defer FCMP/FCMPE directly into the immediately following B.cond
  // (1 RV64 feq/flt + 1 beqz/bnez, exact for all IEEE-754 inputs including NaN!).
  if (use_fcache && !strict_nan && next_insn_is_bcond_) {
    if (!fpcr_zero_verified_) {
      auto* resume = as_.MakeLabel();
      auto* slow = AddDeferredFallback(resume, /*exit_after_interpret=*/true);
      EmitGuardDefaultFpcr(slow);
      as_.Bind(resume);
    }
    pending_fp_cmp_.valid = true;
    pending_fp_cmp_.is_double = is_double;
    pending_fp_cmp_.with_zero = args.with_zero;
    pending_fp_cmp_.fn = fn;
    pending_fp_cmp_.fm = fm;
    return;
  }
  auto* resume = as_.MakeLabel();
  auto* slow = AddDeferredFallback(resume, /*exit_after_interpret=*/true);
  EmitGuardDefaultFpcr(slow);

  if (is_double) {
    if (!use_fcache) {
      as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
    }
    if (args.with_zero) {
      as_.FmvDX(kFpTmp1, as_.zero);
      fm = kFpTmp1;
    } else if (!use_fcache) {
      as_.Fld(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rm)});
    }
  } else {
    if (!use_fcache) {
      as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rn)});
    }
    if (args.with_zero) {
      as_.FmvWX(kFpTmp1, as_.zero);
      fm = kFpTmp1;
    } else if (!use_fcache) {
      as_.Flw(kFpTmp1, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rm)});
    }
  }

  // Write ordered compare bits directly into lazy flag regs (s9 = lt, s10 = eq)
  // so subsequent B.cond / CSEL / FCSEL avoid packing/storing/reloading cpu.flags.
  // If eq == 0 && lt == 0 && gt == 0 -> unordered (NaN): branch to slowpath so
  // interpreter sets kFlagsFpUnordered AND FPSR.IOC and exits to pc_ + 4.
  Register lt = Rv64RegisterCache::kLazyFlagLhsReg;
  Register eq = Rv64RegisterCache::kLazyFlagRhsReg;
  Register gt = Rv64RegisterCache::kScratchReg;
  if (is_double) {
    as_.FeqD(eq, fn, fm);
    as_.FltD(lt, fn, fm);
    as_.FltD(gt, fm, fn);
  } else {
    as_.FeqS(eq, fn, fm);
    as_.FltS(lt, fn, fm);
    as_.FltS(gt, fm, fn);
  }

  as_.Or(gt, gt, eq);
  as_.Or(gt, gt, lt);
  as_.Beqz(gt, *slow);

  if (flags_live_) {
    as_.Li(Rv64RegisterCache::kLazyFlagOpReg, static_cast<int64_t>(Rv64LazyFlagOp::kFpOrd));
    lazy_flag_op_ = Rv64LazyFlagOp::kFpOrd;
  }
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
  vreg_cache_.FlushReg(rn);
  vreg_cache_.FlushReg(rm);
  vreg_cache_.InvalidateReg(rd);
  const bool is_double = (ftype == 0b01);

  if (freg_cache_.enabled()) {
    auto fn = freg_cache_.GetForRead(rn, is_double, rm, rd);
    auto fm = freg_cache_.GetForRead(rm, is_double, rn, rd);
    auto fd = freg_cache_.AcquireForWrite(rd, is_double, rn, rm);
    auto* take_false = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
      EmitBranchOnLazyCondition(lazy_flag_op_, cond, /*invert=*/true, *take_false);
    } else {
      ScopedTemp cond_val(&reg_cache_);
      EmitEvalCondition(cond_val, cond);
      as_.Beqz(cond_val, *take_false);
    }
    if (fd != fn) {
      if (is_double) as_.FmvD(fd, fn);
      else as_.FmvS(fd, fn);
    }
    as_.Jal(as_.zero, *done);
    as_.Bind(take_false);
    if (fd != fm) {
      if (is_double) as_.FmvD(fd, fm);
      else as_.FmvS(fd, fm);
    }
    as_.Bind(done);
    return;
  }

  freg_cache_.FlushReg(rn);
  freg_cache_.FlushReg(rm);
  freg_cache_.InvalidateReg(rd);
  auto* take_false = as_.MakeLabel();
  auto* done = as_.MakeLabel();
  ScopedTemp cond_val(&reg_cache_);
  if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
    EmitBranchOnLazyCondition(lazy_flag_op_, cond, /*invert=*/true, *take_false);
  } else {
    EmitEvalCondition(cond_val, cond);
    as_.Beqz(cond_val, *take_false);
  }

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
  freg_cache_.FlushAll();

  using Op = Decoder::AdvSimdThreeSameOpcode;

  // Bitwise vector operations operate on 8-bit lanes (16 bytes for Q=1, 8 bytes for Q=0).
  if (args.opcode == Op::kAnd || args.opcode == Op::kOrr || args.opcode == Op::kEor ||
      args.opcode == Op::kBic || args.opcode == Op::kOrn || args.opcode == Op::kBsl ||
      args.opcode == Op::kBit || args.opcode == Op::kBif) {
    const bool use_cache = args.q && vreg_cache_.enabled();
    if (!use_cache) {
      vreg_cache_.FlushReg(args.rn);
      vreg_cache_.FlushReg(args.rm);
      if (args.opcode == Op::kBsl || args.opcode == Op::kBit || args.opcode == Op::kBif) {
        vreg_cache_.FlushReg(args.rd);
      }
      vreg_cache_.InvalidateReg(args.rd);
    }
    vreg_cache_.EnsureVtype(args.q ? 16 : 8, Asm::Vsew::kE8);
    Asm::VRegister vn = as_.v1;
    Asm::VRegister vm = as_.v2;
    const bool direct_bit = use_cache && (args.opcode == Op::kAnd || args.opcode == Op::kOrr ||
                                          args.opcode == Op::kEor);
    Asm::VRegister vd = as_.v3;
    if (use_cache) {
      vn = vreg_cache_.GetForRead128(args.rn, 0, args.rm, args.rd);
      vm = vreg_cache_.GetForRead128(args.rm, 0, args.rn, args.rd);
      if (direct_bit) {
        vd = vreg_cache_.AcquireForWrite128(args.rd, 0, args.rn, args.rm);
      }
    } else {
      EmitLoadVReg(&as_, as_.v1, args.rn, 0);
      EmitLoadVReg(&as_, as_.v2, args.rm, 0);
    }
    switch (args.opcode) {
      case Op::kAnd:
        as_.VandVV(vd, vn, vm);
        break;
      case Op::kOrr:
        as_.VorVV(vd, vn, vm);
        break;
      case Op::kEor:
        as_.VxorVV(vd, vn, vm);
        break;
      case Op::kBic:
        if (device_arch_info::GetRiscv64Capabilities().has_zvbb) {
          as_.VandnVV(as_.v3, vn, vm);
        } else {
          as_.VxorVI(as_.v4, vm, -1);
          as_.VandVV(as_.v3, vn, as_.v4);
        }
        break;
      case Op::kOrn:
        as_.VxorVI(as_.v4, vm, -1);
        as_.VorVV(as_.v3, vn, as_.v4);
        break;
      case Op::kBsl: {
        // Vd = (Vd & Vn) | (~Vd & Vm)
        Asm::VRegister vd_in = use_cache ? vreg_cache_.GetForRead128(args.rd, 0, args.rn, args.rm)
                                         : (EmitLoadVReg(&as_, as_.v3, args.rd, 0), as_.v3);
        as_.VandVV(as_.v4, vd_in, vn);
        as_.VxorVI(as_.v5, vd_in, -1);
        as_.VandVV(as_.v5, as_.v5, vm);
        as_.VorVV(as_.v3, as_.v4, as_.v5);
        break;
      }
      case Op::kBit: {
        // Vd = (Vm & Vn) | (~Vm & Vd)
        Asm::VRegister vd_in = use_cache ? vreg_cache_.GetForRead128(args.rd, 0, args.rn, args.rm)
                                         : (EmitLoadVReg(&as_, as_.v3, args.rd, 0), as_.v3);
        as_.VandVV(as_.v4, vm, vn);
        as_.VxorVI(as_.v5, vm, -1);
        as_.VandVV(as_.v5, as_.v5, vd_in);
        as_.VorVV(as_.v3, as_.v4, as_.v5);
        break;
      }
      case Op::kBif: {
        // Vd = (~Vm & Vn) | (Vm & Vd)
        Asm::VRegister vd_in = use_cache ? vreg_cache_.GetForRead128(args.rd, 0, args.rn, args.rm)
                                         : (EmitLoadVReg(&as_, as_.v3, args.rd, 0), as_.v3);
        as_.VxorVI(as_.v4, vm, -1);
        as_.VandVV(as_.v4, as_.v4, vn);
        as_.VandVV(as_.v5, vm, vd_in);
        as_.VorVV(as_.v3, as_.v4, as_.v5);
        break;
      }
      default:
        break;
    }
    if (use_cache) {
      if (!direct_bit) {
        auto out_vd = vreg_cache_.AcquireForWrite128(args.rd, 0);
        as_.VmvVV(out_vd, as_.v3);
      }
    } else {
      EmitStoreVReg(&as_, as_.v3, args.rd, 0, args.q);
    }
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
    const bool use_cache = args.q && vreg_cache_.enabled();
    if (!use_cache) {
      vreg_cache_.FlushReg(args.rn);
      vreg_cache_.FlushReg(args.rm);
      if (args.opcode == Op::kMla || args.opcode == Op::kMls) {
        vreg_cache_.FlushReg(args.rd);
      }
      vreg_cache_.InvalidateReg(args.rd);
    }
    if (!EmitNeonVsetivli(&vreg_cache_, args.size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    const bool direct_int =
        use_cache && (args.opcode == Op::kAdd || args.opcode == Op::kSub ||
                      args.opcode == Op::kMul || args.opcode == Op::kMla ||
                      args.opcode == Op::kMls || args.opcode == Op::kSmax ||
                      args.opcode == Op::kSmin || args.opcode == Op::kUmax ||
                      args.opcode == Op::kUmin);
    Asm::VRegister vn = as_.v1;
    Asm::VRegister vm = as_.v2;
    Asm::VRegister vd = as_.v3;
    if (use_cache) {
      vn = vreg_cache_.GetForRead128(args.rn, args.size, args.rm, args.rd);
      vm = vreg_cache_.GetForRead128(args.rm, args.size, args.rn, args.rd);
      if (direct_int) {
        if (args.opcode == Op::kMla || args.opcode == Op::kMls) {
          vd = vreg_cache_.GetForRead128(args.rd, args.size, args.rn, args.rm);
          vreg_cache_.MarkDirty(args.rd);
        } else {
          vd = vreg_cache_.AcquireForWrite128(args.rd, args.size, args.rn, args.rm);
        }
      }
    } else {
      EmitLoadVReg(&as_, as_.v1, args.rn, args.size);
      EmitLoadVReg(&as_, as_.v2, args.rm, args.size);
    }

    switch (args.opcode) {
      case Op::kAdd:
        as_.VaddVV(vd, vn, vm);
        break;
      case Op::kSub:
        as_.VsubVV(vd, vn, vm);
        break;
      case Op::kMul:
        as_.VmulVV(vd, vn, vm);
        break;
      case Op::kMla:
        if (!use_cache) {
          EmitLoadVReg(&as_, as_.v3, args.rd, args.size);
        }
        as_.VmaccVV(vd, vn, vm);
        break;
      case Op::kMls:
        if (!use_cache) {
          EmitLoadVReg(&as_, as_.v3, args.rd, args.size);
        }
        as_.VnmsacVV(vd, vn, vm);
        break;
      case Op::kSmax:
        as_.VmaxVV(vd, vn, vm);
        break;
      case Op::kSmin:
        as_.VminVV(vd, vn, vm);
        break;
      case Op::kUmax:
        as_.VmaxuVV(vd, vn, vm);
        break;
      case Op::kUmin:
        as_.VminuVV(vd, vn, vm);
        break;
      case Op::kCmeq:
        as_.VmseqVV(as_.v0, vn, vm);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmgt:
        as_.VmsltVV(as_.v0, vm, vn);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmge:
        as_.VmsleVV(as_.v0, vm, vn);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmhi:
        as_.VmsltuVV(as_.v0, vm, vn);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmhs:
        as_.VmsleuVV(as_.v0, vm, vn);
        as_.VmvVI(as_.v4, 0);
        as_.VmergeVIM(as_.v3, as_.v4, -1);
        break;
      case Op::kCmtst:
        as_.VandVV(as_.v4, vn, vm);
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
        if (args.opcode == Op::kSqadd) as_.VsaddVV(as_.v3, vn, vm);
        else if (args.opcode == Op::kUqadd) as_.VsadduVV(as_.v3, vn, vm);
        else if (args.opcode == Op::kSqsub) as_.VssubVV(as_.v3, vn, vm);
        else as_.VssubuVV(as_.v3, vn, vm);
        ScopedTemp tmp(&reg_cache_);
        EmitMirrorVxsatToFpsrQc(&as_, tmp);
        break;
      }
      default:
        break;
    }
    if (use_cache) {
      if (!direct_int) {
        auto out_vd = vreg_cache_.AcquireForWrite128(args.rd, args.size);
        as_.VmvVV(out_vd, as_.v3);
      }
    } else {
      EmitStoreVReg(&as_, as_.v3, args.rd, args.size, args.q);
    }
    return;
  }

  // Variable signed/unsigned vector shift (SSHL / USHL).
  if (args.opcode == Op::kSshl || args.opcode == Op::kUshl) {
    const bool use_cache = args.q && vreg_cache_.enabled();
    if (!use_cache) {
      vreg_cache_.FlushReg(args.rn);
      vreg_cache_.FlushReg(args.rm);
      vreg_cache_.InvalidateReg(args.rd);
    }
    if (!EmitNeonVsetivli(&vreg_cache_, args.size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    const uint8_t esize = static_cast<uint8_t>(8u << args.size);
    Asm::VRegister vn = as_.v1;
    Asm::VRegister vm = as_.v2;
    if (use_cache) {
      vn = vreg_cache_.GetForRead128(args.rn, args.size, args.rm, args.rd);
      vm = vreg_cache_.GetForRead128(args.rm, args.size, args.rn, args.rd);
    } else {
      EmitLoadVReg(&as_, as_.v1, args.rn, args.size);
      EmitLoadVReg(&as_, as_.v2, args.rm, args.size);
    }
    // Extract signed 8-bit shift count from low byte of each Vm lane into v7.
    if (esize == 8) {
      as_.VmvVV(as_.v7, vm);
    } else {
      const uint8_t pad = static_cast<uint8_t>(esize - 8);
      if (pad < 32) {
        as_.VsllVI(as_.v7, vm, pad);
        as_.VsraVI(as_.v7, as_.v7, pad);
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, pad);
        as_.VsllVX(as_.v7, vm, Rv64RegisterCache::kScratchReg);
        as_.VsraVX(as_.v7, as_.v7, Rv64RegisterCache::kScratchReg);
      }
    }
    // Left-shift path (shift >= 0): v3 = (shift >= esize) ? 0 : (vn << shift).
    as_.Li(Rv64RegisterCache::kScratchReg, esize);
    as_.VmvVX(as_.v6, Rv64RegisterCache::kScratchReg);
    as_.VsllVV(as_.v3, vn, as_.v7);
    as_.VmsleuVV(as_.v0, as_.v6, as_.v7);  // unsigned: esize <= shift (also catches negative, overwritten below)
    as_.VmergeVIM(as_.v3, as_.v3, 0);

    // Right-shift path (shift < 0): rshift = -shift (> 0).
    as_.VrsubVI(as_.v5, as_.v7, 0);
    if (args.opcode == Op::kUshl) {
      as_.VsrlVV(as_.v4, vn, as_.v5);
      as_.VmsleuVV(as_.v0, as_.v6, as_.v5);  // rshift >= esize -> 0
      as_.VmergeVIM(as_.v4, as_.v4, 0);
    } else {
      // Signed right shift by >= esize replicates the sign bit (clamp rshift to esize - 1).
      as_.Li(Rv64RegisterCache::kScratchReg, esize - 1);
      as_.VmvVX(as_.v6, Rv64RegisterCache::kScratchReg);
      as_.VminuVV(as_.v5, as_.v5, as_.v6);
      as_.VsraVV(as_.v4, vn, as_.v5);
    }
    // Select right-shift result where shift < 0 (v7 <= -1).
    as_.VmsleVI(as_.v0, as_.v7, -1);
    as_.VmergeVVM(as_.v3, as_.v3, as_.v4);
    if (use_cache) {
      auto vd = vreg_cache_.AcquireForWrite128(args.rd, args.size);
      as_.VmvVV(vd, as_.v3);
    } else {
      EmitStoreVReg(&as_, as_.v3, args.rd, args.size, args.q);
    }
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
    const bool use_cache = args.q && vreg_cache_.enabled();
    uint8_t lane_size = is_double ? 3 : 2;
    uint8_t vl = is_double ? 2 : (args.q ? 4 : 2);
    if (!use_cache) {
      vreg_cache_.FlushReg(args.rn);
      vreg_cache_.FlushReg(args.rm);
      if (args.opcode == Op::kFmlaV || args.opcode == Op::kFmlsV) {
        vreg_cache_.FlushReg(args.rd);
      }
      vreg_cache_.InvalidateReg(args.rd);
    }
    vreg_cache_.EnsureVtype(vl, is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32);
    Asm::VRegister vn = as_.v1;
    Asm::VRegister vm = as_.v2;
    Asm::VRegister vd_cached = as_.v3;
    if (use_cache) {
      vn = vreg_cache_.GetForRead128(args.rn, lane_size, args.rm, args.rd);
      vm = vreg_cache_.GetForRead128(args.rm, lane_size, args.rn, args.rd);
      if (args.opcode == Op::kFmlaV || args.opcode == Op::kFmlsV) {
        vd_cached = vreg_cache_.GetForRead128(args.rd, lane_size, args.rn, args.rm);
      } else {
        vd_cached = vreg_cache_.ReserveForWrite128(args.rd, lane_size, args.rn, args.rm);
      }
    }
    const bool strict_nan = StrictFpNanGuardsEnabled();
    Asm::Label* resume = nullptr;
    Asm::Label* slow = nullptr;
    if (strict_nan || !fpcr_zero_verified_) {
      resume = as_.MakeLabel();
      slow = AddDeferredFallback(resume);
      EmitGuardDefaultFpcr(slow);
    }

    if (!use_cache) {
      EmitLoadVReg(&as_, as_.v1, args.rn, lane_size);
      EmitLoadVReg(&as_, as_.v2, args.rm, lane_size);
    }

    const bool direct_vd =
        use_cache && (args.opcode != Op::kFmlaV && args.opcode != Op::kFmlsV) &&
        (!strict_nan || (args.rd != args.rn && args.rd != args.rm));
    const Asm::VRegister vout = direct_vd ? vd_cached : as_.v3;

    switch (args.opcode) {
      case Op::kFaddV:
        as_.VfaddVV(vout, vn, vm);
        break;
      case Op::kFsubV:
        as_.VfsubVV(vout, vn, vm);
        break;
      case Op::kFmulV:
        as_.VfmulVV(vout, vn, vm);
        break;
      case Op::kFdivV:
        as_.VfdivVV(vout, vn, vm);
        break;
      case Op::kFmlaV:
        if (use_cache) {
          if (!strict_nan) {
            as_.VfmaccVV(vd_cached, vn, vm);
            break;
          }
          as_.VmvVV(as_.v3, vd_cached);
        } else {
          EmitLoadVReg(&as_, as_.v3, args.rd, lane_size);
        }
        as_.VfmaccVV(as_.v3, vn, vm);
        break;
      case Op::kFmlsV:
        if (use_cache) {
          if (!strict_nan) {
            as_.VfnmsacVV(vd_cached, vn, vm);
            break;
          }
          as_.VmvVV(as_.v3, vd_cached);
        } else {
          EmitLoadVReg(&as_, as_.v3, args.rd, lane_size);
        }
        as_.VfnmsacVV(as_.v3, vn, vm);
        break;
      default:
        break;
    }

    if (strict_nan) {
      // Check if any output lane is NaN (vout != vout -> mask nonzero) and fall back
      // to interpreter for bit-exact ARM NaN payload propagation and FPSR.IOC.
      as_.VmfneVV(as_.v0, vout, vout);
      as_.VmvXS(Rv64RegisterCache::kScratchReg, as_.v0);
      as_.Andi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, (1 << vl) - 1);
      as_.Bnez(Rv64RegisterCache::kScratchReg, *slow);
    }

    if (use_cache) {
      if (!direct_vd &&
          (strict_nan || (args.opcode != Op::kFmlaV && args.opcode != Op::kFmlsV))) {
        as_.VmvVV(vd_cached, as_.v3);
      }
      vreg_cache_.MarkDirty(args.rd);
    } else {
      EmitStoreVReg(&as_, as_.v3, args.rd, lane_size, args.q);
    }
    if (resume != nullptr) {
      as_.Bind(resume);
    }
    return;
  }

  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::AdvSimdCopy(const Decoder::AdvSimdCopyArgs& args) {
  if (!rvv128_enabled_) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  // Accelerate DUP (general), DUP (element), and DUP (scalar) with RVV!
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

  // Fast-path for scalar MOV Dd, Vn.D[idx] / MOV Sd, Vn.S[idx]: extract straight
  // into freg_cache_ without flushing the other 11 live scalar FP registers!
  if (args.opcode == Decoder::AdvSimdCopyOpcode::kDupScalar && (size == 2 || size == 3) &&
      index < (16u >> size) && freg_cache_.enabled()) {
    const bool is_double = (size == 3);
    const int vslot = (args.rn < 32) ? vreg_cache_.FindSlot(args.rn) : -1;
    if (vslot >= 0) {
      const uint8_t vl = is_double ? 2 : 4;
      const Asm::Vsew sew = is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32;
      const Asm::VRegister vn = Rv64VectorCache::SlotVReg(static_cast<size_t>(vslot));
      vreg_cache_.EnsureVtype(vl, sew);
      vreg_cache_.InvalidateReg(args.rd);
      Asm::FpRegister fd = freg_cache_.AcquireForWrite(args.rd, is_double);
      if (index == 0) {
        as_.VfmvFS(fd, vn);
      } else {
        as_.VslidedownVI(as_.v1, vn, index);
        as_.VfmvFS(fd, as_.v1);
      }
      return;
    }
    const int32_t src_off = SimdRegOffset(args.rn) + static_cast<int32_t>(index << size);
    freg_cache_.FlushReg(args.rn);
    vreg_cache_.InvalidateReg(args.rd);
    Asm::FpRegister fd = freg_cache_.AcquireForWrite(args.rd, is_double);
    if (is_double) {
      as_.Fld(fd, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
    } else {
      as_.Flw(fd, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
    }
    return;
  }

  freg_cache_.FlushAll();
  vreg_cache_.InvalidateVtype();
  if (args.rn < 32) {
    vreg_cache_.FlushReg(args.rn);
  }
  if (args.rd < 32) {
    vreg_cache_.FlushReg(args.rd);
    vreg_cache_.InvalidateReg(args.rd);
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kDupGeneral && size <= 3) {
    if (!EmitNeonVsetivli(&vreg_cache_, size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    Register src = (args.rn == 31) ? as_.zero : GetReg(args.rn);
    as_.VmvVX(as_.v1, src);
    EmitStoreVReg(&as_, as_.v1, args.rd, size, args.q);
    return;
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kDupElement && size <= 3 && index < 32) {
    if (!EmitNeonVsetivli(&vreg_cache_, size, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    // Load full 128-bit source first if index lies in upper half (e.g. Q=0 reading Vn.B[12]).
    uint8_t src_vl = static_cast<uint8_t>(16u >> size);
    vreg_cache_.EnsureVtype(src_vl, static_cast<Asm::Vsew>(size));
    EmitLoadVReg(&as_, as_.v1, args.rn, size);
    EmitNeonVsetivli(&vreg_cache_, size, args.q);
    as_.VrgatherVI(as_.v2, as_.v1, index);
    EmitStoreVReg(&as_, as_.v2, args.rd, size, args.q);
    return;
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kDupScalar && size <= 3 &&
      index < (16u >> size)) {
    const int32_t src_off = SimdRegOffset(args.rn) + static_cast<int32_t>(index << size);
    const int32_t dst_off = SimdRegOffset(args.rd);
    ScopedTemp val(&reg_cache_);
    switch (size) {
      case 0:
        as_.Lbu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
        as_.Sb(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
      case 1:
        as_.Lhu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
        as_.Sh(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
      case 2:
        as_.Lwu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
        as_.Sw(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
      case 3:
        as_.Ld(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        as_.Sd(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
        return;
    }
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kInsGeneral && size <= 3 &&
      index < (16u >> size)) {
    const int32_t dst_off = SimdRegOffset(args.rd) + static_cast<int32_t>(index << size);
    Register src = (args.rn == 31) ? as_.zero : GetReg(args.rn);
    switch (size) {
      case 0:
        as_.Sb(src, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
      case 1:
        as_.Sh(src, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
      case 2:
        as_.Sw(src, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
      case 3:
        as_.Sd(src, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
        return;
    }
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kUmov && size <= 3 &&
      index < (16u >> size)) {
    if (args.rd == 31) {
      return;
    }
    const int32_t src_off = SimdRegOffset(args.rn) + static_cast<int32_t>(index << size);
    ScopedTemp val(&reg_cache_);
    switch (size) {
      case 0:
        as_.Lbu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        SetReg(args.rd, val);
        return;
      case 1:
        as_.Lhu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        SetReg(args.rd, val);
        return;
      case 2:
        as_.Lwu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        SetReg(args.rd, val);
        return;
      case 3:
        as_.Ld(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
        SetReg(args.rd, val);
        return;
    }
  }

  if (args.opcode == Decoder::AdvSimdCopyOpcode::kInsElement && size <= 3 &&
      index < (16u >> size)) {
    const uint8_t src_index = static_cast<uint8_t>(args.imm4 >> size);
    if (src_index < (16u >> size)) {
      const int32_t src_off = SimdRegOffset(args.rn) + static_cast<int32_t>(src_index << size);
      const int32_t dst_off = SimdRegOffset(args.rd) + static_cast<int32_t>(index << size);
      ScopedTemp val(&reg_cache_);
      switch (size) {
        case 0:
          as_.Lbu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
          as_.Sb(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
          return;
        case 1:
          as_.Lhu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
          as_.Sh(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
          return;
        case 2:
          as_.Lwu(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
          as_.Sw(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
          return;
        case 3:
          as_.Ld(val, {.base = Rv64RegisterCache::kStateReg, .disp = src_off});
          as_.Sd(val, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
          return;
      }
    }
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
  freg_cache_.FlushAll();
  const bool use_cache = q && vreg_cache_.enabled();
  if (!use_cache) {
    vreg_cache_.FlushReg(rn);
    vreg_cache_.FlushReg(rm);
    vreg_cache_.InvalidateReg(rd);
  }
  // EXT Vd, Vn, Vm, #index:
  //   low (len - index) bytes = Vn[index .. len-1]  (vslidedown.vi)
  //   high (index) bytes      = Vm[0 .. index-1]    (vslideup.vi by len - index)
  vreg_cache_.EnsureVtype(len, Asm::Vsew::kE8);
  Asm::VRegister vn = use_cache ? vreg_cache_.GetForRead128(rn, 0, rm, rd)
                                : (EmitLoadVReg(&as_, as_.v1, rn, 0), as_.v1);
  if (index == 0) {
    if (use_cache) {
      as_.VmvVV(vreg_cache_.AcquireForWrite128(rd, 0), vn);
    } else {
      EmitStoreVReg(&as_, vn, rd, 0, q);
    }
    return;
  }
  Asm::VRegister vm = use_cache ? vreg_cache_.GetForRead128(rm, 0, rn, rd)
                                : (EmitLoadVReg(&as_, as_.v2, rm, 0), as_.v2);
  as_.VslidedownVI(as_.v3, vn, index);
  as_.VslideupVI(as_.v3, vm, static_cast<uint8_t>(len - index));
  if (use_cache) {
    as_.VmvVV(vreg_cache_.AcquireForWrite128(rd, 0), as_.v3);
  } else {
    EmitStoreVReg(&as_, as_.v3, rd, 0, q);
  }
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
  freg_cache_.FlushAll();
  // Load full 16-byte table from Vn at VL=16 so vrgather sees all 16 table entries.
  const bool use_cache = q && vreg_cache_.enabled();
  if (!use_cache) {
    vreg_cache_.FlushReg(rn);
    vreg_cache_.FlushReg(rm);
    vreg_cache_.InvalidateReg(rd);
  }
  vreg_cache_.EnsureVtype(16, Asm::Vsew::kE8);
  Asm::VRegister vn = use_cache ? vreg_cache_.GetForRead128(rn, 0, rm, rd)
                                : (EmitLoadVReg(&as_, as_.v1, rn, 0), as_.v1);
  Asm::VRegister vm = use_cache ? vreg_cache_.GetForRead128(rm, 0, rn, rd)
                                : (EmitLoadVReg(&as_, as_.v2, rm, 0), as_.v2);
  const bool need_oob_zero = (device_arch_info::GetRiscv64Capabilities().vlen_bits != 128);
  const bool direct_vd = use_cache && rd != rn && rd != rm;
  Asm::VRegister vd = direct_vd ? vreg_cache_.AcquireForWrite128(rd, 0, rn, rm) : as_.v3;
  as_.VrgatherVV(vd, vn, vm);
  // Preserve 128-bit ASIMD upper-vector-register invariant on VLEN >= 256:
  // when VLMAX > 16, vrgather.vv with index in [16..VLMAX-1] would read stale
  // upper lanes [VLEN-1:128] of v1 instead of returning 0. Force any lane with
  // unsigned index > 15 to 0 so TBL is bit-exact across VLEN=128/256/512.
  if (need_oob_zero) {
    as_.VmsgtuVI(as_.v0, vm, 15);
    as_.VmergeVIM(vd, vd, 0);
  }
  if (use_cache) {
    if (!direct_vd) {
      as_.VmvVV(vreg_cache_.AcquireForWrite128(rd, 0), vd);
    }
  } else {
    if (!q) {
      vreg_cache_.EnsureVtype(8, Asm::Vsew::kE8);
    }
    EmitStoreVReg(&as_, vd, rd, 0, q);
  }
}

// Remaining NEON families cleanly fall back per-instruction to the Tier-0 interpreter.
namespace {

uint64_t ExpandSimdModifiedImm64(uint8_t op, uint8_t cmode, uint8_t abc, uint8_t defgh) {
  const uint8_t imm8 = static_cast<uint8_t>((abc << 5) | defgh);
  uint64_t imm64 = 0;

  if (op == 0) {
    const uint8_t cmode_hi = cmode >> 1;
    switch (cmode_hi) {
      case 0b000:
        imm64 = static_cast<uint64_t>(imm8) | (static_cast<uint64_t>(imm8) << 32);
        break;
      case 0b001:
        imm64 = (static_cast<uint64_t>(imm8) << 8) | (static_cast<uint64_t>(imm8) << 40);
        break;
      case 0b010:
        imm64 = (static_cast<uint64_t>(imm8) << 16) | (static_cast<uint64_t>(imm8) << 48);
        break;
      case 0b011:
        imm64 = (static_cast<uint64_t>(imm8) << 24) | (static_cast<uint64_t>(imm8) << 56);
        break;
      case 0b100:
        for (int i = 0; i < 4; ++i) imm64 |= static_cast<uint64_t>(imm8) << (i * 16);
        break;
      case 0b101:
        for (int i = 0; i < 4; ++i) imm64 |= static_cast<uint64_t>(imm8) << (i * 16 + 8);
        break;
      case 0b110: {
        const uint32_t val =
            !(cmode & 1) ? ((static_cast<uint32_t>(imm8) << 8) | 0xFFu)
                         : ((static_cast<uint32_t>(imm8) << 16) | 0xFFFFu);
        imm64 = static_cast<uint64_t>(val) | (static_cast<uint64_t>(val) << 32);
        break;
      }
      case 0b111:
        if (!(cmode & 1)) {
          for (int i = 0; i < 8; ++i) imm64 |= static_cast<uint64_t>(imm8) << (i * 8);
        } else {
          const uint64_t f = ExpandArmFpImm(imm8, /*is_double=*/false);
          imm64 = f | (f << 32);
        }
        break;
    }
  } else {
    if (cmode == 0b1110) {
      for (int i = 0; i < 8; ++i) {
        if (imm8 & (1u << i)) {
          imm64 |= 0xFFULL << (i * 8);
        }
      }
    } else if (cmode == 0b1111) {
      imm64 = ExpandArmFpImm(imm8, /*is_double=*/true);
    } else {
      return ~ExpandSimdModifiedImm64(0, cmode, abc, defgh);
    }
  }
  return imm64;
}

}  // namespace

void LiteTranslator::SimdModifiedImm(const Decoder::SimdModifiedImmArgs& args) {
  freg_cache_.FlushAll();
  const uint8_t cmode = args.cmode;
  const bool is_orr_bic = ((cmode & 1u) != 0) && ((cmode & 0b1100u) != 0b1100u);
  if (is_orr_bic) {
    vreg_cache_.FlushReg(args.rd);
  }
  vreg_cache_.InvalidateReg(args.rd);
  const uint64_t imm64 = ExpandSimdModifiedImm64(is_orr_bic ? 0 : args.op,
                                                 cmode,
                                                 args.abc,
                                                 args.defgh);
  const int32_t dst_off = SimdRegOffset(args.rd);

  if (!is_orr_bic) {
    if (imm64 == 0) {
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
      return;
    }
    ScopedTemp imm_reg(&reg_cache_);
    as_.Li(imm_reg, static_cast<int64_t>(imm64));
    as_.Sd(imm_reg, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
    if (args.q) {
      as_.Sd(imm_reg, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
    } else {
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
    }
    return;
  }

  // ORR (op=0) or BIC (op=1) vector immediate read-modify-write.
  ScopedTemp imm_reg(&reg_cache_);
  ScopedTemp cur_reg(&reg_cache_);
  const uint64_t eff_imm = (args.op == 0) ? imm64 : ~imm64;
  as_.Li(imm_reg, static_cast<int64_t>(eff_imm));
  as_.Ld(cur_reg, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
  if (args.op == 0) {
    as_.Or(cur_reg, cur_reg, imm_reg);
  } else {
    as_.And(cur_reg, cur_reg, imm_reg);
  }
  as_.Sd(cur_reg, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off});
  if (args.q) {
    as_.Ld(cur_reg, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
    if (args.op == 0) {
      as_.Or(cur_reg, cur_reg, imm_reg);
    } else {
      as_.And(cur_reg, cur_reg, imm_reg);
    }
    as_.Sd(cur_reg, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
  } else {
    as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = dst_off + 8});
  }
}
void LiteTranslator::AdvSimdThreeDiff(const Decoder::AdvSimdThreeDiffArgs& args) {
  freg_cache_.FlushAll();
  if (args.opcode == Decoder::AdvSimdThreeDiffOpcode::kPmull) {
    vreg_cache_.FlushReg(args.rn);
    vreg_cache_.FlushReg(args.rm);
    vreg_cache_.InvalidateReg(args.rd);
    if (args.size == 0b11) {
      if (rvv128_enabled_ && device_arch_info::GetRiscv64Capabilities().has_zvbc) {
        // 64x64->128-bit polynomial multiply using Zvbc vclmul.vv + vclmulh.vv.
        const int32_t lane_off = args.q ? 8 : 0;
        vreg_cache_.EnsureVtype(1, Asm::Vsew::kE64);
        as_.Addi(Rv64RegisterCache::kScratchReg,
                 Rv64RegisterCache::kStateReg,
                 SimdRegOffset(args.rn) + lane_off);
        as_.Vle64V(as_.v1, Rv64RegisterCache::kScratchReg);
        as_.Addi(Rv64RegisterCache::kScratchReg,
                 Rv64RegisterCache::kStateReg,
                 SimdRegOffset(args.rm) + lane_off);
        as_.Vle64V(as_.v2, Rv64RegisterCache::kScratchReg);
        as_.VclmulVV(as_.v3, as_.v1, as_.v2);
        as_.VclmulhVV(as_.v4, as_.v1, as_.v2);
        as_.Addi(Rv64RegisterCache::kScratchReg,
                 Rv64RegisterCache::kStateReg,
                 SimdRegOffset(args.rd));
        as_.Vse64V(as_.v3, Rv64RegisterCache::kScratchReg);
        as_.Addi(Rv64RegisterCache::kScratchReg,
                 Rv64RegisterCache::kStateReg,
                 SimdRegOffset(args.rd) + 8);
        as_.Vse64V(as_.v4, Rv64RegisterCache::kScratchReg);
        return;
      }
      EmitCryptoThunkPmull(DiskRelocSymbol::kCryptoPmull64, args.rd, args.rn, args.rm, args.q);
      return;
    }
    if (args.size == 0b00) {
      EmitCryptoThunkPmull(DiskRelocSymbol::kCryptoPmull8, args.rd, args.rn, args.rm, args.q);
      return;
    }
  }
  if (rvv128_enabled_ && args.size <= 2) {
    using Op = Decoder::AdvSimdThreeDiffOpcode;
    auto sew_for = [](uint8_t sz) -> Asm::Vsew {
      switch (sz) {
        case 0: return Asm::Vsew::kE8;
        case 1: return Asm::Vsew::kE16;
        case 2: return Asm::Vsew::kE32;
        default: return Asm::Vsew::kE64;
      }
    };
    auto emit_vle = [&](Asm::VRegister vd, uint8_t reg, uint8_t sz, int32_t byte_off) {
      as_.Addi(Rv64RegisterCache::kScratchReg,
               Rv64RegisterCache::kStateReg,
               SimdRegOffset(reg) + byte_off);
      switch (sz) {
        case 0: as_.Vle8V(vd, Rv64RegisterCache::kScratchReg); break;
        case 1: as_.Vle16V(vd, Rv64RegisterCache::kScratchReg); break;
        case 2: as_.Vle32V(vd, Rv64RegisterCache::kScratchReg); break;
        default: as_.Vle64V(vd, Rv64RegisterCache::kScratchReg); break;
      }
    };
    auto emit_vse = [&](Asm::VRegister vs, uint8_t reg, uint8_t sz, int32_t byte_off) {
      as_.Addi(Rv64RegisterCache::kScratchReg,
               Rv64RegisterCache::kStateReg,
               SimdRegOffset(reg) + byte_off);
      switch (sz) {
        case 0: as_.Vse8V(vs, Rv64RegisterCache::kScratchReg); break;
        case 1: as_.Vse16V(vs, Rv64RegisterCache::kScratchReg); break;
        case 2: as_.Vse32V(vs, Rv64RegisterCache::kScratchReg); break;
        default: as_.Vse64V(vs, Rv64RegisterCache::kScratchReg); break;
      }
    };

    const uint8_t vl = static_cast<uint8_t>(8u >> args.size);
    const int32_t narrow_off = args.q ? 8 : 0;
    const Asm::Vsew narrow_sew = sew_for(args.size);
    const Asm::Vsew wide_sew = sew_for(static_cast<uint8_t>(args.size + 1));

    if (args.opcode == Op::kUaddl || args.opcode == Op::kSaddl ||
        args.opcode == Op::kUsubl || args.opcode == Op::kSsubl ||
        args.opcode == Op::kUmull || args.opcode == Op::kSmull) {
      const bool use_cache = vreg_cache_.enabled();
      Asm::VRegister vs1 = as_.v1;
      Asm::VRegister vs2 = as_.v2;
      if (use_cache) {
        const uint8_t full_vl = static_cast<uint8_t>(16u >> args.size);
        vreg_cache_.EnsureVtype(full_vl, narrow_sew, Asm::Vlmul::kM1);
        Asm::VRegister vn_full = vreg_cache_.GetForRead128(args.rn, args.size, args.rm, args.rd);
        Asm::VRegister vm_full = vreg_cache_.GetForRead128(args.rm, args.size, args.rn, args.rd);
        const bool direct_vd = (args.rd != args.rn && args.rd != args.rm);
        Asm::VRegister vd =
            direct_vd ? vreg_cache_.ReserveForWrite128(
                            args.rd, static_cast<uint8_t>(args.size + 1), args.rn, args.rm)
                      : as_.v3;
        if (!args.q) {
          vs1 = vn_full;
          vs2 = vm_full;
        } else {
          // For *L2 (upper half), slide upper 64 bits down into low 64 bits.
          as_.VslidedownVI(as_.v1, vn_full, vl);
          as_.VslidedownVI(as_.v2, vm_full, vl);
        }
        vreg_cache_.EnsureVtype(vl, narrow_sew, Asm::Vlmul::kMf2);
        switch (args.opcode) {
          case Op::kUaddl: as_.VwadduVV(vd, vs1, vs2); break;
          case Op::kSaddl: as_.VwaddVV(vd, vs1, vs2); break;
          case Op::kUsubl: as_.VwsubuVV(vd, vs1, vs2); break;
          case Op::kSsubl: as_.VwsubVV(vd, vs1, vs2); break;
          case Op::kUmull: as_.VwmuluVV(vd, vs1, vs2); break;
          case Op::kSmull: as_.VwmulVV(vd, vs1, vs2); break;
          default: break;
        }
        if (direct_vd) {
          vreg_cache_.MarkDirty(args.rd);
        } else {
          vreg_cache_.EnsureVtype(vl, wide_sew, Asm::Vlmul::kM1);
          as_.VmvVV(vreg_cache_.AcquireForWrite128(args.rd, static_cast<uint8_t>(args.size + 1)),
                    as_.v3);
        }
      } else {
        vreg_cache_.FlushReg(args.rn);
        vreg_cache_.FlushReg(args.rm);
        vreg_cache_.EnsureVtype(vl, narrow_sew, Asm::Vlmul::kMf2);
        emit_vle(as_.v1, args.rn, args.size, narrow_off);
        emit_vle(as_.v2, args.rm, args.size, narrow_off);
        switch (args.opcode) {
          case Op::kUaddl: as_.VwadduVV(as_.v3, as_.v1, as_.v2); break;
          case Op::kSaddl: as_.VwaddVV(as_.v3, as_.v1, as_.v2); break;
          case Op::kUsubl: as_.VwsubuVV(as_.v3, as_.v1, as_.v2); break;
          case Op::kSsubl: as_.VwsubVV(as_.v3, as_.v1, as_.v2); break;
          case Op::kUmull: as_.VwmuluVV(as_.v3, as_.v1, as_.v2); break;
          case Op::kSmull: as_.VwmulVV(as_.v3, as_.v1, as_.v2); break;
          default: break;
        }
        vreg_cache_.EnsureVtype(vl, wide_sew, Asm::Vlmul::kM1);
        emit_vse(as_.v3, args.rd, static_cast<uint8_t>(args.size + 1), 0);
      }
      return;
    }

    if (args.opcode == Op::kUaddw || args.opcode == Op::kSaddw ||
        args.opcode == Op::kUsubw || args.opcode == Op::kSsubw) {
      vreg_cache_.FlushReg(args.rn);
      vreg_cache_.FlushReg(args.rm);
      vreg_cache_.EnsureVtype(vl, wide_sew, Asm::Vlmul::kM1);
      emit_vle(as_.v1, args.rn, static_cast<uint8_t>(args.size + 1), 0);
      vreg_cache_.EnsureVtype(vl, narrow_sew, Asm::Vlmul::kMf2);
      emit_vle(as_.v2, args.rm, args.size, narrow_off);
      switch (args.opcode) {
        case Op::kUaddw: as_.VwadduWV(as_.v3, as_.v1, as_.v2); break;
        case Op::kSaddw: as_.VwaddWV(as_.v3, as_.v1, as_.v2); break;
        case Op::kUsubw: as_.VwsubuWV(as_.v3, as_.v1, as_.v2); break;
        case Op::kSsubw: as_.VwsubWV(as_.v3, as_.v1, as_.v2); break;
        default: break;
      }
      vreg_cache_.EnsureVtype(vl, wide_sew, Asm::Vlmul::kM1);
      if (vreg_cache_.enabled()) {
        as_.VmvVV(vreg_cache_.AcquireForWrite128(args.rd, static_cast<uint8_t>(args.size + 1)),
                  as_.v3);
      } else {
        emit_vse(as_.v3, args.rd, static_cast<uint8_t>(args.size + 1), 0);
      }
      return;
    }
  }
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdPermute(uint8_t rd,
                                    uint8_t rn,
                                    uint8_t rm,
                                    uint8_t size,
                                    uint8_t opcode,
                                    bool q) {
  if (!rvv128_enabled_ || !EmitNeonVsetivli(&vreg_cache_, size, q)) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  // Permute opcodes: 001=UZP1, 010=TRN1, 011=ZIP1, 101=UZP2, 110=TRN2, 111=ZIP2.
  if (opcode != 0b001 && opcode != 0b010 && opcode != 0b011 &&
      opcode != 0b101 && opcode != 0b110 && opcode != 0b111) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  freg_cache_.FlushAll();
  const uint8_t vl = static_cast<uint8_t>((q ? 16u : 8u) >> size);
  const int8_t half = static_cast<int8_t>(vl >> 1);
  const bool use_cache = q && vreg_cache_.enabled();
  if (!use_cache) {
    vreg_cache_.FlushReg(rn);
    vreg_cache_.FlushReg(rm);
    vreg_cache_.InvalidateReg(rd);
    EmitNeonVsetivli(&vreg_cache_, size, q);
  }
  Asm::VRegister vn = use_cache ? vreg_cache_.GetForRead128(rn, size, rm, rd)
                                : (EmitLoadVReg(&as_, as_.v1, rn, size), as_.v1);
  Asm::VRegister vm = use_cache ? vreg_cache_.GetForRead128(rm, size, rn, rd)
                                : (EmitLoadVReg(&as_, as_.v2, rm, size), as_.v2);
  as_.VidV(as_.v4);  // v4 = [0, 1, 2, ..., vl-1]

  switch (opcode) {
    case 0b001:  // UZP1
    case 0b101: {  // UZP2
      // v0 = (lane >= half), VLEN-agnostic even when VLMAX > vl.
      as_.VmsgtVI(as_.v0, as_.v4, static_cast<int8_t>(half - 1));
      as_.VsllVI(as_.v5, as_.v4, 1);  // 0, 2, 4, ...
      as_.VaddVI(as_.v6, as_.v4, static_cast<int8_t>(-half));
      as_.VsllVI(as_.v6, as_.v6, 1);  // ..., 0, 2, 4, ...
      if (opcode == 0b101) {
        as_.VorVI(as_.v5, as_.v5, 1);
        as_.VorVI(as_.v6, as_.v6, 1);
      }
      as_.VrgatherVV(as_.v3, vn, as_.v5);
      as_.VrgatherVV(as_.v3, vm, as_.v6, Asm::VMask::kMasked);
      break;
    }
    case 0b011:  // ZIP1
    case 0b111: {  // ZIP2
      // Odd lanes select from Vm, even lanes select from Vn.
      as_.VandVI(as_.v5, as_.v4, 1);
      as_.VmsneVI(as_.v0, as_.v5, 0);
      as_.VsrlVI(as_.v5, as_.v4, 1);  // 0, 0, 1, 1, ...
      if (opcode == 0b111) {
        as_.VaddVI(as_.v5, as_.v5, half);
      }
      as_.VrgatherVV(as_.v3, vn, as_.v5);
      as_.VrgatherVV(as_.v3, vm, as_.v5, Asm::VMask::kMasked);
      break;
    }
    case 0b010:  // TRN1
    case 0b110: {  // TRN2
      as_.VandVI(as_.v5, as_.v4, 1);
      as_.VmsneVI(as_.v0, as_.v5, 0);
      if (opcode == 0b010) {
        as_.VandVI(as_.v5, as_.v4, -2);  // 0, 0, 2, 2, ...
      } else {
        as_.VorVI(as_.v5, as_.v4, 1);    // 1, 1, 3, 3, ...
      }
      as_.VrgatherVV(as_.v3, vn, as_.v5);
      as_.VrgatherVV(as_.v3, vm, as_.v5, Asm::VMask::kMasked);
      break;
    }
    default:
      break;
  }
  if (use_cache) {
    as_.VmvVV(vreg_cache_.AcquireForWrite128(rd, size), as_.v3);
  } else {
    EmitStoreVReg(&as_, as_.v3, rd, size, q);
  }
}
void LiteTranslator::AdvSimdTwoRegMisc(const Decoder::AdvSimdTwoRegMiscArgs& args) {
  if (!rvv128_enabled_ || !device_arch_info::GetRiscv64Capabilities().has_zvbb || args.is_fp16) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  freg_cache_.FlushAll();
  vreg_cache_.FlushReg(args.rn);
  vreg_cache_.InvalidateReg(args.rd);
  vreg_cache_.InvalidateVtype();
  using Op = Decoder::AdvSimdTwoRegMiscOpcode;
  switch (args.opcode) {
    case Op::kNot:
      if (args.size != 0b01) {
        // Only RBIT (size=01) uses Zvbb vbrev.v; NOT (size=00) falls back.
        EmitInterpreterFallback(/*ends_region=*/false);
        return;
      }
      vreg_cache_.EnsureVtype(args.q ? 16 : 8, Asm::Vsew::kE8);
      EmitLoadVReg(&as_, as_.v1, args.rn, 0);
      as_.VbrevV(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, 0, args.q);
      return;
    case Op::kCnt:
      if (args.size != 0b00) {
        EmitInterpreterFallback(/*ends_region=*/false);
        return;
      }
      vreg_cache_.EnsureVtype(args.q ? 16 : 8, Asm::Vsew::kE8);
      EmitLoadVReg(&as_, as_.v1, args.rn, 0);
      as_.VcpopV(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, 0, args.q);
      return;
    case Op::kClz:
      if (!EmitNeonVsetivli(&vreg_cache_, args.size, args.q)) {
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
      vreg_cache_.EnsureVtype(args.q ? 8 : 4, Asm::Vsew::kE16);
      EmitLoadVReg(&as_, as_.v1, args.rn, 1);
      as_.Vrev8V(as_.v2, as_.v1);
      EmitStoreVReg(&as_, as_.v2, args.rd, 1, args.q);
      return;
    case Op::kRev32:
      if (args.size == 0b00) {
        vreg_cache_.EnsureVtype(args.q ? 4 : 2, Asm::Vsew::kE32);
        EmitLoadVReg(&as_, as_.v1, args.rn, 2);
        as_.Vrev8V(as_.v2, as_.v1);
        EmitStoreVReg(&as_, as_.v2, args.rd, 2, args.q);
        return;
      }
      if (args.size == 0b01) {
        vreg_cache_.EnsureVtype(args.q ? 4 : 2, Asm::Vsew::kE32);
        EmitLoadVReg(&as_, as_.v1, args.rn, 2);
        as_.VrorVI(as_.v2, as_.v1, 16);
        EmitStoreVReg(&as_, as_.v2, args.rd, 2, args.q);
        return;
      }
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    case Op::kRev64:
      if (args.size == 0b00) {
        vreg_cache_.EnsureVtype(args.q ? 2 : 1, Asm::Vsew::kE64);
        EmitLoadVReg(&as_, as_.v1, args.rn, 3);
        as_.Vrev8V(as_.v2, as_.v1);
        EmitStoreVReg(&as_, as_.v2, args.rd, 3, args.q);
        return;
      }
      if (args.size == 0b10) {
        vreg_cache_.EnsureVtype(args.q ? 2 : 1, Asm::Vsew::kE64);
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
void LiteTranslator::AdvSimdShiftByImm(const Decoder::AdvSimdShiftImmArgs& args) {
  if (!rvv128_enabled_ || args.scalar || args.immh == 0) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  freg_cache_.FlushAll();
  using Op = Decoder::AdvSimdShiftImmOpcode;
  uint8_t esize_log2 = 0;
  if (args.immh & 0x8) {
    esize_log2 = 3;
  } else if (args.immh & 0x4) {
    esize_log2 = 2;
  } else if (args.immh & 0x2) {
    esize_log2 = 1;
  } else {
    esize_log2 = 0;
  }
  const uint8_t esize = static_cast<uint8_t>(8u << esize_log2);
  const uint8_t immhb = static_cast<uint8_t>((args.immh << 3) | (args.immb & 0x7));

  auto sew_for = [](uint8_t sz) -> Asm::Vsew {
    switch (sz) {
      case 0: return Asm::Vsew::kE8;
      case 1: return Asm::Vsew::kE16;
      case 2: return Asm::Vsew::kE32;
      default: return Asm::Vsew::kE64;
    }
  };
  auto emit_vle = [&](Asm::VRegister vd, uint8_t reg, uint8_t sz, int32_t byte_off) {
    as_.Addi(Rv64RegisterCache::kScratchReg,
             Rv64RegisterCache::kStateReg,
             SimdRegOffset(reg) + byte_off);
    switch (sz) {
      case 0: as_.Vle8V(vd, Rv64RegisterCache::kScratchReg); break;
      case 1: as_.Vle16V(vd, Rv64RegisterCache::kScratchReg); break;
      case 2: as_.Vle32V(vd, Rv64RegisterCache::kScratchReg); break;
      default: as_.Vle64V(vd, Rv64RegisterCache::kScratchReg); break;
    }
  };
  auto emit_vse = [&](Asm::VRegister vs, uint8_t reg, uint8_t sz, int32_t byte_off) {
    as_.Addi(Rv64RegisterCache::kScratchReg,
             Rv64RegisterCache::kStateReg,
             SimdRegOffset(reg) + byte_off);
    switch (sz) {
      case 0: as_.Vse8V(vs, Rv64RegisterCache::kScratchReg); break;
      case 1: as_.Vse16V(vs, Rv64RegisterCache::kScratchReg); break;
      case 2: as_.Vse32V(vs, Rv64RegisterCache::kScratchReg); break;
      default: as_.Vse64V(vs, Rv64RegisterCache::kScratchReg); break;
    }
  };

  if (args.opcode == Op::kShl || args.opcode == Op::kUshr || args.opcode == Op::kSshr) {
    const bool use_cache = args.q && vreg_cache_.enabled();
    if (!use_cache) {
      vreg_cache_.FlushReg(args.rn);
      vreg_cache_.InvalidateReg(args.rd);
    }
    if (!EmitNeonVsetivli(&vreg_cache_, esize_log2, args.q)) {
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
    }
    Asm::VRegister vn = use_cache ? vreg_cache_.GetForRead128(args.rn, esize_log2, args.rd)
                                  : (EmitLoadVReg(&as_, as_.v1, args.rn, esize_log2), as_.v1);
    if (args.opcode == Op::kShl) {
      const uint8_t lshift = static_cast<uint8_t>(immhb - esize);
      if (lshift == 0) {
        if (use_cache) {
          as_.VmvVV(vreg_cache_.AcquireForWrite128(args.rd, esize_log2), vn);
        } else {
          EmitStoreVReg(&as_, vn, args.rd, esize_log2, args.q);
        }
        return;
      }
      if (lshift < 32) {
        as_.VsllVI(as_.v3, vn, lshift);
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, lshift);
        as_.VsllVX(as_.v3, vn, Rv64RegisterCache::kScratchReg);
      }
    } else {
      const uint8_t rshift = static_cast<uint8_t>((2u * esize) - immhb);
      if (args.opcode == Op::kUshr) {
        if (rshift >= esize) {
          as_.VmvVI(as_.v3, 0);
        } else if (rshift < 32) {
          as_.VsrlVI(as_.v3, vn, rshift);
        } else {
          as_.Li(Rv64RegisterCache::kScratchReg, rshift);
          as_.VsrlVX(as_.v3, vn, Rv64RegisterCache::kScratchReg);
        }
      } else {
        const uint8_t clamped = (rshift >= esize) ? static_cast<uint8_t>(esize - 1) : rshift;
        if (clamped < 32) {
          as_.VsraVI(as_.v3, vn, clamped);
        } else {
          as_.Li(Rv64RegisterCache::kScratchReg, clamped);
          as_.VsraVX(as_.v3, vn, Rv64RegisterCache::kScratchReg);
        }
      }
    }
    if (use_cache) {
      as_.VmvVV(vreg_cache_.AcquireForWrite128(args.rd, esize_log2), as_.v3);
    } else {
      EmitStoreVReg(&as_, as_.v3, args.rd, esize_log2, args.q);
    }
    return;
  }

  if ((args.opcode == Op::kUshll || args.opcode == Op::kSshll) && esize_log2 <= 2) {
    vreg_cache_.FlushReg(args.rn);
    const uint8_t vl = static_cast<uint8_t>(8u >> esize_log2);
    const uint8_t lshift = static_cast<uint8_t>(immhb - esize);
    const int32_t src_off = args.q ? 8 : 0;
    vreg_cache_.EnsureVtype(vl, sew_for(esize_log2), Asm::Vlmul::kMf2);
    emit_vle(as_.v1, args.rn, esize_log2, src_off);
    vreg_cache_.EnsureVtype(vl, sew_for(static_cast<uint8_t>(esize_log2 + 1)), Asm::Vlmul::kM1);
    if (args.opcode == Op::kUshll) {
      as_.VzextVf2(as_.v3, as_.v1);
    } else {
      as_.VsextVf2(as_.v3, as_.v1);
    }
    if (lshift > 0) {
      if (lshift < 32) {
        as_.VsllVI(as_.v3, as_.v3, lshift);
      } else {
        as_.Li(Rv64RegisterCache::kScratchReg, lshift);
        as_.VsllVX(as_.v3, as_.v3, Rv64RegisterCache::kScratchReg);
      }
    }
    if (vreg_cache_.enabled()) {
      as_.VmvVV(vreg_cache_.AcquireForWrite128(args.rd, static_cast<uint8_t>(esize_log2 + 1)),
                as_.v3);
    } else {
      emit_vse(as_.v3, args.rd, static_cast<uint8_t>(esize_log2 + 1), 0);
    }
    return;
  }

  if (args.opcode == Op::kShrn && esize_log2 <= 2) {
    const uint8_t vl = static_cast<uint8_t>(8u >> esize_log2);
    const uint8_t full_vl = static_cast<uint8_t>(16u >> esize_log2);
    const uint8_t rshift = static_cast<uint8_t>((2u * esize) - immhb);
    const int32_t dst_off = args.q ? 8 : 0;
    const Asm::Vsew narrow_sew = sew_for(esize_log2);
    const Asm::Vsew wide_sew = sew_for(static_cast<uint8_t>(esize_log2 + 1));

    if (vreg_cache_.enabled()) {
      vreg_cache_.EnsureVtype(vl, wide_sew, Asm::Vlmul::kM1);
      Asm::VRegister vn = vreg_cache_.GetForRead128(args.rn, static_cast<uint8_t>(esize_log2 + 1),
                                                    args.rd);
      if (!args.q) {
        // SHRN (low half, zero upper 64 bits): keep result resident in vreg_cache_.
        const bool direct_vd = (args.rd != args.rn);
        Asm::VRegister vd = direct_vd ? vreg_cache_.AcquireForWrite128(args.rd, esize_log2, args.rn)
                                      : as_.v3;
        vreg_cache_.EnsureVtype(vl, narrow_sew, Asm::Vlmul::kMf2);
        if (rshift < 32) {
          as_.VnsrlWI(vd, vn, rshift);
        } else {
          as_.Li(Rv64RegisterCache::kScratchReg, rshift);
          as_.VnsrlWX(vd, vn, Rv64RegisterCache::kScratchReg);
        }
        vreg_cache_.EnsureVtype(full_vl, narrow_sew, Asm::Vlmul::kM1);
        as_.VmvVI(as_.v1, 0);
        // RVV vslideup preserves elements [0..vl-1] undisturbed and zeroes [vl..full_vl-1].
        as_.VslideupVI(vd, as_.v1, vl);
        if (!direct_vd) {
          as_.VmvVV(vreg_cache_.AcquireForWrite128(args.rd, esize_log2), as_.v3);
        }
      } else {
        // SHRN2 (high half, preserve low 64 bits of rd): keep result resident in vreg_cache_.
        vreg_cache_.EnsureVtype(full_vl, narrow_sew, Asm::Vlmul::kM1);
        Asm::VRegister vd = vreg_cache_.GetForRead128(args.rd, esize_log2, args.rn);
        vreg_cache_.EnsureVtype(vl, narrow_sew, Asm::Vlmul::kMf2);
        if (rshift < 32) {
          as_.VnsrlWI(as_.v3, vn, rshift);
        } else {
          as_.Li(Rv64RegisterCache::kScratchReg, rshift);
          as_.VnsrlWX(as_.v3, vn, Rv64RegisterCache::kScratchReg);
        }
        vreg_cache_.EnsureVtype(full_vl, narrow_sew, Asm::Vlmul::kM1);
        as_.VslideupVI(vd, as_.v3, vl);
        vreg_cache_.MarkDirty(args.rd);
      }
      return;
    }

    vreg_cache_.FlushReg(args.rd);
    vreg_cache_.EnsureVtype(vl, wide_sew, Asm::Vlmul::kM1);
    emit_vle(as_.v1, args.rn, static_cast<uint8_t>(esize_log2 + 1), 0);
    vreg_cache_.EnsureVtype(vl, narrow_sew, Asm::Vlmul::kMf2);
    if (rshift < 32) {
      as_.VnsrlWI(as_.v3, as_.v1, rshift);
    } else {
      as_.Li(Rv64RegisterCache::kScratchReg, rshift);
      as_.VnsrlWX(as_.v3, as_.v1, Rv64RegisterCache::kScratchReg);
    }
    vreg_cache_.InvalidateReg(args.rd);
    emit_vse(as_.v3, args.rd, esize_log2, dst_off);
    if (!args.q) {
      as_.Sd(as_.zero, {.base = Rv64RegisterCache::kStateReg, .disp = SimdRegOffset(args.rd) + 8});
    }
    return;
  }

  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdVecXIndexedElement(const Decoder::AdvSimdVecXIdxArgs& args) {
  using Op = Decoder::AdvSimdVecXIdxOpcode;
  if (!rvv128_enabled_ ||
      (args.opcode != Op::kFmla && args.opcode != Op::kFmls && args.opcode != Op::kFmul) ||
      (args.size != 0b10 && args.size != 0b11)) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  const bool is_double = (args.size == 0b11);
  if (is_double && !args.q) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }
  const uint8_t src_vl = is_double ? 2 : 4;
  if (args.index >= src_vl) {
    EmitInterpreterFallback(/*ends_region=*/false);
    return;
  }

  const uint8_t lane_size = is_double ? 3 : 2;
  const uint8_t vl = is_double ? 2 : (args.q ? 4 : 2);
  const auto sew = is_double ? Asm::Vsew::kE64 : Asm::Vsew::kE32;
  const bool use_cache = args.q && vreg_cache_.enabled();

  // Fast-path: if index==0 and `rm` is already cached in scalar freg_cache_
  // (e.g. `ldr s0, [x0, x3]` followed by `fmul v0.4s, v7.4s, v0.s[0]`), use
  // the cached FP register directly without spilling/reloading ThreadState!
  Asm::FpRegister scalar_fp = kFpTmp0;
  bool scalar_fp_from_cache = false;
  if (args.index == 0 && freg_cache_.TryGetCached(args.rm, is_double, &scalar_fp)) {
    scalar_fp_from_cache = true;
  } else {
    freg_cache_.FlushReg(args.rm);
    vreg_cache_.FlushReg(args.rm);
  }
  freg_cache_.FlushReg(args.rn);
  if (args.opcode == Op::kFmla || args.opcode == Op::kFmls) {
    freg_cache_.FlushReg(args.rd);
  }
  if (!scalar_fp_from_cache || args.rd != args.rm) {
    freg_cache_.InvalidateReg(args.rd);
  }
  if (!use_cache) {
    vreg_cache_.FlushReg(args.rn);
    if (args.opcode == Op::kFmla || args.opcode == Op::kFmls) {
      vreg_cache_.FlushReg(args.rd);
    }
    vreg_cache_.InvalidateReg(args.rd);
  }
  vreg_cache_.EnsureVtype(vl, sew);
  Asm::VRegister vn = as_.v1;
  Asm::VRegister vd_cached = as_.v3;
  if (use_cache) {
    vn = vreg_cache_.GetForRead128(args.rn, lane_size, args.rd);
    if (args.opcode == Op::kFmla || args.opcode == Op::kFmls) {
      vd_cached = vreg_cache_.GetForRead128(args.rd, lane_size, args.rn);
    } else {
      vd_cached = vreg_cache_.ReserveForWrite128(args.rd, lane_size, args.rn);
    }
  }

  const bool strict_nan = StrictFpNanGuardsEnabled();
  Asm::Label* resume = nullptr;
  Asm::Label* slow = nullptr;
  if (strict_nan || !fpcr_zero_verified_) {
    resume = as_.MakeLabel();
    slow = AddDeferredFallback(resume);
    EmitGuardDefaultFpcr(slow);
  }

  if (!scalar_fp_from_cache) {
    const int32_t elem_off = SimdRegOffset(args.rm) + static_cast<int32_t>(args.index << lane_size);
    if (is_double) {
      as_.Fld(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = elem_off});
    } else {
      as_.Flw(kFpTmp0, {.base = Rv64RegisterCache::kStateReg, .disp = elem_off});
    }
  }
  if (!use_cache) {
    EmitLoadVReg(&as_, as_.v1, args.rn, lane_size);
  }

  const bool direct_vd =
      use_cache && args.opcode == Op::kFmul &&
      (!strict_nan || (args.rd != args.rn && (scalar_fp_from_cache || args.rd != args.rm)));
  const Asm::VRegister vout = direct_vd ? vd_cached : as_.v3;

  switch (args.opcode) {
    case Op::kFmul:
      as_.VfmulVF(vout, vn, scalar_fp);
      break;
    case Op::kFmla:
      if (use_cache) {
        if (!strict_nan) {
          as_.VfmaccVF(vd_cached, scalar_fp, vn);
          break;
        }
        as_.VmvVV(as_.v3, vd_cached);
      } else {
        EmitLoadVReg(&as_, as_.v3, args.rd, lane_size);
      }
      as_.VfmaccVF(as_.v3, scalar_fp, vn);
      break;
    case Op::kFmls:
      if (use_cache) {
        if (!strict_nan) {
          as_.VfnmsacVF(vd_cached, scalar_fp, vn);
          break;
        }
        as_.VmvVV(as_.v3, vd_cached);
      } else {
        EmitLoadVReg(&as_, as_.v3, args.rd, lane_size);
      }
      as_.VfnmsacVF(as_.v3, scalar_fp, vn);
      break;
    default:
      break;
  }

  if (strict_nan) {
    // NaN guard: fall back to interpreter for bit-exact ARM NaN payloads and FPSR.IOC.
    as_.VmfneVV(as_.v0, vout, vout);
    as_.VmvXS(Rv64RegisterCache::kScratchReg, as_.v0);
    as_.Andi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, (1 << vl) - 1);
    as_.Bnez(Rv64RegisterCache::kScratchReg, *slow);
  }

  if (scalar_fp_from_cache && args.rd == args.rm) {
    freg_cache_.InvalidateReg(args.rd);
  }
  if (use_cache) {
    if (!direct_vd && (strict_nan || args.opcode == Op::kFmul)) {
      as_.VmvVV(vd_cached, as_.v3);
    }
    vreg_cache_.MarkDirty(args.rd);
  } else {
    EmitStoreVReg(&as_, as_.v3, args.rd, lane_size, args.q);
  }
  if (resume != nullptr) {
    as_.Bind(resume);
  }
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

void LiteTranslator::CryptoAes(uint8_t rd, uint8_t rn, uint8_t opcode) {
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  // ARM64 AESE Vd, Vn computes ShiftRows(SubBytes(Vd ^ Vn)) (key XOR first),
  // whereas RV64 Zvkned vaesef.vv vd, vs2 computes ShiftRows(SubBytes(vd)) ^ vs2
  // (key XOR last). We explicitly XOR Vd ^ Vn first and pass an all-zero vector
  // register v3 as the post-round key operand.
  //
  // We also peek 1 instruction ahead to fuse:
  //   AESE Vd, Vk; AESMC  Vd, Vd (Vd != Vk) -> vxor.vv + vaesem.vv vd, v_zero
  //   AESD Vd, Vk; AESIMC Vd, Vd (Vd != Vk) -> vxor.vv + vaesdm.vv vd, v_zero
  if (opcode == 0b00 || opcode == 0b01) {
    if (rvv128_enabled_ && device_arch_info::GetRiscv64Capabilities().has_zvkned) {
      bool fuse_mix = false;
      if (rd != rn && pc_ + 4 < params_.end_pc) {
        uint32_t next_insn = 0;
        std::memcpy(&next_insn, ToHostAddr<const void>(pc_ + 4), sizeof(next_insn));
        const uint32_t expected_prefix = (opcode == 0b00) ? 0x4e28'6800u : 0x4e28'7800u;
        if ((next_insn & 0xffff'fc00u) == expected_prefix) {
          uint8_t next_rd = static_cast<uint8_t>(next_insn & 0x1fu);
          uint8_t next_rn = static_cast<uint8_t>((next_insn >> 5) & 0x1fu);
          if (next_rd == rd && next_rn == rd) {
            fuse_mix = true;
          }
        }
      }

      // Zvkned operates on 128-bit element groups: SEW=32, EGS=4 (vl=4).
      vreg_cache_.EnsureVtype(4, Asm::Vsew::kE32);
      EmitLoadVReg(&as_, as_.v1, rd, 2);
      EmitLoadVReg(&as_, as_.v2, rn, 2);
      as_.VmvVI(as_.v3, 0);
      as_.VxorVV(as_.v1, as_.v1, as_.v2);
      if (opcode == 0b00) {
        if (fuse_mix) {
          as_.VaesemVV(as_.v1, as_.v3);
        } else {
          as_.VaesefVV(as_.v1, as_.v3);
        }
      } else {
        if (fuse_mix) {
          as_.VaesdmVV(as_.v1, as_.v3);
        } else {
          as_.VaesdfVV(as_.v1, as_.v3);
        }
      }
      EmitStoreVReg(&as_, as_.v1, rd, 2, /*q=*/true);
      if (fuse_mix) {
        extra_consumed_bytes_ = 4;
      }
      return;
    }

    EmitCryptoThunk2(opcode == 0b00 ? DiskRelocSymbol::kCryptoAese : DiskRelocSymbol::kCryptoAesd,
                     rd,
                     rn);
    return;
  }

  // Standalone AESMC (10) and AESIMC (11): compiled C++ intrinsic thunk.
  EmitCryptoThunk2(opcode == 0b10 ? DiskRelocSymbol::kCryptoAesmc : DiskRelocSymbol::kCryptoAesimc,
                   rd,
                   rn);
}

void LiteTranslator::CryptoSha3Reg(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t opcode) {
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (opcode == 0b100 || opcode == 0b101) {
    const bool is_h2 = (opcode == 0b101);
    if (rvv128_enabled_ && device_arch_info::GetRiscv64Capabilities().has_zvknhb) {
      // Hardware Zvknhb SHA-256 4-round compression (vsha2cl.vv + vsha2ch.vv).
      // ARM64 holds X={a,b,c,d} and Y={e,f,g,h} in little-endian lane order 0..3.
      // Zvknhb expects vs2={f,e,b,a} ({a@b@e@f}) and vd={h,g,d,c} ({c@d@g@h})
      // at SEW=32, vl=4. Rotating each 64-bit half by 32 bits swaps adjacent
      // 32-bit words cleanly in a single Zbb RORI instruction.
      const uint8_t x_reg = is_h2 ? rn : rd;
      const uint8_t y_reg = is_h2 ? rd : rn;
      const int32_t x_off = SimdRegOffset(x_reg);
      const int32_t y_off = SimdRegOffset(y_reg);
      const int32_t d_off = SimdRegOffset(rd);

      ScopedTemp tmp(&reg_cache_);
      as_.Addi(as_.sp, as_.sp, -32);

      // Pack v_abef = {f, e, b, a} at [sp + 0..15].
      as_.Ld(tmp, {.base = Rv64RegisterCache::kStateReg, .disp = y_off});
      as_.Rori(tmp, tmp, 32);
      as_.Sd(tmp, {.base = as_.sp, .disp = 0});
      as_.Ld(tmp, {.base = Rv64RegisterCache::kStateReg, .disp = x_off});
      as_.Rori(tmp, tmp, 32);
      as_.Sd(tmp, {.base = as_.sp, .disp = 8});

      // Pack v_cdgh = {h, g, d, c} at [sp + 16..31].
      as_.Ld(tmp, {.base = Rv64RegisterCache::kStateReg, .disp = y_off + 8});
      as_.Rori(tmp, tmp, 32);
      as_.Sd(tmp, {.base = as_.sp, .disp = 16});
      as_.Ld(tmp, {.base = Rv64RegisterCache::kStateReg, .disp = x_off + 8});
      as_.Rori(tmp, tmp, 32);
      as_.Sd(tmp, {.base = as_.sp, .disp = 24});

      vreg_cache_.EnsureVtype(4, Asm::Vsew::kE32);
      EmitLoadVReg(&as_, as_.v1, rm, 2);
      as_.Vle32V(as_.v2, as_.sp);
      as_.Addi(Rv64RegisterCache::kScratchReg, as_.sp, 16);
      as_.Vle32V(as_.v3, Rv64RegisterCache::kScratchReg);

      // Rounds 0..1 (W[0..1]): v3 <- {a2,b2,e2,f2}, v2 remains {c2,d2,g2,h2}.
      as_.Vsha2clVV(as_.v3, as_.v2, as_.v1);
      // Rounds 2..3 (W[2..3]): v2 <- {a4,b4,e4,f4}, v3 remains {c4,d4,g4,h4}.
      as_.Vsha2chVV(as_.v2, as_.v3, as_.v1);

      as_.Vse32V(as_.v2, as_.sp);
      as_.Addi(Rv64RegisterCache::kScratchReg, as_.sp, 16);
      as_.Vse32V(as_.v3, Rv64RegisterCache::kScratchReg);

      // Unpack either X_new={a4,b4,c4,d4} (SHA256H) or Y_new={e4,f4,g4,h4} (SHA256H2).
      const int32_t half_off = is_h2 ? 0 : 8;
      as_.Ld(tmp, {.base = as_.sp, .disp = half_off});
      as_.Rori(tmp, tmp, 32);
      as_.Sd(tmp, {.base = Rv64RegisterCache::kStateReg, .disp = d_off});
      as_.Ld(tmp, {.base = as_.sp, .disp = 16 + half_off});
      as_.Rori(tmp, tmp, 32);
      as_.Sd(tmp, {.base = Rv64RegisterCache::kStateReg, .disp = d_off + 8});

      as_.Addi(as_.sp, as_.sp, 32);
      return;
    }

    EmitCryptoThunk3(is_h2 ? DiskRelocSymbol::kCryptoSha256H2 : DiskRelocSymbol::kCryptoSha256H,
                     rd,
                     rn,
                     rm);
    return;
  }

  switch (opcode) {
    case 0b000:
      EmitCryptoThunk3(DiskRelocSymbol::kCryptoSha1C, rd, rn, rm);
      return;
    case 0b001:
      EmitCryptoThunk3(DiskRelocSymbol::kCryptoSha1P, rd, rn, rm);
      return;
    case 0b010:
      EmitCryptoThunk3(DiskRelocSymbol::kCryptoSha1M, rd, rn, rm);
      return;
    case 0b011:
      EmitCryptoThunk3(DiskRelocSymbol::kCryptoSha1Su0, rd, rn, rm);
      return;
    case 0b110:
      EmitCryptoThunk3(DiskRelocSymbol::kCryptoSha256Su1, rd, rn, rm);
      return;
    default:
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
  }
}

void LiteTranslator::CryptoSha2Reg(uint8_t rd, uint8_t rn, uint8_t opcode) {
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  switch (opcode) {
    case 0b00:
      EmitCryptoThunk2(DiskRelocSymbol::kCryptoSha1H, rd, rn);
      return;
    case 0b01:
      EmitCryptoThunk2(DiskRelocSymbol::kCryptoSha1Su1, rd, rn);
      return;
    case 0b10:
      EmitCryptoThunk2(DiskRelocSymbol::kCryptoSha256Su0, rd, rn);
      return;
    default:
      EmitInterpreterFallback(/*ends_region=*/false);
      return;
  }
}

}  // namespace berberis
