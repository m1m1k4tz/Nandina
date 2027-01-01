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
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__riscv) && defined(__linux__)
#include <sys/auxv.h>
#endif

#include "berberis/base/checks.h"
#include "berberis/code_gen_lib/code_gen_lib.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/runtime_primitives/runtime_library.h"

extern "C" void berberis_InterpretSingleInsn(berberis::ThreadState* state);

namespace berberis {

namespace {

void InvalidateGuestCacheLine(GuestAddr addr) {
  constexpr GuestAddr kCacheLine = 64;
  GuestAddr line = addr & ~(kCacheLine - 1);
  GuestAddr end = (line <= std::numeric_limits<GuestAddr>::max() - kCacheLine)
                      ? (line + kCacheLine)
                      : std::numeric_limits<GuestAddr>::max();
  InvalidateGuestRange(line, end);
}

void InvalidateAllGuestCode() {
  InvalidateGuestRange(0, std::numeric_limits<GuestAddr>::max());
}

}  // namespace

bool LiteTranslator::HostSupportsRvv128() {
  if (const char* rvv = std::getenv("NANDINA_RVV")) {
    if (rvv[0] == '0' && rvv[1] == '\0') {
      return false;
    }
  }
  if (const char* disable = std::getenv("NANDINA_DISABLE_RVV")) {
    if (disable[0] == '1') {
      return false;
    }
  }
#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
  unsigned long hwcap = getauxval(AT_HWCAP);
  if ((hwcap & (1UL << ('V' - 'A'))) == 0) {
    return false;
  }
  uint64_t vlenb = 0;
  // CSR 0xc22 is vlenb (vector register length in bytes). Use numeric CSR so
  // this file compiles cleanly with baseline -march=rv64gc.
  asm volatile("csrr %0, 0xc22" : "=r"(vlenb));
  return vlenb >= 16;
#else
  return false;
#endif
}

LiteTranslator::LiteTranslator(MachineCode* machine_code,
                               GuestAddr start_pc,
                               LiteTranslateParams params)
    : as_(machine_code),
      reg_cache_(&as_, params.enable_reg_mapping),
      start_pc_(start_pc),
      pc_(start_pc),
      params_(params),
      rvv128_enabled_(HostSupportsRvv128()) {}

void LiteTranslator::StartRegion(GuestAddr start_pc) {
  start_pc_ = start_pc;
  pc_ = start_pc;
  is_region_end_reached_ = false;
  success_ = true;
  estimated_epilogue_bytes_ = 256;
  deferred_fallbacks_.clear();
  recovery_stubs_.clear();
  reg_cache_.ResetTemps();
  reg_cache_.InvalidateAll();

  // Optional hotness counter decrement at region entry.
  if (params_.enable_self_profiling && params_.counter_location != nullptr) {
    auto* cont = as_.MakeLabel();
    as_.Li(as_.t0, reinterpret_cast<uint64_t>(params_.counter_location));
    as_.Lwu(as_.t1, {.base = as_.t0, .disp = 0});
    as_.Addiw(as_.t1, as_.t1, 1);
    as_.Sw(as_.t1, {.base = as_.t0, .disp = 0});
    as_.Li(as_.t2, static_cast<int64_t>(params_.counter_threshold));
    as_.Bltu(as_.t1, as_.t2, *cont);
    as_.Li(Rv64RegisterCache::kInsnAddrReg, start_pc_);
    as_.Li(as_.t1, reinterpret_cast<uint64_t>(params_.counter_threshold_callback));
    as_.Jr(as_.t1);
    as_.Bind(cont);
  }
}

void LiteTranslator::StartInstruction(GuestAddr pc, bool flags_live) {
  pc_ = pc;
  flags_live_ = flags_live;
  reg_cache_.ResetTemps();
}

void LiteTranslator::EndInstruction() {
  reg_cache_.ResetTemps();
}

bool LiteTranslator::ShouldStopRegion(uint32_t insn_count) const {
  if (insn_count == 0) {
    return false;
  }
  constexpr uint32_t kMaxRegionInsns = 64;
  // Keep total region + out-of-line stubs safely below RV64's +/-4096 B-type
  // conditional branch offset limit.
  constexpr size_t kMaxRegionBytes = 3200;
  if (insn_count >= kMaxRegionInsns) {
    return true;
  }
  return as_.pc() + estimated_epilogue_bytes_ >= kMaxRegionBytes;
}

void LiteTranslator::FinishRegion(GuestAddr next_pc) {
  if (!is_region_end_reached_) {
    ExitRegion(next_pc, /*check_pending_signals=*/true);
  }
  EmitDeferredStubs();
  as_.Finalize();
}

void LiteTranslator::EmitDeferredStubs() {
  for (const auto& fb : deferred_fallbacks_) {
    as_.Bind(fb.slow_label);
    reg_cache_.EmitFlushEntries(fb.mapped_entries);
    as_.Li(as_.t0, fb.insn_pc);
    as_.Sd(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
    as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
    as_.Sb(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

    as_.Mv(as_.a0, Rv64RegisterCache::kStateReg);
    as_.Li(as_.t0, reinterpret_cast<uint64_t>(&berberis_InterpretSingleInsn));
    as_.Jalr(as_.t0);

    as_.Ld(Rv64RegisterCache::kTpidrReg,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
    as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
    as_.Sb(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});
    reg_cache_.EmitReloadEntries(fb.mapped_entries);
    as_.Jal(as_.zero, *fb.resume_label);
  }

  for (const auto& rec : recovery_stubs_) {
    as_.Bind(rec.label);
    reg_cache_.EmitFlushEntries(rec.mapped_entries);
    as_.Li(Rv64RegisterCache::kInsnAddrReg, rec.insn_pc);
    as_.Li(as_.t1, reinterpret_cast<uint64_t>(kEntryExitGeneratedCode));
    as_.Jr(as_.t1);
  }
}

void LiteTranslator::EmitInterpreterFallback(bool ends_region) {
  reg_cache_.FlushAll();

  as_.Li(as_.t0, pc_);
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
  as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Mv(as_.a0, Rv64RegisterCache::kStateReg);
  as_.Li(as_.t0, reinterpret_cast<uint64_t>(&berberis_InterpretSingleInsn));
  as_.Jalr(as_.t0);

  as_.Ld(Rv64RegisterCache::kTpidrReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
  as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  if (ends_region) {
    as_.Ld(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
    ExitRegionIndirect(as_.t0);
  }
}

LiteTranslator::Asm::Label* LiteTranslator::AddDeferredFallback(Asm::Label* resume_label) {
  auto* slow = as_.MakeLabel();
  auto mapped = reg_cache_.CaptureMappedEntries();
  // Estimate size of deferred stub (~100 bytes + 8 bytes per mapped entry).
  estimated_epilogue_bytes_ += 112 + mapped.size() * 8;
  deferred_fallbacks_.push_back(DeferredFallback{slow, resume_label, pc_, std::move(mapped)});
  return slow;
}

LiteTranslator::Asm::Label* LiteTranslator::MakeRecoveryLabel() {
  auto* label = as_.MakeLabel();
  auto mapped = reg_cache_.CaptureMappedEntries();
  estimated_epilogue_bytes_ += 48 + mapped.size() * 4;
  recovery_stubs_.push_back(RecoveryStub{label, pc_, std::move(mapped)});
  return label;
}

void LiteTranslator::ExitRegion(GuestAddr target_pc, bool check_pending_signals) {
  reg_cache_.FlushAll();
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, target_pc, check_pending_signals);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, target_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::ExitRegionIndirect(Register target) {
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }
  reg_cache_.FlushAll();
  if (params_.allow_dispatch) {
    EmitIndirectDispatch(&as_, Rv64RegisterCache::kInsnAddrReg);
  } else {
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

LiteTranslator::Register LiteTranslator::GetReg(uint8_t reg) {
  return reg_cache_.GetForRead(reg);
}

void LiteTranslator::SetReg(uint8_t reg, Register val) {
  reg_cache_.SetGuestReg(reg, val);
}

LiteTranslator::Register LiteTranslator::GetSp() {
  return reg_cache_.GetForRead(Rv64RegisterCache::kGuestSpIndex);
}

void LiteTranslator::SetSp(Register val) {
  reg_cache_.SetGuestReg(Rv64RegisterCache::kGuestSpIndex, val);
}

LiteTranslator::Register LiteTranslator::GetImm(uint64_t imm) {
  Register tmp = reg_cache_.AllocTemp();
  as_.Li(tmp, static_cast<int64_t>(imm));
  return tmp;
}

LiteTranslator::Register LiteTranslator::Copy(Register reg) {
  Register tmp = reg_cache_.AllocTemp();
  as_.Mv(tmp, reg);
  return tmp;
}

void LiteTranslator::MoveRegister(uint8_t dst, uint8_t src, bool is_64bit) {
  if (src == 31) {
    if (reg_cache_.reg_mapping_enabled()) {
      Register d = reg_cache_.AcquireForWrite(dst);
      as_.Li(d, int64_t{0});
    } else {
      ScopedTemp z(&reg_cache_);
      as_.Li(z, int64_t{0});
      SetReg(dst, z);
    }
    return;
  }
  Register s = GetReg(src);
  if (reg_cache_.reg_mapping_enabled()) {
    Register d = reg_cache_.AcquireForWrite(dst);
    if (is_64bit) {
      if (d != s) {
        as_.Mv(d, s);
      }
    } else {
      EmitZext32(d, s);
    }
  } else {
    if (is_64bit) {
      SetReg(dst, s);
    } else {
      EmitZext32(s, s);
      SetReg(dst, s);
    }
  }
}

// Control flow & system instructions.
void LiteTranslator::Branch(int32_t offset) {
  GuestAddr target = pc_ + static_cast<int64_t>(offset);
  ExitRegion(target, /*check_pending_signals=*/offset <= 0);
}

void LiteTranslator::BranchCond(Condition cond, int32_t offset) {
  GuestAddr taken_pc = pc_ + static_cast<int64_t>(offset);
  GuestAddr fallthrough_pc = pc_ + 4;
  if (cond == Condition::kAl || cond == Condition::kNv) {
    ExitRegion(taken_pc, /*check_pending_signals=*/offset <= 0);
    return;
  }

  reg_cache_.FlushAll();
  auto* taken_label = as_.MakeLabel();
  {
    ScopedTemp cond_val(&reg_cache_);
    EmitEvalCondition(cond_val, cond);
    as_.Bnez(cond_val, *taken_label);
  }
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, fallthrough_pc, /*check_pending_signals=*/false);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }

  as_.Bind(taken_label);
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, taken_pc, /*check_pending_signals=*/offset <= 0);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::BranchRegister(Register target) {
  ExitRegionIndirect(target);
}

void LiteTranslator::CompareAndBranch(bool is_nonzero,
                                      bool is_64bit,
                                      Register src,
                                      int32_t offset) {
  GuestAddr taken_pc = pc_ + static_cast<int64_t>(offset);
  GuestAddr fallthrough_pc = pc_ + 4;

  // Move tested value into scratch before flushing GPR cache.
  as_.Mv(Rv64RegisterCache::kScratchReg, src);
  if (!is_64bit) {
    EmitZext32(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg);
  }
  reg_cache_.FlushAll();

  auto* taken_label = as_.MakeLabel();
  if (is_nonzero) {
    as_.Bnez(Rv64RegisterCache::kScratchReg, *taken_label);
  } else {
    as_.Beqz(Rv64RegisterCache::kScratchReg, *taken_label);
  }

  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, fallthrough_pc, /*check_pending_signals=*/false);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }

  as_.Bind(taken_label);
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, taken_pc, /*check_pending_signals=*/offset <= 0);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::TestAndBranch(bool is_nonzero, Register src, uint8_t bit, int32_t offset) {
  GuestAddr taken_pc = pc_ + static_cast<int64_t>(offset);
  GuestAddr fallthrough_pc = pc_ + 4;

  if (bit == 0) {
    as_.Andi(Rv64RegisterCache::kScratchReg, src, 1);
  } else {
    as_.Srli(Rv64RegisterCache::kScratchReg, src, bit);
    as_.Andi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, 1);
  }
  reg_cache_.FlushAll();

  auto* taken_label = as_.MakeLabel();
  if (is_nonzero) {
    as_.Bnez(Rv64RegisterCache::kScratchReg, *taken_label);
  } else {
    as_.Beqz(Rv64RegisterCache::kScratchReg, *taken_label);
  }

  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, fallthrough_pc, /*check_pending_signals=*/false);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }

  as_.Bind(taken_label);
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, taken_pc, /*check_pending_signals=*/offset <= 0);
  } else {
    as_.Li(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitExitGeneratedCode(&as_, Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::Svc(uint16_t /*imm*/) {
  // Syscall can mutate arbitrary guest state, signals, TLS, or exit thread.
  EmitInterpreterFallback(/*ends_region=*/true);
}

void LiteTranslator::Brk(uint16_t /*imm*/) {
  EmitInterpreterFallback(/*ends_region=*/true);
}

LiteTranslator::Register LiteTranslator::Mrs(SystemReg sysreg) {
  if (sysreg == SystemReg::kTpidrEl0) {
    // 1-instruction pinned TPIDR_EL0 read!
    Register dst = reg_cache_.AllocTemp();
    as_.Mv(dst, Rv64RegisterCache::kTpidrReg);
    return dst;
  }
  if (sysreg == SystemReg::kNzcv) {
    Register dst = reg_cache_.AllocTemp();
    ScopedTemp f(&reg_cache_);
    ScopedTemp tmp(&reg_cache_);
    as_.Lhu(f, {.base = Rv64RegisterCache::kStateReg,
                .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
    // Pack canonical 0xC101 (N=15, Z=14, C=8, V=0) -> architectural NZCV (bits 31:28).
    // N (bit 15 -> bit 31) and Z (bit 14 -> bit 30): (f & 0xC000) << 16
    as_.Srli(dst, f, 14);
    as_.Andi(dst, dst, 0x3);
    as_.Slli(dst, dst, 30);
    // C (bit 8 -> bit 29)
    as_.Srli(tmp, f, kFlagCBit);
    as_.Andi(tmp, tmp, 1);
    as_.Slli(tmp, tmp, 29);
    as_.Or(dst, dst, tmp);
    // V (bit 0 -> bit 28)
    as_.Andi(tmp, f, 1);
    as_.Slli(tmp, tmp, 28);
    as_.Or(dst, dst, tmp);
    return dst;
  }
  // Delegate FPCR, FPSR, CTR_EL0, DCZID_EL0, MIDR_EL1, RNDR, CNTVCT_EL0 to interpreter.
  EmitInterpreterFallback(/*ends_region=*/false);
  // Interpreter already wrote the destination register directly; return a dummy
  // temp? Wait: SemanticsPlayer calls SetRegOrIgnore(args.dst, result)!
  // Reloading args.dst isn't known here, so we instead extract dst from the
  // ARM64 MRS encoding at pc_ (bits [4:0])!
  uint32_t insn = 0;
  std::memcpy(&insn, ToHostAddr<const void>(pc_), sizeof(insn));
  uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
  if (rd == 31) {
    return GetImm(0);
  }
  return GetReg(rd);
}

void LiteTranslator::Msr(SystemReg sysreg, Register src) {
  if (sysreg == SystemReg::kTpidrEl0) {
    // Write-through to both pinned s1 and ThreadState::tls.
    as_.Mv(Rv64RegisterCache::kTpidrReg, src);
    as_.Sd(src, {.base = Rv64RegisterCache::kStateReg,
                 .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
    return;
  }
  if (sysreg == SystemReg::kNzcv) {
    ScopedTemp f(&reg_cache_);
    ScopedTemp tmp(&reg_cache_);
    // Architectural NZCV (bits 31:28) -> canonical 0xC101 (N=15, Z=14, C=8, V=0).
    as_.Srli(f, src, 30);
    as_.Andi(f, f, 0x3);
    as_.Slli(f, f, 14);
    as_.Srli(tmp, src, 29);
    as_.Andi(tmp, tmp, 1);
    as_.Slli(tmp, tmp, kFlagCBit);
    as_.Or(f, f, tmp);
    as_.Srli(tmp, src, 28);
    as_.Andi(tmp, tmp, 1);
    as_.Or(f, f, tmp);
    as_.Sh(f, {.base = Rv64RegisterCache::kStateReg,
               .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.flags))});
    return;
  }
  // Delegate FPCR / FPSR / other system registers cleanly to interpreter.
  EmitInterpreterFallback(/*ends_region=*/false);
}

void LiteTranslator::Nop() {}

void LiteTranslator::DataMemoryBarrier() {
  as_.Fence(0b1111, 0b1111);
}

void LiteTranslator::InstructionSynchronizationBarrier() {
  // Exit the translated region via unchained dispatch (EmitIndirectDispatch) so
  // subsequent fetches always re-probe TranslationCache and never remain inside
  // a pre-invalidated trace after self-modifying code.
  as_.Li(Rv64RegisterCache::kInsnAddrReg, pc_ + 4);
  ExitRegionIndirect(Rv64RegisterCache::kInsnAddrReg);
}

void LiteTranslator::IcIvau(uint8_t rt) {
  if (rt == 31) {
    // IC IVAU, XZR is a no-op (matches ARM64 interpreter contract).
    return;
  }
  Register addr = GetReg(rt);
  as_.Mv(Rv64RegisterCache::kScratchReg, addr);
  reg_cache_.FlushAll();

  as_.Li(as_.t0, pc_);
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
  as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Mv(as_.a0, Rv64RegisterCache::kScratchReg);
  as_.Li(as_.t0, reinterpret_cast<uint64_t>(&InvalidateGuestCacheLine));
  as_.Jalr(as_.t0);

  as_.Ld(Rv64RegisterCache::kTpidrReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
  as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Li(Rv64RegisterCache::kInsnAddrReg, pc_ + 4);
  ExitRegionIndirect(Rv64RegisterCache::kInsnAddrReg);
}

void LiteTranslator::IcIallu() {
  reg_cache_.FlushAll();

  as_.Li(as_.t0, pc_);
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
  as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Li(as_.t0, reinterpret_cast<uint64_t>(&InvalidateAllGuestCode));
  as_.Jalr(as_.t0);

  as_.Ld(Rv64RegisterCache::kTpidrReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
  as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Li(Rv64RegisterCache::kInsnAddrReg, pc_ + 4);
  ExitRegionIndirect(Rv64RegisterCache::kInsnAddrReg);
}

void LiteTranslator::Undefined() {
  EmitInterpreterFallback(/*ends_region=*/true);
}

// Rare / extension fallbacks (MTE, FCMA, BF16, DotProd, I8MM, Crypto).
void LiteTranslator::MteDataProc(const Decoder::MteDataProcArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::MteLoadStore(const Decoder::MteLoadStoreArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdFcma(const Decoder::FcmaArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdFcmaIdx(const Decoder::FcmaIdxArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdBf16ThreeSame(const Decoder::Bf16ThreeSameArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdDotProduct(const Decoder::DotProductArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::AdvSimdMatMul(const Decoder::MatMulArgs&) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sha512(Decoder::Sha512Op, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Eor3(uint8_t, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Bcax(uint8_t, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Rax1(uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Xar(uint8_t, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sm4e(uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sm4ekey(uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sm3ss1(uint8_t, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sm3tt(uint8_t, uint8_t, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sm3partw1(uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::Sm3partw2(uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::CryptoAes(uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::CryptoSha3Reg(uint8_t, uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}
void LiteTranslator::CryptoSha2Reg(uint8_t, uint8_t, uint8_t) {
  EmitInterpreterFallback(/*ends_region=*/false);
}

}  // namespace berberis
