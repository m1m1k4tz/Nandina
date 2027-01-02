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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_LITE_TRANSLATOR_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_LITE_TRANSLATOR_H_

#include <cstdint>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/rv64i.h"
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "lite_translator/arm64_to_riscv64/freg_cache.h"
#include "lite_translator/arm64_to_riscv64/register_cache.h"
#include "lite_translator/arm64_to_riscv64/vreg_cache.h"
#include "lite_translator/arm64_to_riscv64/stack_frame_fsm.h"

namespace berberis {

class LiteTranslator {
 public:
  using Asm = rv64::Assembler;
  using Register = Asm::Register;
  using FpRegister = Asm::FpRegister;
  using VRegister = Asm::VRegister;
  using Decoder = ::berberis::Decoder<SemanticsPlayer<LiteTranslator>>;
  using Condition = Decoder::Condition;
  using ShiftType = Decoder::ShiftType;
  using LogicalImmOpcode = Decoder::LogicalImmOpcode;
  using LogicalShiftedRegOpcode = Decoder::LogicalShiftedRegOpcode;
  using MoveWideOpcode = Decoder::MoveWideOpcode;
  using BitfieldOpcode = Decoder::BitfieldOpcode;
  using DataProc2SrcOpcode = Decoder::DataProc2SrcOpcode;
  using DataProc3SrcOpcode = Decoder::DataProc3SrcOpcode;
  using ConditionalSelectOpcode = Decoder::ConditionalSelectOpcode;
  using LoadStoreSize = Decoder::LoadStoreSize;
  using SimdLoadStoreSize = Decoder::SimdLoadStoreSize;
  using SystemReg = Decoder::SystemReg;

  LiteTranslator(MachineCode* machine_code, GuestAddr start_pc, LiteTranslateParams params);

  // Runtime feature detection for RVV 1.0 with VLEN >= 128 bits.
  static bool HostSupportsRvv128();

  // Region lifecycle.
  void StartRegion(GuestAddr start_pc,
                   uint32_t loop_preload_gpr_mask = 0,
                   bool loop_kills_flags_before_read = false,
                   uint32_t loop_preload_vreg_mask = 0,
                   uint32_t loop_preload_freg_s_mask = 0,
                   uint32_t loop_preload_freg_d_mask = 0,
                   uint32_t loop_vreg_dead_at_header_mask = 0);
  void StartInstruction(GuestAddr pc,
                        bool flags_live,
                        bool merge_fallthrough = false,
                        bool side_exit_flags_live = true,
                        MemOrderingTag mem_ordering = MemOrderingTag::kShared,
                        bool skip_zext32 = false);
  void EndInstruction();
  void FinishRegion(GuestAddr next_pc);

  bool is_region_end_reached() const { return is_region_end_reached_; }
  bool success() const { return success_; }
  GuestAddr GetInsnAddr() const { return pc_; }
  uint32_t extra_consumed_bytes() const { return extra_consumed_bytes_; }

  // Conservative stop condition ensuring all B-type branches to deferred
  // fallbacks / recovery stubs remain well within RV64's +/-4KB B-type range.
  bool ShouldStopRegion(uint32_t insn_count) const;

  // SemanticsListener register/immediate interface.
  Register GetReg(uint8_t reg);
  void SetReg(uint8_t reg, Register val);
  Register GetSp();
  void SetSp(Register val);
  Register GetImm(uint64_t imm);
  Register Copy(Register reg);
  void MoveRegister(uint8_t dst, uint8_t src, bool is_64bit);

  // Scalar integer arithmetic, logic, bitfields, shifts, multiply/divide.
  Register AddImm(Register src, int64_t imm);
  Register AddSubImm(bool is_sub, bool set_flags, bool is_64bit, Register src, uint32_t imm);
  Register AddSubImmTags(bool is_sub, Register src, uint8_t uimm6, uint8_t uimm4);
  void CompareImm(bool is_64bit, Register src, uint32_t imm);
  void CompareReg(bool is_64bit, Register src1, Register src2);
  void TestBits(bool is_64bit, Register src, uint64_t imm);
  Register LogicalImm(LogicalImmOpcode opcode, bool is_64bit, Register src, uint64_t imm);
  Register LogicalShiftedReg(LogicalShiftedRegOpcode opcode,
                             bool is_64bit,
                             bool invert,
                             Register src1,
                             Register src2,
                             ShiftType shift_type,
                             uint8_t shift_amount);
  Register AddSubShiftedReg(bool is_sub,
                            bool set_flags,
                            bool is_64bit,
                            Register src1,
                            Register src2,
                            ShiftType shift_type,
                            uint8_t shift_amount);
  Register AddSubExtendedReg(bool is_sub,
                             bool set_flags,
                             bool is_64bit,
                             Register src1,
                             Register src2,
                             uint8_t extend_type,
                             uint8_t shift_amount);
  Register AddSubWithCarry(Register src1,
                           Register src2,
                           bool is_64bit,
                           bool is_sub,
                           bool set_flags);
  Register MoveWide(MoveWideOpcode opcode, bool is_64bit, uint16_t imm, uint8_t shift);
  Register MoveWideKeep(Register current, uint16_t imm, uint8_t shift, bool is_64bit);
  Register PcRelAddr(bool is_adrp, int64_t offset);
  Register Bitfield(BitfieldOpcode opcode,
                    bool is_64bit,
                    Register dst_val,
                    Register src,
                    uint8_t immr,
                    uint8_t imms);
  Register Extr(Register src_n, Register src_m, uint8_t lsb, bool is_64bit);
  Register ConditionalSelect(ConditionalSelectOpcode opcode,
                             bool is_64bit,
                             Register src1,
                             Register src2,
                             Condition cond);
  void ConditionalCompare(bool is_neg,
                          bool is_64bit,
                          Register rn,
                          Register rm,
                          Condition cond,
                          uint8_t nzcv);
  Register DataProc1Src(Register src, uint8_t opcode2, bool is_64bit);
  Register DataProc2Src(DataProc2SrcOpcode opcode, bool is_64bit, Register src1, Register src2);
  Register DataProc3Src(DataProc3SrcOpcode opcode,
                        bool is_64bit,
                        Register src1,
                        Register src2,
                        Register src3);

  // Control flow & system instructions.
  void Branch(int32_t offset);
  void BranchLink(int32_t offset);
  void BranchCond(Condition cond, int32_t offset);
  void BranchRegister(Register target);
  void BranchLinkRegister(Register target);
  void Return(Register target);
  void CompareAndBranch(bool is_nonzero, bool is_64bit, Register src, int32_t offset);
  void TestAndBranch(bool is_nonzero, Register src, uint8_t bit, int32_t offset);
  void Svc(uint16_t imm);
  void Brk(uint16_t imm);
  Register Mrs(SystemReg sysreg);
  void Msr(SystemReg sysreg, Register src);
  void Nop();
  void DataMemoryBarrier();
  void InstructionSynchronizationBarrier();
  void IcIvau(uint8_t rt);
  void IcIallu();
  void Undefined();

  // Scalar memory & atomics.
  Register Load(LoadStoreSize size, bool is_signed, bool is_64bit_target, Register base, int64_t offset);
  void Store(LoadStoreSize size, Register base, int64_t offset, Register data);
  Register LoadLiteral(LoadStoreSize size, bool is_signed, int64_t offset);
  void LoadPair(LoadStoreSize size,
                Register base,
                int64_t offset,
                uint8_t rt1,
                uint8_t rt2,
                uint8_t scale,
                bool is_signed);
  void StorePair(LoadStoreSize size,
                 Register base,
                 int64_t offset,
                 Register data1,
                 Register data2,
                 uint8_t scale);
  Register LoadReg(LoadStoreSize size,
                   bool is_signed,
                   bool is_64bit_target,
                   Register base,
                   Register offset_reg,
                   uint8_t extend_type,
                   uint8_t shift_amount);
  void StoreReg(LoadStoreSize size,
                Register base,
                Register offset_reg,
                uint8_t extend_type,
                uint8_t shift_amount,
                Register data);
  void LoadStoreExclusive(const Decoder::LoadStoreExclusiveArgs& args, Register base);

  // SIMD / FP memory & operations (implemented in lite_translator_fp_neon.cc).
  void SimdLoadStoreImm(const Decoder::SimdLoadStoreImmArgs& args, Register base);
  void SimdLoadLiteral(const Decoder::SimdLoadLiteralArgs& args);
  void SimdLoadStorePair(const Decoder::SimdLoadStorePairArgs& args, Register addr);
  void SimdLoadStoreReg(const Decoder::SimdLoadStoreRegArgs& args,
                        Register base,
                        Register offset_reg);
  void SimdModifiedImm(const Decoder::SimdModifiedImmArgs& args);
  void FpIntConversion(const Decoder::FpIntConvArgs& args);
  void FpMovImmediate(uint8_t rd, uint8_t imm8, uint8_t ftype);
  void FpDataProc1(const Decoder::FpDataProc1Args& args);
  void FpDataProc2(const Decoder::FpDataProc2Args& args);
  void FpDataProc3(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra, uint8_t ftype, bool o1, bool o0);
  void FpCompare(const Decoder::FpCompareArgs& args);
  void FpConditionalCompare(const Decoder::FpConditionalCompareArgs& args);
  void FpCondSelect(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ftype, Condition cond);
  void FpFixedPointConversion(const Decoder::FpFixedPointArgs& args);
  void AdvSimdCopy(const Decoder::AdvSimdCopyArgs& args);
  void AdvSimdThreeSame(const Decoder::AdvSimdThreeSameArgs& args);
  void AdvSimdThreeDiff(const Decoder::AdvSimdThreeDiffArgs& args);
  void AdvSimdExtract(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t index, bool q);
  void AdvSimdPermute(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t size, uint8_t opcode, bool q);
  void AdvSimdTableLookup(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t len, uint8_t op, bool q);
  void AdvSimdTwoRegMisc(const Decoder::AdvSimdTwoRegMiscArgs& args);
  void AdvSimdScalarTwoRegMisc(const Decoder::AdvSimdScalarTwoRegMiscArgs& args);
  void AdvSimdScalarThreeSame(const Decoder::AdvSimdScalarThreeSameArgs& args);
  void AdvSimdScalarPairwise(const Decoder::AdvSimdScalarPairwiseArgs& args);
  void AdvSimdShiftByImm(const Decoder::AdvSimdShiftImmArgs& args);
  void AdvSimdVecXIndexedElement(const Decoder::AdvSimdVecXIdxArgs& args);
  void AdvSimdScalarXIndexedElement(const Decoder::AdvSimdScalarXIdxArgs& args);
  void AdvSimdMultiStruct(uint8_t rt,
                          uint8_t rn,
                          uint8_t num_regs,
                          uint8_t size,
                          bool q,
                          bool is_store,
                          bool postindex,
                          uint8_t rm,
                          bool is_interleaved);
  void AdvSimdSingleStruct(const Decoder::AdvSimdSingleStructArgs& args);

  // Rare / extension fallbacks (MTE, FCMA, BF16, DotProd, I8MM, Crypto).
  void MteDataProc(const Decoder::MteDataProcArgs& args);
  void MteLoadStore(const Decoder::MteLoadStoreArgs& args);
  void AdvSimdFcma(const Decoder::FcmaArgs& args);
  void AdvSimdFcmaIdx(const Decoder::FcmaIdxArgs& args);
  void AdvSimdBf16ThreeSame(const Decoder::Bf16ThreeSameArgs& args);
  void AdvSimdDotProduct(const Decoder::DotProductArgs& args);
  void AdvSimdMatMul(const Decoder::MatMulArgs& args);
  void Sha512(Decoder::Sha512Op op, uint8_t rd, uint8_t rn, uint8_t rm);
  void Eor3(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra);
  void Bcax(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra);
  void Rax1(uint8_t rd, uint8_t rn, uint8_t rm);
  void Xar(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t imm6);
  void Sm4e(uint8_t rd, uint8_t rn);
  void Sm4ekey(uint8_t rd, uint8_t rn, uint8_t rm);
  void Sm3ss1(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t ra);
  void Sm3tt(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t imm2, uint8_t op);
  void Sm3partw1(uint8_t rd, uint8_t rn, uint8_t rm);
  void Sm3partw2(uint8_t rd, uint8_t rn, uint8_t rm);
  void CryptoAes(uint8_t rd, uint8_t rn, uint8_t opcode);
  void CryptoSha3Reg(uint8_t rd, uint8_t rn, uint8_t rm, uint8_t opcode);
  void CryptoSha2Reg(uint8_t rd, uint8_t rn, uint8_t opcode);

 private:
  struct ScopedTemp {
    Rv64RegisterCache* cache;
    Register reg;
    explicit ScopedTemp(Rv64RegisterCache* c) : cache(c), reg(c->AllocTemp()) {}
    ~ScopedTemp() {
      if (cache) {
        cache->FreeTemp(reg);
      }
    }
    ScopedTemp(const ScopedTemp&) = delete;
    ScopedTemp& operator=(const ScopedTemp&) = delete;
    operator Register() const { return reg; }
  };

  struct DeferredFallback {
    Asm::Label* slow_label;
    Asm::Label* resume_label;
    GuestAddr insn_pc;
    Rv64LazyFlagOp lazy_flag_op;
    std::vector<Rv64RegisterCache::SavedEntry> mapped_entries;
    std::vector<Rv64VectorCache::SavedVEntry> mapped_ventries;
    std::vector<Rv64FpRegCache::SavedFEntry> mapped_fentries;
    bool restore_vtype;
    uint8_t vtype_vl;
    Asm::Vsew vtype_sew;
    Asm::Vlmul vtype_lmul;
    bool exit_after_interpret = false;
  };

  struct RecoveryStub {
    Asm::Label* label;
    GuestAddr insn_pc;
    Rv64LazyFlagOp lazy_flag_op;
    std::vector<Rv64RegisterCache::SavedEntry> mapped_entries;
    std::vector<Rv64VectorCache::SavedVEntry> mapped_ventries;
    std::vector<Rv64FpRegCache::SavedFEntry> mapped_fentries;
  };

  struct PendingCompare {
    bool valid = false;
    bool is_64bit = false;
    bool is_sub = true;
    bool has_imm = false;
    uint32_t imm = 0;
    Register lhs = Asm::zero;
    Register rhs = Asm::zero;
    bool lhs_zext32 = false;
    bool rhs_zext32 = false;
  };

  struct PendingFpCompare {
    bool valid = false;
    bool is_double = false;
    bool with_zero = false;
    Asm::FpRegister fn = Asm::fa0;
    Asm::FpRegister fm = Asm::fa0;
  };

  struct SideExitStub {
    Asm::Label* label;
    GuestAddr target_pc;
    bool check_pending_signals;
    bool flags_live;
    Rv64LazyFlagOp lazy_flag_op;
    bool has_pending_fp_cmp = false;
    PendingFpCompare pending_fp_cmp{};
    bool has_pending_cmp = false;
    PendingCompare pending_cmp{};
    std::vector<Rv64RegisterCache::SavedEntry> mapped_entries;
    std::vector<Rv64VectorCache::SavedVEntry> mapped_ventries;
    std::vector<Rv64FpRegCache::SavedFEntry> mapped_fentries;
  };

  struct LiteralSlot {
    Asm::Label* label;
    uint64_t initial_value;
    DiskRelocKind kind;
    uint32_t symbol_or_aux;
    int64_t addend;
  };

  // Emit inline Tier-0 C++ interpreter call for current instruction (`pc_`).
  // Flushes all cached GPRs, syncs `cpu.insn_addr` and `residence`, invokes
  // `berberis_InterpretSingleInsn(ThreadState*)`, restores `kTpidrReg` & residence.
  // If `ends_region` is true, exits generated code / dispatches to updated `cpu.insn_addr`.
  void EmitInterpreterFallback(bool ends_region = false);

  // Schedule an out-of-line Tier-0 interpreter fallback stub at region end.
  // Returns the slowpath label to branch to; execution resumes at `resume_label`
  // with all mapped GPRs reloaded and `kTpidrReg` restored.
  Asm::Label* AddDeferredFallback(Asm::Label* resume_label, bool exit_after_interpret = false);

  // Register a SIGSEGV recovery point on the next memory instruction.
  // If it faults, the recovery stub flushes dirty GPRs and re-enters the interpreter
  // at `pc_` so precise guest fault state / signal delivery is preserved.
  Asm::Label* MakeRecoveryLabel();

  // Schedule an out-of-line side-exit stub for a merged conditional branch so
  // the hot fallthrough path keeps cached GPRs and lazy NZCV intact.
  Asm::Label* AddSideExit(GuestAddr target_pc,
                          bool check_pending_signals,
                          bool flags_live,
                          const PendingFpCompare* deferred_fp_cmp = nullptr,
                          const PendingCompare* deferred_cmp = nullptr);

  // Relocatable 64-bit constant pool emitters for persistent on-disk JIT cache.
  void EmitLoadHostSymbol(Register dst, DiskRelocSymbol sym);
  void EmitLoadGuestAddr(Register dst, GuestAddr addr);
  void EmitLoadGuestPageAddr(Register dst, uint32_t pc_offset, int64_t page_offset);
  void EmitLoadTranslationCacheSlot(Register dst, GuestAddr target_pc);
  void EmitCheckSignalsReloc();
  void EmitDirectDispatchReloc(GuestAddr target_pc, bool check_pending_signals);
  void EmitIndirectDispatchLookupOnly();
  void EmitIndirectDispatchReloc(Register target);
  void EmitShadowReturnPush(GuestAddr ret_guest_pc);
  void EmitShadowReturnDispatch();
  void EmitIndirectPicDispatch(GuestAddr site_pc);
  void EmitExitGeneratedCodeReloc(Register target);
  void EmitLiteralPool();

  // Compiled C++ crypto intrinsic thunk callers (zero InterpretInsn bailouts).
  void EmitCryptoThunk2(DiskRelocSymbol sym, uint8_t rd, uint8_t rn);
  void EmitCryptoThunk3(DiskRelocSymbol sym, uint8_t rd, uint8_t rn, uint8_t rm);
  void EmitCryptoThunkPmull(DiskRelocSymbol sym, uint8_t rd, uint8_t rn, uint8_t rm, bool q);

  // Shared helpers across scalar & FP/NEON translation units.
  void ExitRegion(GuestAddr target_pc, bool check_pending_signals = true);
  void ExitRegionIndirect(Register target);
  bool TryEmitIfElseDiamond(Condition cond,
                            GuestAddr taken_pc,
                            GuestAddr fallthrough_pc,
                            PendingCompare* fused_cmp);
  void EmitZext32(Register dst, Register src);
  void EmitSext32(Register dst, Register src);
  void EmitExtendValue(Register dst, Register src, uint8_t extend_type, uint8_t shift_amount);
  Register AllocAluDst() {
    if (hint_dst_reg_ < 31 && params_.enable_reg_mapping &&
        reg_cache_.IsGuestCached(hint_dst_reg_)) {
      Register dst = reg_cache_.AcquireForWrite(hint_dst_reg_);
      hint_dst_reg_ = 31;
      return dst;
    }
    return reg_cache_.AllocTemp();
  }
  void EmitComputeAddress(Register dst, Register base, int64_t offset);
  void EmitComputeRegAddress(Register dst,
                             Register base,
                             Register offset_reg,
                             uint8_t extend_type,
                             uint8_t shift_amount);
  static Condition InvertCondition(Condition cond) {
    return static_cast<Condition>(static_cast<uint8_t>(cond) ^ 1u);
  }

  void SetLazyFlags(Rv64LazyFlagOp op, Register lhs, Register rhs);
  void SetLazyLogicFlags(Rv64LazyFlagOp op, Register res);
  void DiscardLazyFlags();
  void MaterializeLazyFlags();
  void EmitMaterializeLazyFlagsForOp(Rv64LazyFlagOp op);
  void EmitMaterializePendingCompare(const PendingCompare& cmp);
  void EmitBranchOnCompare(const PendingCompare& cmp, Condition cond, const Asm::Label& target);
  void EmitMaterializePendingFpCompare(const PendingFpCompare& cmp);
  void EmitBranchOnFpCompare(const PendingFpCompare& cmp,
                             Condition cond,
                             const Asm::Label& target);
  void EmitEvalCondition(Register dst, Condition cond);
  void EmitEvalLazyCondition(Register dst, Rv64LazyFlagOp op, Condition cond);
  void EmitBranchOnLazyCondition(Rv64LazyFlagOp op,
                                 Condition cond,
                                 bool invert,
                                 const Asm::Label& target);
  void EmitPackNzcvAdd(Register lhs, Register rhs, Register res, bool is_64bit);
  void EmitPackNzcvSub(Register lhs, Register rhs, Register res, bool is_64bit);
  void EmitPackNzcvLogic(Register res, bool is_64bit);
  void EmitPackNzcvAddUnconditional(Register lhs, Register rhs, Register res, bool is_64bit);
  void EmitPackNzcvSubUnconditional(Register lhs, Register rhs, Register res, bool is_64bit);
  void EmitPackNzcvLogicUnconditional(Register res, bool is_64bit);
  void EmitDeferredStubs();
  void EmitGuardDefaultFpcr(Asm::Label* slow_label);

  static int32_t SimdRegOffset(uint8_t vreg) {
    CHECK_LT(vreg, kNumGuestSimdRegs);
    return static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                static_cast<size_t>(vreg) * sizeof(__uint128_t));
  }

  MachineCode* machine_code_;
  Asm as_;
  Rv64RegisterCache reg_cache_;
  GuestAddr start_pc_;
  GuestAddr pc_;
  LiteTranslateParams params_;
  uint32_t extra_consumed_bytes_ = 0;
  uint8_t hint_dst_reg_ = 31;
  bool flags_live_ = true;
  bool skip_zext32_ = false;
  bool did_skip_zext32_ = false;
  uint32_t non_zext_w32_mask_ = 0;
  bool next_insn_is_bcond_ = false;
  bool merge_fallthrough_ = false;
  bool side_exit_flags_live_ = true;
  MemOrderingTag mem_ordering_ = MemOrderingTag::kShared;
  Rv64LazyFlagOp lazy_flag_op_ = Rv64LazyFlagOp::kNone;
  PendingCompare pending_cmp_;
  PendingFpCompare pending_fp_cmp_;
  bool is_region_end_reached_ = false;
  bool success_ = true;
  bool rvv128_enabled_ = false;
  Rv64VectorCache vreg_cache_;
  Rv64FpRegCache freg_cache_;
  bool fpcr_zero_verified_ = false;
  bool loop_kills_flags_before_read_ = false;
  Asm::Label* loop_preload_label_ = nullptr;
  Asm::Label* loop_header_label_ = nullptr;
  std::vector<Rv64RegisterCache::SavedEntry> loop_entry_snapshot_;
  std::vector<Rv64VectorCache::SavedVEntry> loop_vreg_snapshot_;
  std::vector<Rv64FpRegCache::SavedFEntry> loop_freg_snapshot_;
  uint32_t loop_vreg_dead_at_header_mask_ = 0;
  size_t estimated_epilogue_bytes_ = 256;
  std::vector<DeferredFallback> deferred_fallbacks_;
  std::vector<RecoveryStub> recovery_stubs_;
  std::vector<SideExitStub> side_exits_;
  std::vector<LiteralSlot> literal_slots_;
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_LITE_TRANSLATOR_H_
