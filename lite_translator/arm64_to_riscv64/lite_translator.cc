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

#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/base/config_globals.h"
#include "berberis/code_gen_lib/code_gen_lib.h"
#include "berberis/device_arch_info/riscv64/capabilities.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/intrinsics/crypto_intrinsics.h"
#include "berberis/runtime/tier2_worker.h"
#include "berberis/runtime_primitives/indirect_branch_pic.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

extern "C" void berberis_InterpretSingleInsn(berberis::ThreadState* state);

extern "C" void berberis_InvalidateGuestCacheLine(berberis::GuestAddr addr) {
  constexpr berberis::GuestAddr kCacheLine = 64;
  berberis::GuestAddr line = addr & ~(kCacheLine - 1);
  berberis::GuestAddr end = (line <= std::numeric_limits<berberis::GuestAddr>::max() - kCacheLine)
                                ? (line + kCacheLine)
                                : std::numeric_limits<berberis::GuestAddr>::max();
  berberis::InvalidateGuestRange(line, end);
}

extern "C" void berberis_InvalidateAllGuestCode() {
  berberis::InvalidateGuestRange(0, std::numeric_limits<berberis::GuestAddr>::max());
}

namespace berberis {

namespace {

uint64_t ResolveHostSymbolAddr(DiskRelocSymbol sym) {
  switch (sym) {
    case DiskRelocSymbol::kEntryExitGeneratedCode:
      return static_cast<uint64_t>(kEntryExitGeneratedCode);
    case DiskRelocSymbol::kTranslationCacheMainTablePtr:
      return reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->main_table_ptr());
    case DiskRelocSymbol::kInterpretSingleInsn:
      return reinterpret_cast<uint64_t>(&berberis_InterpretSingleInsn);
    case DiskRelocSymbol::kInvalidateGuestCacheLine:
      return reinterpret_cast<uint64_t>(&berberis_InvalidateGuestCacheLine);
    case DiskRelocSymbol::kInvalidateAllGuestCode:
      return reinterpret_cast<uint64_t>(&berberis_InvalidateAllGuestCode);
    case DiskRelocSymbol::kCryptoAese:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAese);
    case DiskRelocSymbol::kCryptoAesd:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAesd);
    case DiskRelocSymbol::kCryptoAesmc:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAesmc);
    case DiskRelocSymbol::kCryptoAesimc:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoAesimc);
    case DiskRelocSymbol::kCryptoPmull8:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoPmull8);
    case DiskRelocSymbol::kCryptoPmull64:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoPmull64);
    case DiskRelocSymbol::kCryptoSha256H:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256H);
    case DiskRelocSymbol::kCryptoSha256H2:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256H2);
    case DiskRelocSymbol::kCryptoSha256Su0:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256Su0);
    case DiskRelocSymbol::kCryptoSha256Su1:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha256Su1);
    case DiskRelocSymbol::kCryptoSha1C:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1C);
    case DiskRelocSymbol::kCryptoSha1P:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1P);
    case DiskRelocSymbol::kCryptoSha1M:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1M);
    case DiskRelocSymbol::kCryptoSha1Su0:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1Su0);
    case DiskRelocSymbol::kCryptoSha1H:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1H);
    case DiskRelocSymbol::kCryptoSha1Su1:
      return reinterpret_cast<uint64_t>(&intrinsics::berberis_CryptoSha1Su1);
    case DiskRelocSymbol::kIndirectPicTablePtr:
      return reinterpret_cast<uint64_t>(IndirectBranchPicTable::GetInstance()->sites_ptr());
    case DiskRelocSymbol::kResolveIndirectPicMiss:
      return reinterpret_cast<uint64_t>(&berberis_ResolveIndirectPicMiss);
    case DiskRelocSymbol::kTier2CounterTablePtr:
      return reinterpret_cast<uint64_t>(Tier2Worker::GetInstance()->counters_ptr());
    case DiskRelocSymbol::kEntryHandleLiteCounterThresholdReached:
      return reinterpret_cast<uint64_t>(&berberis_entry_HandleLiteCounterThresholdReached);
    case DiskRelocSymbol::kNone:
      break;
  }
  CHECK(false);
  return 0;
}

}  // namespace

bool LiteTranslator::HostSupportsRvv128() {
  return device_arch_info::GetRiscv64Capabilities().SupportsRvv128();
}

LiteTranslator::LiteTranslator(MachineCode* machine_code,
                               GuestAddr start_pc,
                               LiteTranslateParams params)
    : machine_code_(machine_code),
      as_(machine_code),
      reg_cache_(&as_, params.enable_reg_mapping),
      start_pc_(start_pc),
      pc_(start_pc),
      params_(params),
      rvv128_enabled_(HostSupportsRvv128()),
      vreg_cache_(&as_, rvv128_enabled_ && params.enable_reg_mapping),
      freg_cache_(&as_, params.enable_reg_mapping) {}

void LiteTranslator::StartRegion(GuestAddr start_pc,
                                 uint32_t loop_preload_gpr_mask,
                                 bool loop_kills_flags_before_read,
                                 uint32_t loop_preload_vreg_mask,
                                 uint32_t loop_preload_freg_s_mask,
                                 uint32_t loop_preload_freg_d_mask,
                                 uint32_t loop_vreg_dead_at_header_mask) {
  start_pc_ = start_pc;
  pc_ = start_pc;
  extra_consumed_bytes_ = 0;
  lazy_flag_op_ = Rv64LazyFlagOp::kNone;
  pending_cmp_.valid = false;
  pending_fp_cmp_.valid = false;
  is_region_end_reached_ = false;
  success_ = true;
  fpcr_zero_verified_ = false;
  loop_kills_flags_before_read_ = loop_kills_flags_before_read;
  loop_preload_label_ = nullptr;
  loop_header_label_ = nullptr;
  loop_entry_snapshot_.clear();
  loop_vreg_snapshot_.clear();
  loop_freg_snapshot_.clear();
  loop_vreg_dead_at_header_mask_ = loop_vreg_dead_at_header_mask;
  non_zext_w32_mask_ = 0;
  did_skip_zext32_ = false;
  estimated_epilogue_bytes_ = 256;
  deferred_fallbacks_.clear();
  recovery_stubs_.clear();
  side_exits_.clear();
  literal_slots_.clear();
  reg_cache_.ResetTemps();
  reg_cache_.InvalidateAll();
  vreg_cache_.InvalidateAll();
  freg_cache_.InvalidateAll();

  // Emit Zicfilp wildcard landing pad at region entry when enabled.
  if (device_arch_info::GetRiscv64Capabilities().has_zicfilp) {
    as_.Lpad(0);
  }

  const bool has_custom_counter =
      params_.enable_self_profiling && params_.counter_location != nullptr;
  const bool has_indexed_counter =
      params_.enable_self_profiling && params_.counter_location == nullptr;
  // Indexed counter profiling uses symbolic DiskRelocSymbol::kTier2CounterTablePtr
  // and remains 100% position-independent and disk-cacheable.
  machine_code_->set_disk_cacheable(!has_custom_counter);

  // Optional hotness counter increment at region entry.
  if (has_custom_counter) {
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
  } else if (has_indexed_counter) {
    auto* cont = as_.MakeLabel();
    const uint32_t slot = Tier2Worker::CounterSlotForPc(start_pc_);
    const int64_t byte_off = static_cast<int64_t>(slot) * static_cast<int64_t>(sizeof(uint32_t));
    EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kTier2CounterTablePtr);
    if (byte_off != 0) {
      if (byte_off >= -2048 && byte_off <= 2047) {
        as_.Addi(as_.t0, as_.t0, static_cast<int32_t>(byte_off));
      } else {
        as_.Li(as_.t2, byte_off);
        as_.Add(as_.t0, as_.t0, as_.t2);
      }
    }
    as_.Lwu(as_.t1, {.base = as_.t0, .disp = 0});
    as_.Addiw(as_.t1, as_.t1, 1);
    as_.Sw(as_.t1, {.base = as_.t0, .disp = 0});
    as_.Li(as_.t2, static_cast<int64_t>(params_.counter_threshold));
    as_.Bltu(as_.t1, as_.t2, *cont);
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, start_pc_);
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryHandleLiteCounterThresholdReached);
    as_.Jr(as_.t1);
    as_.Bind(cont);
  }

  // Bind in-region self-loop header after optional profiling counter so hot
  // backward branches bypass both TranslationCache dispatch and counter updates.
  // When loop_preload_gpr_mask is set, preload loop-carried GPRs once before
  // loop_header_label_ and mark them dirty so the back-edge skips FlushAll().
  if (params_.allow_in_region_loops) {
    loop_preload_label_ = as_.MakeLabel();
    as_.Bind(loop_preload_label_);
    if (loop_preload_gpr_mask != 0 && params_.enable_reg_mapping) {
      for (uint8_t g = 0; g < 31; ++g) {
        if ((loop_preload_gpr_mask & (1u << g)) != 0) {
          (void)reg_cache_.GetForRead(g);
        }
      }
      reg_cache_.MarkAllMappedDirty();
      loop_entry_snapshot_ = reg_cache_.CaptureMappedEntries();
    }
    if (loop_preload_vreg_mask != 0 && vreg_cache_.enabled()) {
      for (uint8_t v = 0; v < 32; ++v) {
        if ((loop_preload_vreg_mask & (1u << v)) != 0) {
          (void)vreg_cache_.GetForRead128(v, /*elem_size_log2=*/3);
        }
      }
      loop_vreg_snapshot_ = vreg_cache_.CaptureMappedEntries();
    }
    if ((loop_preload_freg_s_mask != 0 || loop_preload_freg_d_mask != 0) &&
        freg_cache_.enabled()) {
      for (uint8_t f = 0; f < 32; ++f) {
        if ((loop_preload_freg_s_mask & (1u << f)) != 0) {
          (void)freg_cache_.GetForRead(f, /*is_double=*/false);
        } else if ((loop_preload_freg_d_mask & (1u << f)) != 0) {
          (void)freg_cache_.GetForRead(f, /*is_double=*/true);
        }
      }
      loop_freg_snapshot_ = freg_cache_.CaptureMappedEntries();
    }
    loop_header_label_ = as_.MakeLabel();
    as_.Bind(loop_header_label_);
  }
}

void LiteTranslator::StartInstruction(GuestAddr pc,
                                      bool flags_live,
                                      bool merge_fallthrough,
                                      bool side_exit_flags_live,
                                      MemOrderingTag mem_ordering,
                                      bool skip_zext32) {
  pc_ = pc;
  flags_live_ = flags_live;
  skip_zext32_ = skip_zext32;
  did_skip_zext32_ = false;
  merge_fallthrough_ = merge_fallthrough;
  side_exit_flags_live_ = side_exit_flags_live;
  mem_ordering_ = mem_ordering;
  extra_consumed_bytes_ = 0;
  hint_dst_reg_ = 31;
  next_insn_is_bcond_ = false;
  bool flag_free_alu = false;
  if (params_.enable_reg_mapping) {
    uint32_t insn = 0;
    std::memcpy(&insn, ToHostAddr<const void>(pc), sizeof(insn));
    uint8_t rd = static_cast<uint8_t>(insn & 31u);
    if (rd < 31u) {
      // Logical (shifted reg), Add/Sub (shifted reg, S=0, shift!=3), 32-bit EXTR (imms<32).
      const bool is_logical = (insn & 0x1f00'0000u) == 0x0a00'0000u;
      const bool is_addsub_shifted =
          (insn & 0x3f20'0000u) == 0x0b00'0000u && ((insn >> 22) & 3u) != 3u;
      const bool is_extr32 =
          (insn & 0x7fa0'0000u) == 0x1380'0000u && ((insn >> 10) & 63u) < 32u;
      if (is_logical || is_addsub_shifted || is_extr32) {
        hint_dst_reg_ = rd;
        // Strictly flag-free subset (exclude ANDS/BICS where opc == 3).
        flag_free_alu = !(is_logical && ((insn >> 29) & 3u) == 3u);
      }
    }
    if ((insn & 0x5f20'fc00u) == 0x1e20'2000u && pc + 8 <= params_.end_pc &&
        ((pc + 4) & ~GuestAddr{0xfff}) == (pc & ~GuestAddr{0xfff})) {
      uint32_t next_insn = 0;
      std::memcpy(&next_insn, ToHostAddr<const void>(pc + 4), sizeof(next_insn));
      if ((next_insn & 0xff00'0010u) == 0x5400'0000u && (next_insn & 0xfu) < 14u) {
        next_insn_is_bcond_ = true;
      }
    }
  }
  // Allow borrowing s9/s10 for 16-slot GPR caching only during flag-free ALU
  // sequences while lazy_flag_op_ == kNone (s8 == 0). Flush immediately before
  // any other instruction so lazy NZCV evaluation never aliases s9/s10.
  if (flag_free_alu && lazy_flag_op_ == Rv64LazyFlagOp::kNone &&
      !pending_cmp_.valid && !pending_fp_cmp_.valid) {
    reg_cache_.SetAllowFlagSlots(true);
  } else {
    reg_cache_.FlushAndDisableFlagSlots();
  }
  reg_cache_.ResetTemps();
}

void LiteTranslator::EndInstruction() {
  reg_cache_.ResetTemps();
}

bool LiteTranslator::ShouldStopRegion(uint32_t insn_count) const {
  if (insn_count == 0) {
    return false;
  }
  const uint32_t max_insns =
      params_.max_trace_insns > 0 ? params_.max_trace_insns : GetBigBlockMaxInsns();
  // Keep total region + out-of-line stubs safely below RV64's +/-4096 B-type
  // conditional branch offset limit.
  constexpr size_t kMaxRegionBytes = 3000;
  if (insn_count >= max_insns) {
    return true;
  }
  return as_.pc() + estimated_epilogue_bytes_ >= kMaxRegionBytes;
}

void LiteTranslator::FinishRegion(GuestAddr next_pc) {
  if (!is_region_end_reached_ && non_zext_w32_mask_ != 0) {
    // Safety net: if ShouldStopRegion() ended the region early before a
    // subsequent overwrite killed upper 32 bits, zero-extend any pending W32 regs.
    uint32_t mask = non_zext_w32_mask_;
    non_zext_w32_mask_ = 0;
    for (uint8_t g = 0; g < 31; ++g) {
      if ((mask & (1u << g)) != 0) {
        Register r = reg_cache_.GetForRead(g);
        EmitZext32(r, r);
        reg_cache_.SetGuestReg(g, r);
      }
    }
  }
  if (pending_fp_cmp_.valid) {
    if (!is_region_end_reached_ && flags_live_) {
      EmitMaterializePendingFpCompare(pending_fp_cmp_);
    }
    pending_fp_cmp_.valid = false;
  }
  if (pending_cmp_.valid) {
    if (!is_region_end_reached_ && flags_live_) {
      EmitMaterializePendingCompare(pending_cmp_);
    }
    pending_cmp_.valid = false;
  }
  if (!is_region_end_reached_) {
    if (!flags_live_) {
      DiscardLazyFlags();
    }
    ExitRegion(next_pc, /*check_pending_signals=*/true);
  }
  EmitDeferredStubs();
  EmitLiteralPool();
  as_.Finalize();
}

void LiteTranslator::EmitLoadHostSymbol(Register dst, DiskRelocSymbol sym) {
  auto* label = as_.MakeLabel();
  uint64_t addr = ResolveHostSymbolAddr(sym);
  literal_slots_.push_back(LiteralSlot{
      label,
      addr,
      DiskRelocKind::kHostSymbol,
      static_cast<uint32_t>(sym),
      0,
  });
  as_.Ld(dst, *label);
}

void LiteTranslator::EmitLoadGuestAddr(Register dst, GuestAddr addr) {
  auto* label = as_.MakeLabel();
  int64_t addend = static_cast<int64_t>(addr - start_pc_);
  literal_slots_.push_back(LiteralSlot{
      label,
      static_cast<uint64_t>(addr),
      DiskRelocKind::kGuestAddr,
      0,
      addend,
  });
  as_.Ld(dst, *label);
}

void LiteTranslator::EmitLoadGuestPageAddr(Register dst, uint32_t pc_offset, int64_t page_offset) {
  auto* label = as_.MakeLabel();
  uint64_t page_base = (static_cast<uint64_t>(start_pc_ + pc_offset)) & ~uint64_t{0xfff};
  uint64_t addr = page_base + static_cast<uint64_t>(page_offset);
  literal_slots_.push_back(LiteralSlot{
      label,
      addr,
      DiskRelocKind::kGuestPageAddr,
      pc_offset,
      page_offset,
  });
  as_.Ld(dst, *label);
}

void LiteTranslator::EmitLoadTranslationCacheSlot(Register dst, GuestAddr target_pc) {
  CHECK_EQ(target_pc & GuestAddr{0xffff'0000'0000'0000U}, 0);
  auto* label = as_.MakeLabel();
  uint64_t slot_ptr =
      reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->GetHostCodePtr(target_pc));
  int64_t addend = static_cast<int64_t>(target_pc - start_pc_);
  literal_slots_.push_back(LiteralSlot{
      label,
      slot_ptr,
      DiskRelocKind::kTranslationCacheSlot,
      0,
      addend,
  });
  as_.Ld(dst, *label);
}

void LiteTranslator::EmitCheckSignalsReloc() {
  auto* skip = as_.MakeLabel();
  as_.Lbu(as_.t1,
          {.base = Rv64RegisterCache::kStateReg,
           .disp = static_cast<int32_t>(offsetof(ThreadState, pending_signals_status))});
  as_.Addi(as_.t1, as_.t1, -static_cast<int32_t>(kPendingSignalsPresent));
  as_.Bnez(as_.t1, *skip);
  EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
  as_.Jr(as_.t1);
  as_.Bind(skip);
}

void LiteTranslator::EmitDirectDispatchReloc(GuestAddr target_pc, bool check_pending_signals) {
  EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, target_pc);

  if (!config::kLinkJumpsBetweenRegions) {
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
    return;
  }

  if (check_pending_signals) {
    EmitCheckSignalsReloc();
  }

  EmitLoadTranslationCacheSlot(as_.t1, target_pc);
  as_.Ld(as_.t1, {.base = as_.t1, .disp = 0});
  as_.Jr(as_.t1);
}

void LiteTranslator::EmitIndirectDispatchLookupOnly() {
  as_.Lui(as_.t1, 0x100'0000);
  as_.Addi(as_.t1, as_.t1, -1);
  as_.Srli(as_.t2, Rv64RegisterCache::kInsnAddrReg, 24);
  as_.And(as_.t2, as_.t2, as_.t1);
  EmitLoadHostSymbol(as_.t3, DiskRelocSymbol::kTranslationCacheMainTablePtr);
  as_.Sh3add(as_.t2, as_.t2, as_.t3);
  as_.Ld(as_.t2, {.base = as_.t2, .disp = 0});

  as_.And(as_.t1, as_.t1, Rv64RegisterCache::kInsnAddrReg);
  as_.Sh3add(as_.t1, as_.t1, as_.t2);
  as_.Ld(as_.t1, {.base = as_.t1, .disp = 0});
  as_.Jr(as_.t1);
}

void LiteTranslator::EmitIndirectDispatchReloc(Register target) {
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }

  if (!config::kLinkJumpsBetweenRegions) {
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
    return;
  }

  EmitCheckSignalsReloc();
  EmitIndirectDispatchLookupOnly();
}

void LiteTranslator::EmitShadowReturnPush(GuestAddr ret_guest_pc) {
  // Load current host code address for `ret_guest_pc` from its permanent
  // TranslationCache slot (relocatable for DiskTranslationCache).
  EmitLoadTranslationCacheSlot(as_.t0, ret_guest_pc);
  as_.Ld(as_.t0, {.base = as_.t0, .disp = 0});
  EmitLoadGuestAddr(as_.t1, ret_guest_pc);

  // t2 = shadow_ret_top & 15; t3 = &state->shadow_ret_stack[t2]
  as_.Ld(as_.t2,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, shadow_ret_top))});
  as_.Andi(as_.t2, as_.t2, static_cast<int32_t>(kRv64ShadowRetStackMask));
  as_.Slli(as_.t3, as_.t2, 4);
  as_.Addi(as_.t4, Rv64RegisterCache::kStateReg,
           static_cast<int32_t>(offsetof(ThreadState, shadow_ret_stack)));
  as_.Add(as_.t3, as_.t4, as_.t3);

  as_.Sd(as_.t1,
         {.base = as_.t3,
          .disp = static_cast<int32_t>(offsetof(Rv64ShadowRetEntry, expected_guest_lr))});
  as_.Sd(as_.t0,
         {.base = as_.t3,
          .disp = static_cast<int32_t>(offsetof(Rv64ShadowRetEntry, host_ret_addr))});

  as_.Addi(as_.t2, as_.t2, 1);
  as_.Andi(as_.t2, as_.t2, static_cast<int32_t>(kRv64ShadowRetStackMask));
  as_.Sd(as_.t2,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, shadow_ret_top))});
}

void LiteTranslator::EmitShadowReturnDispatch() {
  EmitCheckSignalsReloc();

  auto* mismatch = as_.MakeLabel();
  // new_top = (shadow_ret_top - 1) & 15
  as_.Ld(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, shadow_ret_top))});
  as_.Addi(as_.t0, as_.t0, -1);
  as_.Andi(as_.t0, as_.t0, static_cast<int32_t>(kRv64ShadowRetStackMask));

  // t1 = &state->shadow_ret_stack[new_top]
  as_.Slli(as_.t1, as_.t0, 4);
  as_.Addi(as_.t2, Rv64RegisterCache::kStateReg,
           static_cast<int32_t>(offsetof(ThreadState, shadow_ret_stack)));
  as_.Add(as_.t1, as_.t2, as_.t1);

  // Verify X30 (in s11) == expected_guest_lr and host_ret_addr != 0.
  as_.Ld(as_.t2,
         {.base = as_.t1,
          .disp = static_cast<int32_t>(offsetof(Rv64ShadowRetEntry, expected_guest_lr))});
  as_.Bne(as_.t2, Rv64RegisterCache::kInsnAddrReg, *mismatch);
  as_.Ld(as_.t3,
         {.base = as_.t1,
          .disp = static_cast<int32_t>(offsetof(Rv64ShadowRetEntry, host_ret_addr))});
  as_.Beqz(as_.t3, *mismatch);

  // Commit popped top and clear slot to prevent stale reuse on underflow.
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, shadow_ret_top))});
  as_.Sd(as_.zero,
         {.base = as_.t1,
          .disp = static_cast<int32_t>(offsetof(Rv64ShadowRetEntry, expected_guest_lr))});
  as_.Jr(as_.t3);

  as_.Bind(mismatch);
  EmitIndirectDispatchLookupOnly();
}

void LiteTranslator::EmitIndirectPicDispatch(GuestAddr site_pc) {
  EmitCheckSignalsReloc();

  const uint32_t pic_index = IndirectBranchPicTable::SiteIndexForGuestPc(site_pc);
  const int64_t site_offset =
      static_cast<int64_t>(pic_index) * static_cast<int64_t>(sizeof(IndirectBranchPicSite));

  auto* check_slot_1 = as_.MakeLabel();
  auto* pic_miss = as_.MakeLabel();

  EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kIndirectPicTablePtr);
  if (site_offset != 0) {
    if (site_offset >= -2048 && site_offset <= 2047) {
      as_.Addi(as_.t0, as_.t0, static_cast<int32_t>(site_offset));
    } else {
      as_.Li(as_.t5, site_offset);
      as_.Add(as_.t0, as_.t0, as_.t5);
    }
  }

  const bool elide_pic_fence = device_arch_info::GetRiscv64Capabilities().has_ssdtso;

  // Seqlock begin: odd sequence number means concurrent writer -> miss.
  as_.Ld(as_.t1,
         {.base = as_.t0, .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, seq))});
  as_.Andi(as_.t2, as_.t1, 1);
  as_.Bnez(as_.t2, *pic_miss);
  if (!elide_pic_fence) {
    as_.Fence(0b0010, 0b0010);
  }

  // Entry 0 check.
  as_.Ld(as_.t2,
         {.base = as_.t0,
          .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, guest_pc_0))});
  as_.Bne(as_.t2, Rv64RegisterCache::kInsnAddrReg, *check_slot_1);
  as_.Ld(as_.t3,
         {.base = as_.t0,
          .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, host_addr_0))});
  as_.Beqz(as_.t3, *pic_miss);
  if (!elide_pic_fence) {
    as_.Fence(0b0010, 0b0010);
  }
  as_.Ld(as_.t4,
         {.base = as_.t0, .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, seq))});
  as_.Bne(as_.t1, as_.t4, *pic_miss);
  as_.Jr(as_.t3);

  // Entry 1 check.
  as_.Bind(check_slot_1);
  as_.Ld(as_.t2,
         {.base = as_.t0,
          .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, guest_pc_1))});
  as_.Bne(as_.t2, Rv64RegisterCache::kInsnAddrReg, *pic_miss);
  as_.Ld(as_.t3,
         {.base = as_.t0,
          .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, host_addr_1))});
  as_.Beqz(as_.t3, *pic_miss);
  if (!elide_pic_fence) {
    as_.Fence(0b0010, 0b0010);
  }
  as_.Ld(as_.t4,
         {.base = as_.t0, .disp = static_cast<int32_t>(offsetof(IndirectBranchPicSite, seq))});
  as_.Bne(as_.t1, as_.t4, *pic_miss);
  as_.Jr(as_.t3);

  // Miss path: resolve via TranslationCache and rotate/update W^X data table.
  as_.Bind(pic_miss);
  as_.Mv(as_.a0, Rv64RegisterCache::kInsnAddrReg);
  as_.Li(as_.a1, static_cast<int64_t>(pic_index));
  EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kResolveIndirectPicMiss);
  as_.Jalr(as_.t0);
  as_.Jr(as_.a0);
}

void LiteTranslator::EmitExitGeneratedCodeReloc(Register target) {
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }
  EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
  as_.Jr(as_.t1);
}

void LiteTranslator::EmitLiteralPool() {
  if (literal_slots_.empty()) {
    return;
  }
  // Align tail literal pool to 8 bytes for clean aligned 64-bit loads.
  if ((as_.pc() & 4u) != 0) {
    as_.Nop();
  }
  for (const auto& slot : literal_slots_) {
    as_.Bind(slot.label);
    uint32_t slot_offset = as_.pc();
    as_.Emit64(static_cast<int64_t>(slot.initial_value));
    machine_code_->AddDiskRelocation(slot_offset, slot.kind, slot.symbol_or_aux, slot.addend);
  }
}

void LiteTranslator::EmitCryptoThunk2(DiskRelocSymbol sym, uint8_t rd, uint8_t rn) {
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  as_.Addi(as_.a0, Rv64RegisterCache::kStateReg, SimdRegOffset(rd));
  as_.Addi(as_.a1, Rv64RegisterCache::kStateReg, SimdRegOffset(rn));
  EmitLoadHostSymbol(as_.t0, sym);
  as_.Jalr(as_.t0);
}

void LiteTranslator::EmitCryptoThunk3(DiskRelocSymbol sym, uint8_t rd, uint8_t rn, uint8_t rm) {
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  as_.Addi(as_.a0, Rv64RegisterCache::kStateReg, SimdRegOffset(rd));
  as_.Addi(as_.a1, Rv64RegisterCache::kStateReg, SimdRegOffset(rn));
  as_.Addi(as_.a2, Rv64RegisterCache::kStateReg, SimdRegOffset(rm));
  EmitLoadHostSymbol(as_.t0, sym);
  as_.Jalr(as_.t0);
}

void LiteTranslator::EmitCryptoThunkPmull(DiskRelocSymbol sym,
                                          uint8_t rd,
                                          uint8_t rn,
                                          uint8_t rm,
                                          bool q) {
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  as_.Addi(as_.a0, Rv64RegisterCache::kStateReg, SimdRegOffset(rd));
  as_.Addi(as_.a1, Rv64RegisterCache::kStateReg, SimdRegOffset(rn));
  as_.Addi(as_.a2, Rv64RegisterCache::kStateReg, SimdRegOffset(rm));
  as_.Li(as_.a3, static_cast<int64_t>(q ? 1 : 0));
  EmitLoadHostSymbol(as_.t0, sym);
  as_.Jalr(as_.t0);
}

void LiteTranslator::EmitDeferredStubs() {
  for (const auto& fb : deferred_fallbacks_) {
    as_.Bind(fb.slow_label);
    reg_cache_.ResetTemps();
    if (fb.lazy_flag_op != Rv64LazyFlagOp::kNone) {
      EmitMaterializeLazyFlagsForOp(fb.lazy_flag_op);
    }
    reg_cache_.EmitFlushEntries(fb.mapped_entries);
    vreg_cache_.EmitFlushEntries(fb.mapped_ventries);
    freg_cache_.EmitFlushEntries(fb.mapped_fentries);
    EmitLoadGuestAddr(as_.t0, fb.insn_pc);
    as_.Sd(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
    as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
    as_.Sb(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

    as_.Mv(as_.a0, Rv64RegisterCache::kStateReg);
    EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kInterpretSingleInsn);
    as_.Jalr(as_.t0);

    as_.Ld(Rv64RegisterCache::kTpidrReg,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
    as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
    as_.Sb(as_.t0,
           {.base = Rv64RegisterCache::kStateReg,
            .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

    // If InterpretSingleInsn ran with non-default FPCR (e.g. FZ/DN/rounding mode),
    // or if the slowpath explicitly requested region exit (e.g. unordered FCMP
    // where kFlagsFpUnordered has V=1), exit cleanly to `insn_pc + 4`.
    if (fb.exit_after_interpret) {
      EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, fb.insn_pc + 4);
      EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
      as_.Jr(as_.t1);
      continue;
    }
    auto* resume_inline = as_.MakeLabel();
    as_.Lwu(as_.t0,
            {.base = Rv64RegisterCache::kStateReg,
             .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.cached_fpcr))});
    as_.Beqz(as_.t0, *resume_inline);
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, fb.insn_pc + 4);
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
    as_.Bind(resume_inline);

    reg_cache_.EmitReloadEntries(fb.mapped_entries);
    vreg_cache_.EmitReloadEntries(fb.mapped_ventries);
    freg_cache_.EmitReloadEntries(fb.mapped_fentries);
    if (fb.restore_vtype) {
      as_.Vsetivli(as_.zero, fb.vtype_vl, fb.vtype_sew, fb.vtype_lmul);
    }
    if (fb.lazy_flag_op != Rv64LazyFlagOp::kNone) {
      // s9/s10 are callee-saved across InterpretSingleInsn; restore lazy op tag for hot path.
      as_.Li(Rv64RegisterCache::kLazyFlagOpReg, static_cast<int64_t>(fb.lazy_flag_op));
    }
    as_.Jal(as_.zero, *fb.resume_label);
  }

  for (const auto& rec : recovery_stubs_) {
    as_.Bind(rec.label);
    reg_cache_.ResetTemps();
    if (rec.lazy_flag_op != Rv64LazyFlagOp::kNone) {
      auto* skip_lazy = as_.MakeLabel();
      as_.Beqz(Rv64RegisterCache::kLazyFlagOpReg, *skip_lazy);
      EmitMaterializeLazyFlagsForOp(rec.lazy_flag_op);
      as_.Bind(skip_lazy);
    }
    reg_cache_.EmitFlushEntries(rec.mapped_entries);
    vreg_cache_.EmitFlushEntries(rec.mapped_ventries);
    freg_cache_.EmitFlushEntries(rec.mapped_fentries);
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, rec.insn_pc);
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
  }

  for (const auto& se : side_exits_) {
    as_.Bind(se.label);
    reg_cache_.ResetTemps();
    if (se.has_pending_fp_cmp && se.flags_live) {
      EmitMaterializePendingFpCompare(se.pending_fp_cmp);
    } else if (se.has_pending_cmp && se.flags_live) {
      EmitMaterializePendingCompare(se.pending_cmp);
      Rv64LazyFlagOp cmp_op =
          se.pending_cmp.is_sub
              ? (se.pending_cmp.is_64bit ? Rv64LazyFlagOp::kSub64 : Rv64LazyFlagOp::kSub32)
              : (se.pending_cmp.is_64bit ? Rv64LazyFlagOp::kAdd64 : Rv64LazyFlagOp::kAdd32);
      EmitMaterializeLazyFlagsForOp(cmp_op);
    } else if (se.lazy_flag_op != Rv64LazyFlagOp::kNone) {
      if (se.flags_live) {
        EmitMaterializeLazyFlagsForOp(se.lazy_flag_op);
      } else {
        as_.Mv(Rv64RegisterCache::kLazyFlagOpReg, as_.zero);
      }
    }
    reg_cache_.EmitFlushEntries(se.mapped_entries);
    vreg_cache_.EmitFlushEntries(se.mapped_ventries);
    freg_cache_.EmitFlushEntries(se.mapped_fentries);
    if (params_.allow_dispatch) {
      EmitDirectDispatchReloc(se.target_pc, se.check_pending_signals);
    } else {
      EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, se.target_pc);
      EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
    }
  }
}

void LiteTranslator::EmitInterpreterFallback(bool ends_region) {
  fpcr_zero_verified_ = false;
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();

  EmitLoadGuestAddr(as_.t0, pc_);
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
  as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Mv(as_.a0, Rv64RegisterCache::kStateReg);
  EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kInterpretSingleInsn);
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

LiteTranslator::Asm::Label* LiteTranslator::AddDeferredFallback(Asm::Label* resume_label,
                                                                bool exit_after_interpret) {
  auto* slow = as_.MakeLabel();
  auto mapped = reg_cache_.CaptureMappedEntries();
  auto vmapped = vreg_cache_.CaptureMappedEntries();
  auto fmapped = freg_cache_.CaptureMappedEntries();
  size_t dirty_f = 0;
  for (const auto& e : fmapped) {
    if (e.dirty) ++dirty_f;
  }
  size_t dirty_v = 0;
  for (const auto& e : vmapped) {
    if (e.dirty) ++dirty_v;
  }
  // Estimate size of deferred stub conservatively to keep Bcc offsets in +/-4096.
  estimated_epilogue_bytes_ +=
      160 + mapped.size() * 8 + (dirty_v + vmapped.size()) * 8 +
      dirty_f * 12 + fmapped.size() * 4 +
      (lazy_flag_op_ != Rv64LazyFlagOp::kNone ? 144 : 0);
  deferred_fallbacks_.push_back(DeferredFallback{slow,
                                                 resume_label,
                                                 pc_,
                                                 lazy_flag_op_,
                                                 std::move(mapped),
                                                 std::move(vmapped),
                                                 std::move(fmapped),
                                                 vreg_cache_.has_vtype(),
                                                 vreg_cache_.cur_vl(),
                                                 vreg_cache_.cur_sew(),
                                                 vreg_cache_.cur_lmul(),
                                                 exit_after_interpret});
  return slow;
}

LiteTranslator::Asm::Label* LiteTranslator::MakeRecoveryLabel() {
  auto* label = as_.MakeLabel();
  auto mapped = reg_cache_.CaptureMappedEntries();
  auto vmapped = vreg_cache_.CaptureMappedEntries();
  auto fmapped = freg_cache_.CaptureMappedEntries();
  size_t dirty_f = 0;
  for (const auto& e : fmapped) {
    if (e.dirty) ++dirty_f;
  }
  size_t dirty_v = 0;
  for (const auto& e : vmapped) {
    if (e.dirty) ++dirty_v;
  }
  estimated_epilogue_bytes_ +=
      64 + mapped.size() * 4 + dirty_v * 8 + dirty_f * 12 +
      (lazy_flag_op_ != Rv64LazyFlagOp::kNone ? 144 : 0);
  recovery_stubs_.push_back(RecoveryStub{
      label, pc_, lazy_flag_op_, std::move(mapped), std::move(vmapped), std::move(fmapped)});
  return label;
}

LiteTranslator::Asm::Label* LiteTranslator::AddSideExit(GuestAddr target_pc,
                                                        bool check_pending_signals,
                                                        bool flags_live,
                                                        const PendingFpCompare* deferred_fp_cmp,
                                                        const PendingCompare* deferred_cmp) {
  auto* label = as_.MakeLabel();
  auto mapped = reg_cache_.CaptureMappedEntries();
  auto vmapped = vreg_cache_.CaptureMappedEntries();
  auto fmapped = freg_cache_.CaptureMappedEntries();
  size_t dirty_f = 0;
  for (const auto& e : fmapped) {
    if (e.dirty) ++dirty_f;
  }
  size_t dirty_v = 0;
  for (const auto& e : vmapped) {
    if (e.dirty) ++dirty_v;
  }
  const bool has_fp_cmp = (deferred_fp_cmp != nullptr && deferred_fp_cmp->valid);
  const bool has_cmp = (deferred_cmp != nullptr && deferred_cmp->valid);
  estimated_epilogue_bytes_ +=
      96 + mapped.size() * 4 + dirty_v * 8 + dirty_f * 12 +
      (flags_live && (lazy_flag_op_ != Rv64LazyFlagOp::kNone || has_fp_cmp || has_cmp) ? 144 : 0);
  SideExitStub stub;
  stub.label = label;
  stub.target_pc = target_pc;
  stub.check_pending_signals = check_pending_signals;
  stub.flags_live = flags_live;
  stub.lazy_flag_op = lazy_flag_op_;
  if (has_fp_cmp) {
    stub.has_pending_fp_cmp = true;
    stub.pending_fp_cmp = *deferred_fp_cmp;
  }
  if (has_cmp) {
    stub.has_pending_cmp = true;
    stub.pending_cmp = *deferred_cmp;
  }
  stub.mapped_entries = std::move(mapped);
  stub.mapped_ventries = std::move(vmapped);
  stub.mapped_fentries = std::move(fmapped);
  side_exits_.push_back(std::move(stub));
  return label;
}

void LiteTranslator::ExitRegion(GuestAddr target_pc, bool check_pending_signals) {
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(target_pc, check_pending_signals);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, target_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::ExitRegionIndirect(Register target) {
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (params_.allow_dispatch) {
    EmitIndirectDispatchReloc(Rv64RegisterCache::kInsnAddrReg);
  } else {
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

LiteTranslator::Register LiteTranslator::GetReg(uint8_t reg) {
  return reg_cache_.GetForRead(reg);
}

void LiteTranslator::SetReg(uint8_t reg, Register val) {
  if (reg < 31u) {
    if (did_skip_zext32_) {
      non_zext_w32_mask_ |= (1u << reg);
    } else {
      non_zext_w32_mask_ &= ~(1u << reg);
    }
  }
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
  if (!flags_live_) {
    DiscardLazyFlags();
  }
  ExitRegion(target, /*check_pending_signals=*/offset <= 0);
}

void LiteTranslator::BranchLink(int32_t offset) {
  GuestAddr target = pc_ + static_cast<int64_t>(offset);
  if (!flags_live_) {
    DiscardLazyFlags();
  }
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (params_.allow_dispatch && config::kLinkJumpsBetweenRegions) {
    EmitShadowReturnPush(pc_ + 4);
    EmitDirectDispatchReloc(target, /*check_pending_signals=*/offset <= 0);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, target);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

namespace {

struct SimpleDiamondAlu {
  enum class Kind : uint8_t { kAddImm, kSubImm, kAndReg, kOrrReg, kEorReg, kAddReg, kSubReg };
  Kind kind = Kind::kAddImm;
  bool is_64bit = true;
  uint8_t rd = 31;
  uint8_t rn = 31;
  uint8_t rm = 31;
  uint8_t shift_type = 0;  // 0=LSL, 1=LSR, 2=ASR
  uint8_t shift_amount = 0;
  uint32_t imm = 0;
};

bool TryDecodeSimpleDiamondAlu(uint32_t insn, SimpleDiamondAlu* out) {
  const uint8_t rd = static_cast<uint8_t>(insn & 31u);
  const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 31u);
  if (rd == 31u) {
    return false;  // Reject SP/XZR destination.
  }
  const bool is_64bit = ((insn >> 31) & 1u) != 0;

  // ADD/SUB (immediate), S=0: sf | op | 0 | 100010 | sh | imm12 | Rn | Rd.
  if ((insn & 0x3f80'0000u) == 0x1100'0000u) {
    if (rn == 31u) {
      return false;  // Reject SP source.
    }
    const bool is_sub = ((insn >> 30) & 1u) != 0;
    const bool sh = ((insn >> 22) & 1u) != 0;
    uint32_t imm12 = (insn >> 10) & 0xfffu;
    out->kind = is_sub ? SimpleDiamondAlu::Kind::kSubImm : SimpleDiamondAlu::Kind::kAddImm;
    out->is_64bit = is_64bit;
    out->rd = rd;
    out->rn = rn;
    out->rm = 31u;
    out->shift_type = 0;
    out->shift_amount = 0;
    out->imm = sh ? (imm12 << 12) : imm12;
    return true;
  }

  // Logical (shifted register), N=0, S=0: sf | opc | 01010 | shift | 0 | Rm | imm6 | Rn | Rd.
  if ((insn & 0x1fe0'0000u) == 0x0a00'0000u) {
    const uint8_t opc = static_cast<uint8_t>((insn >> 29) & 3u);
    const uint8_t shift_type = static_cast<uint8_t>((insn >> 22) & 3u);
    const uint8_t shift_amount = static_cast<uint8_t>((insn >> 10) & 63u);
    if (opc == 3u || shift_type == 3u || (!is_64bit && shift_amount >= 32u)) {
      return false;
    }
    out->kind = (opc == 0u)   ? SimpleDiamondAlu::Kind::kAndReg
                : (opc == 1u) ? SimpleDiamondAlu::Kind::kOrrReg
                              : SimpleDiamondAlu::Kind::kEorReg;
    out->is_64bit = is_64bit;
    out->rd = rd;
    out->rn = rn;
    out->rm = static_cast<uint8_t>((insn >> 16) & 31u);
    out->shift_type = shift_type;
    out->shift_amount = shift_amount;
    out->imm = 0;
    return true;
  }

  // ADD/SUB (shifted register), S=0: sf | op | 0 | 01011 | shift | 0 | Rm | imm6 | Rn | Rd.
  if ((insn & 0x3f20'0000u) == 0x0b00'0000u) {
    const bool is_sub = ((insn >> 30) & 1u) != 0;
    const uint8_t shift_type = static_cast<uint8_t>((insn >> 22) & 3u);
    const uint8_t shift_amount = static_cast<uint8_t>((insn >> 10) & 63u);
    if (shift_type == 3u || (!is_64bit && shift_amount >= 32u)) {
      return false;
    }
    out->kind = is_sub ? SimpleDiamondAlu::Kind::kSubReg : SimpleDiamondAlu::Kind::kAddReg;
    out->is_64bit = is_64bit;
    out->rd = rd;
    out->rn = rn;
    out->rm = static_cast<uint8_t>((insn >> 16) & 31u);
    out->shift_type = shift_type;
    out->shift_amount = shift_amount;
    out->imm = 0;
    return true;
  }

  return false;
}

int64_t SignExtendImm26(uint32_t raw) {
  return static_cast<int64_t>(static_cast<int32_t>(raw << 6) >> 6);
}

}  // namespace

bool LiteTranslator::TryEmitIfElseDiamond(Condition cond,
                                          GuestAddr taken_pc,
                                          GuestAddr fallthrough_pc,
                                          PendingCompare* fused_cmp) {
  if (!params_.enable_reg_mapping || !params_.enable_trace_merging) {
    return false;
  }
  const GuestAddr page_mask = ~GuestAddr{0xfff};
  const GuestAddr merge_pc = fallthrough_pc + 4;
  if ((taken_pc & page_mask) != (start_pc_ & page_mask) ||
      ((taken_pc + 4) & page_mask) != (start_pc_ & page_mask) ||
      (fallthrough_pc & page_mask) != (start_pc_ & page_mask)) {
    return false;
  }
  if (taken_pc + 8 > params_.end_pc || merge_pc > params_.end_pc) {
    return false;
  }
  // Reject overlapping taken/else/merge instructions.
  if (taken_pc == pc_ || taken_pc == fallthrough_pc || taken_pc + 4 == pc_ ||
      taken_pc + 4 == fallthrough_pc) {
    return false;
  }

  uint32_t taken_insn = 0;
  uint32_t taken_br = 0;
  uint32_t else_insn = 0;
  std::memcpy(&taken_insn, ToHostAddr<const void>(taken_pc), sizeof(taken_insn));
  std::memcpy(&taken_br, ToHostAddr<const void>(taken_pc + 4), sizeof(taken_br));
  std::memcpy(&else_insn, ToHostAddr<const void>(fallthrough_pc), sizeof(else_insn));

  // Verify taken_br is an unconditional direct B targeting merge_pc.
  if ((taken_br & 0xfc00'0000u) != 0x1400'0000u) {
    return false;
  }
  GuestAddr br_target =
      static_cast<GuestAddr>(static_cast<int64_t>(taken_pc + 4) +
                             SignExtendImm26(taken_br & 0x03ff'ffffu) * 4);
  if (br_target != merge_pc) {
    return false;
  }

  SimpleDiamondAlu taken_alu;
  SimpleDiamondAlu else_alu;
  if (!TryDecodeSimpleDiamondAlu(taken_insn, &taken_alu) ||
      !TryDecodeSimpleDiamondAlu(else_insn, &else_alu)) {
    return false;
  }

  // Collect all distinct non-31 guest GPRs touched by either arm (at most 6).
  std::array<uint8_t, 6> regs{};
  std::array<Register, 6> host_regs{as_.zero, as_.zero, as_.zero, as_.zero, as_.zero, as_.zero};
  size_t num_regs = 0;
  auto add_reg = [&](uint8_t r) {
    if (r >= 31u) return;
    for (size_t i = 0; i < num_regs; ++i) {
      if (regs[i] == r) return;
    }
    regs[num_regs++] = r;
  };
  add_reg(taken_alu.rd);
  add_reg(taken_alu.rn);
  add_reg(taken_alu.rm);
  add_reg(else_alu.rd);
  add_reg(else_alu.rn);
  add_reg(else_alu.rm);

  // If flags must survive past the diamond (or compare is CMN rather than CMP),
  // materialize any pending compare first so both arms preserve live lazy NZCV.
  if (fused_cmp->valid && (flags_live_ || !fused_cmp->is_sub)) {
    EmitMaterializePendingCompare(*fused_cmp);
    fused_cmp->valid = false;
  } else if (fused_cmp->valid) {
    bool any_missing = false;
    for (size_t i = 0; i < num_regs; ++i) {
      if (!reg_cache_.IsGuestCached(regs[i])) {
        any_missing = true;
        break;
      }
    }
    if (any_missing) {
      // Preserve fused_cmp operands across GetForRead evictions using t4/t5.
      if (fused_cmp->lhs != as_.zero) {
        as_.Mv(as_.t4, fused_cmp->lhs);
        fused_cmp->lhs = as_.t4;
      }
      if (!fused_cmp->has_imm && fused_cmp->rhs != as_.zero) {
        as_.Mv(as_.t5, fused_cmp->rhs);
        fused_cmp->rhs = as_.t5;
      }
    }
  }

  // Preload all referenced registers BEFORE branching so both arms share the
  // exact same register-cache layout at merge_label.
  for (size_t i = 0; i < num_regs; ++i) {
    host_regs[i] = reg_cache_.GetForRead(regs[i]);
  }
  auto host_for = [&](uint8_t r) -> Register {
    if (r == 31u) return as_.zero;
    for (size_t i = 0; i < num_regs; ++i) {
      if (regs[i] == r) return host_regs[i];
    }
    return as_.zero;
  };

  auto emit_alu = [&](const SimpleDiamondAlu& alu) {
    Register dst = host_for(alu.rd);
    Register rn = host_for(alu.rn);
    if (alu.kind == SimpleDiamondAlu::Kind::kAddImm ||
        alu.kind == SimpleDiamondAlu::Kind::kSubImm) {
      int64_t signed_imm =
          (alu.kind == SimpleDiamondAlu::Kind::kSubImm)
              ? -static_cast<int64_t>(alu.imm)
              : static_cast<int64_t>(alu.imm);
      if (signed_imm >= -2048 && signed_imm <= 2047) {
        if (alu.is_64bit) {
          as_.Addi(dst, rn, static_cast<int32_t>(signed_imm));
        } else {
          as_.Addiw(dst, rn, static_cast<int32_t>(signed_imm));
          EmitZext32(dst, dst);
        }
      } else {
        as_.Li(as_.t0, static_cast<int64_t>(alu.imm));
        if (alu.kind == SimpleDiamondAlu::Kind::kSubImm) {
          if (alu.is_64bit) {
            as_.Sub(dst, rn, as_.t0);
          } else {
            as_.Subw(dst, rn, as_.t0);
            EmitZext32(dst, dst);
          }
        } else {
          if (alu.is_64bit) {
            as_.Add(dst, rn, as_.t0);
          } else {
            as_.Addw(dst, rn, as_.t0);
            EmitZext32(dst, dst);
          }
        }
      }
      return;
    }

    Register rm = host_for(alu.rm);
    if (alu.shift_amount != 0) {
      Register shifted = as_.t0;
      if (alu.is_64bit) {
        if (alu.shift_type == 0u) {
          as_.Slli(shifted, rm, alu.shift_amount);
        } else if (alu.shift_type == 1u) {
          as_.Srli(shifted, rm, alu.shift_amount);
        } else {
          as_.Srai(shifted, rm, alu.shift_amount);
        }
      } else {
        if (alu.shift_type == 0u) {
          as_.Slliw(shifted, rm, alu.shift_amount);
          EmitZext32(shifted, shifted);
        } else if (alu.shift_type == 1u) {
          EmitZext32(shifted, rm);
          as_.Srli(shifted, shifted, alu.shift_amount);
        } else {
          as_.Sraiw(shifted, rm, alu.shift_amount);
          EmitZext32(shifted, shifted);
        }
      }
      rm = shifted;
    }

    switch (alu.kind) {
      case SimpleDiamondAlu::Kind::kAndReg:
        as_.And(dst, rn, rm);
        if (!alu.is_64bit) EmitZext32(dst, dst);
        break;
      case SimpleDiamondAlu::Kind::kOrrReg:
        if (alu.rn == 31u && alu.shift_amount == 0) {
          if (alu.is_64bit) {
            if (dst != rm) as_.Mv(dst, rm);
          } else {
            EmitZext32(dst, rm);
          }
        } else {
          as_.Or(dst, rn, rm);
          if (!alu.is_64bit) EmitZext32(dst, dst);
        }
        break;
      case SimpleDiamondAlu::Kind::kEorReg:
        as_.Xor(dst, rn, rm);
        if (!alu.is_64bit) EmitZext32(dst, dst);
        break;
      case SimpleDiamondAlu::Kind::kAddReg:
        if (alu.is_64bit) {
          as_.Add(dst, rn, rm);
        } else {
          as_.Addw(dst, rn, rm);
          EmitZext32(dst, dst);
        }
        break;
      case SimpleDiamondAlu::Kind::kSubReg:
        if (alu.is_64bit) {
          as_.Sub(dst, rn, rm);
        } else {
          as_.Subw(dst, rn, rm);
          EmitZext32(dst, dst);
        }
        break;
      default:
        break;
    }
  };

  auto* else_label = as_.MakeLabel();
  auto* merge_label = as_.MakeLabel();
  const Condition inv_cond = InvertCondition(cond);
  if (fused_cmp->valid) {
    EmitBranchOnCompare(*fused_cmp, inv_cond, *else_label);
    fused_cmp->valid = false;
  } else if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
    EmitBranchOnLazyCondition(lazy_flag_op_, inv_cond, /*invert=*/false, *else_label);
  } else {
    ScopedTemp cond_val(&reg_cache_);
    EmitEvalCondition(cond_val, inv_cond);
    as_.Bnez(cond_val, *else_label);
  }

  emit_alu(taken_alu);
  as_.Jal(as_.zero, *merge_label);
  as_.Bind(else_label);
  emit_alu(else_alu);
  as_.Bind(merge_label);

  // Both destination registers are already mapped in reg_cache_; mark them dirty
  // and clear zext32 conservatively.
  reg_cache_.AcquireForWrite(taken_alu.rd);
  reg_cache_.AcquireForWrite(else_alu.rd);
  extra_consumed_bytes_ = 4;
  return true;
}

void LiteTranslator::BranchCond(Condition cond, int32_t offset) {
  GuestAddr taken_pc = pc_ + static_cast<int64_t>(offset);
  GuestAddr fallthrough_pc = pc_ + 4;
  PendingCompare fused_cmp = pending_cmp_;
  pending_cmp_.valid = false;
  PendingFpCompare fused_fp_cmp = pending_fp_cmp_;
  pending_fp_cmp_.valid = false;

  if (cond == Condition::kAl || cond == Condition::kNv) {
    if (!flags_live_) {
      DiscardLazyFlags();
    } else if (fused_fp_cmp.valid) {
      EmitMaterializePendingFpCompare(fused_fp_cmp);
    } else if (fused_cmp.valid) {
      EmitMaterializePendingCompare(fused_cmp);
    }
    ExitRegion(taken_pc, /*check_pending_signals=*/offset <= 0);
    return;
  }

  if (fused_fp_cmp.valid && merge_fallthrough_) {
    if (flags_live_) {
      EmitMaterializePendingFpCompare(fused_fp_cmp);
      fused_fp_cmp.valid = false;
    } else {
      // Defer NZCV materialization into the cold side-exit stub so the hot
      // fallthrough path executes only 1 feq/flt + 1 beqz/bnez (strict ABI-safe!).
      auto* taken_label = AddSideExit(
          taken_pc, /*check_pending_signals=*/offset <= 0, side_exit_flags_live_, &fused_fp_cmp);
      EmitBranchOnFpCompare(fused_fp_cmp, cond, *taken_label);
      return;
    }
  } else if (fused_fp_cmp.valid) {
    EmitMaterializePendingFpCompare(fused_fp_cmp);
  }

  if (merge_fallthrough_ &&
      TryEmitIfElseDiamond(cond, taken_pc, fallthrough_pc, &fused_cmp)) {
    return;
  }

  if (merge_fallthrough_) {
    if (fused_cmp.valid && !flags_live_) {
      auto is_temp_reg = [](Register r) {
        return r == Asm::t0 || r == Asm::t1 || r == Asm::t2 || r == Asm::t3 ||
               r == Asm::t4 || r == Asm::t5;
      };
      if (!is_temp_reg(fused_cmp.lhs) && (fused_cmp.has_imm || !is_temp_reg(fused_cmp.rhs))) {
        auto* taken_label = AddSideExit(taken_pc,
                                        /*check_pending_signals=*/offset <= 0,
                                        side_exit_flags_live_,
                                        nullptr,
                                        &fused_cmp);
        EmitBranchOnCompare(fused_cmp, cond, *taken_label);
        return;
      }
    }
    if (fused_cmp.valid && (flags_live_ || side_exit_flags_live_)) {
      EmitMaterializePendingCompare(fused_cmp);
      fused_cmp.valid = false;
    }
    auto* taken_label =
        AddSideExit(taken_pc, /*check_pending_signals=*/offset <= 0, side_exit_flags_live_);
    if (fused_cmp.valid) {
      EmitBranchOnCompare(fused_cmp, cond, *taken_label);
      return;
    }
    if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
      EmitBranchOnLazyCondition(lazy_flag_op_, cond, /*invert=*/false, *taken_label);
    } else {
      ScopedTemp cond_val(&reg_cache_);
      EmitEvalCondition(cond_val, cond);
      as_.Bnez(cond_val, *taken_label);
    }
    return;
  }

  const bool vreg_loop_ok =
      loop_vreg_snapshot_.empty() || vreg_cache_.MatchesLoopEntry(loop_vreg_snapshot_);
  const bool freg_loop_ok =
      loop_freg_snapshot_.empty() || freg_cache_.MatchesLoopEntry(loop_freg_snapshot_);
  const bool is_loop_carried_backedge =
      (taken_pc == start_pc_ && params_.allow_in_region_loops &&
       loop_header_label_ != nullptr && !loop_entry_snapshot_.empty() &&
       reg_cache_.MatchesLoopEntry(loop_entry_snapshot_) && vreg_loop_ok && freg_loop_ok);

  if (fused_cmp.valid &&
      ((!flags_live_) || (is_loop_carried_backedge && loop_kills_flags_before_read_))) {
    // Fast fused CMP/CMN + B.cond: branch directly on cached guest regs without
    // writing s8/s9/s10!
    DiscardLazyFlags();
    auto* taken_label = as_.MakeLabel();
    std::vector<Rv64RegisterCache::SavedEntry> loop_flush_entries;
    std::vector<Rv64VectorCache::SavedVEntry> loop_vflush_entries;
    if (is_loop_carried_backedge) {
      if (loop_vreg_snapshot_.empty()) {
        vreg_cache_.FlushAll();
      } else {
        loop_vflush_entries = vreg_cache_.CaptureMappedEntries();
        vreg_cache_.FlushExtrasOutsideLoopEntry(loop_vreg_snapshot_,
                                                loop_vreg_dead_at_header_mask_);
      }
      if (loop_freg_snapshot_.empty()) {
        freg_cache_.FlushAll();
      } else {
        freg_cache_.FlushExtrasOutsideLoopEntry(loop_freg_snapshot_);
      }
      reg_cache_.FlushExtrasOutsideLoopEntry(loop_entry_snapshot_);
      loop_flush_entries = reg_cache_.CaptureMappedEntries();
    } else {
      reg_cache_.FlushAll();
      vreg_cache_.FlushAll();
      freg_cache_.FlushAll();
    }
    EmitBranchOnCompare(fused_cmp, cond, *taken_label);
    if (is_loop_carried_backedge) {
      reg_cache_.EmitFlushEntries(loop_flush_entries);
      if (loop_vreg_dead_at_header_mask_ != 0) {
        vreg_cache_.EmitFlushEntries(loop_vflush_entries);
      }
    }
    if (params_.allow_dispatch) {
      EmitDirectDispatchReloc(fallthrough_pc, /*check_pending_signals=*/false);
    } else {
      EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
      EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
    }
    as_.Bind(taken_label);
    if (taken_pc == start_pc_ && params_.allow_in_region_loops && loop_header_label_ != nullptr) {
      auto* sig_exit = as_.MakeLabel();
      as_.Lbu(as_.t1,
              {.base = Rv64RegisterCache::kStateReg,
               .disp = static_cast<int32_t>(offsetof(ThreadState, pending_signals_status))});
      as_.Addi(as_.t1, as_.t1, -static_cast<int32_t>(kPendingSignalsPresent));
      as_.Beqz(as_.t1, *sig_exit);
      as_.Jal(as_.zero,
              *(is_loop_carried_backedge ? loop_header_label_ : loop_preload_label_));
      as_.Bind(sig_exit);
      if (is_loop_carried_backedge) {
        reg_cache_.EmitFlushEntries(loop_flush_entries);
        if (loop_vreg_dead_at_header_mask_ != 0) {
          vreg_cache_.EmitFlushEntries(loop_vflush_entries);
        }
      }
      EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
      EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
      as_.Jr(as_.t1);
    } else if (params_.allow_dispatch) {
      EmitDirectDispatchReloc(taken_pc, /*check_pending_signals=*/offset <= 0);
    } else {
      EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
      EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
    }
    reg_cache_.InvalidateAll();
    is_region_end_reached_ = true;
    return;
  }

  if (fused_cmp.valid) {
    EmitMaterializePendingCompare(fused_cmp);
  }

  if (is_loop_carried_backedge) {
    if (loop_vreg_snapshot_.empty()) {
      vreg_cache_.FlushAll();
    } else {
      vreg_cache_.FlushExtrasOutsideLoopEntry(loop_vreg_snapshot_);
    }
    if (loop_freg_snapshot_.empty()) {
      freg_cache_.FlushAll();
    } else {
      freg_cache_.FlushExtrasOutsideLoopEntry(loop_freg_snapshot_);
    }
  }
  auto* taken_label = as_.MakeLabel();
  std::vector<Rv64RegisterCache::SavedEntry> loop_flush_entries;
  const bool defer_lazy_flags_on_loop =
      (is_loop_carried_backedge && loop_kills_flags_before_read_ &&
       lazy_flag_op_ != Rv64LazyFlagOp::kNone);
  Rv64LazyFlagOp deferred_loop_flag_op = Rv64LazyFlagOp::kNone;
  if (lazy_flag_op_ != Rv64LazyFlagOp::kNone) {
    Rv64LazyFlagOp saved_op = lazy_flag_op_;
    if (defer_lazy_flags_on_loop) {
      deferred_loop_flag_op = saved_op;
      reg_cache_.FlushExtrasOutsideLoopEntry(loop_entry_snapshot_);
      loop_flush_entries = reg_cache_.CaptureMappedEntries();
    } else {
      if (flags_live_) {
        MaterializeLazyFlags();
      } else {
        DiscardLazyFlags();
      }
      if (is_loop_carried_backedge) {
        reg_cache_.FlushExtrasOutsideLoopEntry(loop_entry_snapshot_);
        loop_flush_entries = reg_cache_.CaptureMappedEntries();
      } else {
        reg_cache_.FlushAll();
        vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
      }
    }
    // s9/s10 still hold (lazy_lhs, lazy_rhs) untouched by FlushAll/Materialize.
    EmitBranchOnLazyCondition(saved_op, cond, /*invert=*/false, *taken_label);
  } else {
    if (is_loop_carried_backedge) {
      reg_cache_.FlushExtrasOutsideLoopEntry(loop_entry_snapshot_);
      loop_flush_entries = reg_cache_.CaptureMappedEntries();
    } else {
      reg_cache_.FlushAll();
      vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
    }
    ScopedTemp cond_val(&reg_cache_);
    EmitEvalCondition(cond_val, cond);
    as_.Bnez(cond_val, *taken_label);
  }

  if (defer_lazy_flags_on_loop) {
    lazy_flag_op_ = deferred_loop_flag_op;
    if (flags_live_) {
      MaterializeLazyFlags();
    } else {
      DiscardLazyFlags();
    }
  }
  if (is_loop_carried_backedge) {
    reg_cache_.EmitFlushEntries(loop_flush_entries);
  }
  if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(fallthrough_pc, /*check_pending_signals=*/false);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }

  as_.Bind(taken_label);
  if (taken_pc == start_pc_ && params_.allow_in_region_loops && loop_header_label_ != nullptr) {
    // In-region self-loop back-edge: check pending signals, then jump straight
    // to loop_header_label_ without TranslationCache lookup or indirect Jr.
    auto* sig_exit = as_.MakeLabel();
    as_.Lbu(as_.t1,
            {.base = Rv64RegisterCache::kStateReg,
             .disp = static_cast<int32_t>(offsetof(ThreadState, pending_signals_status))});
    as_.Addi(as_.t1, as_.t1, -static_cast<int32_t>(kPendingSignalsPresent));
    as_.Beqz(as_.t1, *sig_exit);
    as_.Jal(as_.zero,
            *(is_loop_carried_backedge ? loop_header_label_ : loop_preload_label_));
    as_.Bind(sig_exit);
    if (defer_lazy_flags_on_loop) {
      lazy_flag_op_ = deferred_loop_flag_op;
      MaterializeLazyFlags();
    }
    if (is_loop_carried_backedge) {
      reg_cache_.EmitFlushEntries(loop_flush_entries);
    }
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
  } else if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(taken_pc, /*check_pending_signals=*/offset <= 0);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  reg_cache_.InvalidateAll();
  is_region_end_reached_ = true;
}

void LiteTranslator::BranchRegister(Register target) {
  if (!flags_live_) {
    DiscardLazyFlags();
  }
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (params_.allow_dispatch && config::kLinkJumpsBetweenRegions) {
    EmitIndirectPicDispatch(pc_);
  } else {
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::BranchLinkRegister(Register target) {
  if (!flags_live_) {
    DiscardLazyFlags();
  }
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (params_.allow_dispatch && config::kLinkJumpsBetweenRegions) {
    EmitShadowReturnPush(pc_ + 4);
    EmitIndirectPicDispatch(pc_);
  } else {
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::Return(Register target) {
  if (!flags_live_) {
    DiscardLazyFlags();
  }
  if (target != Rv64RegisterCache::kInsnAddrReg) {
    as_.Mv(Rv64RegisterCache::kInsnAddrReg, target);
  }
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  if (params_.allow_dispatch && config::kLinkJumpsBetweenRegions) {
    EmitShadowReturnDispatch();
  } else {
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  is_region_end_reached_ = true;
}

void LiteTranslator::CompareAndBranch(bool is_nonzero,
                                      bool is_64bit,
                                      Register src,
                                      int32_t offset) {
  GuestAddr taken_pc = pc_ + static_cast<int64_t>(offset);
  GuestAddr fallthrough_pc = pc_ + 4;

  if (merge_fallthrough_) {
    auto* taken_label =
        AddSideExit(taken_pc, /*check_pending_signals=*/offset <= 0, side_exit_flags_live_);
    Register test_reg = src;
    if (!is_64bit) {
      EmitZext32(Rv64RegisterCache::kScratchReg, src);
      test_reg = Rv64RegisterCache::kScratchReg;
    }
    if (is_nonzero) {
      as_.Bnez(test_reg, *taken_label);
    } else {
      as_.Beqz(test_reg, *taken_label);
    }
    return;
  }

  // Materialize/discard lazy flags before moving tested value into kScratchReg.
  if (flags_live_) {
    MaterializeLazyFlags();
  } else {
    DiscardLazyFlags();
  }
  as_.Mv(Rv64RegisterCache::kScratchReg, src);
  if (!is_64bit) {
    EmitZext32(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg);
  }
  const bool is_loop_carried_backedge =
      (taken_pc == start_pc_ && params_.allow_in_region_loops &&
       loop_header_label_ != nullptr && !loop_entry_snapshot_.empty() &&
       reg_cache_.MatchesLoopEntry(loop_entry_snapshot_));
  std::vector<Rv64RegisterCache::SavedEntry> loop_flush_entries;
  if (is_loop_carried_backedge) {
    vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
    reg_cache_.FlushExtrasOutsideLoopEntry(loop_entry_snapshot_);
    loop_flush_entries = reg_cache_.CaptureMappedEntries();
  } else {
    reg_cache_.FlushAll();
    vreg_cache_.FlushAll();
  freg_cache_.FlushAll();
  }

  auto* taken_label = as_.MakeLabel();
  if (is_nonzero) {
    as_.Bnez(Rv64RegisterCache::kScratchReg, *taken_label);
  } else {
    as_.Beqz(Rv64RegisterCache::kScratchReg, *taken_label);
  }

  if (is_loop_carried_backedge) {
    reg_cache_.EmitFlushEntries(loop_flush_entries);
  }
  if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(fallthrough_pc, /*check_pending_signals=*/false);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }

  as_.Bind(taken_label);
  if (taken_pc == start_pc_ && params_.allow_in_region_loops && loop_header_label_ != nullptr) {
    // In-region self-loop back-edge: check pending signals, then jump straight
    // to loop_header_label_ without TranslationCache lookup or indirect Jr.
    auto* sig_exit = as_.MakeLabel();
    as_.Lbu(as_.t1,
            {.base = Rv64RegisterCache::kStateReg,
             .disp = static_cast<int32_t>(offsetof(ThreadState, pending_signals_status))});
    as_.Addi(as_.t1, as_.t1, -static_cast<int32_t>(kPendingSignalsPresent));
    as_.Beqz(as_.t1, *sig_exit);
    as_.Jal(as_.zero,
            *(is_loop_carried_backedge ? loop_header_label_ : loop_preload_label_));
    as_.Bind(sig_exit);
    if (is_loop_carried_backedge) {
      reg_cache_.EmitFlushEntries(loop_flush_entries);
    }
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
  } else if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(taken_pc, /*check_pending_signals=*/offset <= 0);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }
  reg_cache_.InvalidateAll();
  is_region_end_reached_ = true;
}

void LiteTranslator::TestAndBranch(bool is_nonzero, Register src, uint8_t bit, int32_t offset) {
  GuestAddr taken_pc = pc_ + static_cast<int64_t>(offset);
  GuestAddr fallthrough_pc = pc_ + 4;

  if (merge_fallthrough_) {
    auto* taken_label =
        AddSideExit(taken_pc, /*check_pending_signals=*/offset <= 0, side_exit_flags_live_);
    if (bit == 0) {
      as_.Andi(Rv64RegisterCache::kScratchReg, src, 1);
    } else {
      as_.Srli(Rv64RegisterCache::kScratchReg, src, bit);
      as_.Andi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, 1);
    }
    if (is_nonzero) {
      as_.Bnez(Rv64RegisterCache::kScratchReg, *taken_label);
    } else {
      as_.Beqz(Rv64RegisterCache::kScratchReg, *taken_label);
    }
    return;
  }

  if (flags_live_) {
    MaterializeLazyFlags();
  } else {
    DiscardLazyFlags();
  }
  if (bit == 0) {
    as_.Andi(Rv64RegisterCache::kScratchReg, src, 1);
  } else {
    as_.Srli(Rv64RegisterCache::kScratchReg, src, bit);
    as_.Andi(Rv64RegisterCache::kScratchReg, Rv64RegisterCache::kScratchReg, 1);
  }
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();

  auto* taken_label = as_.MakeLabel();
  if (is_nonzero) {
    as_.Bnez(Rv64RegisterCache::kScratchReg, *taken_label);
  } else {
    as_.Beqz(Rv64RegisterCache::kScratchReg, *taken_label);
  }

  if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(fallthrough_pc, /*check_pending_signals=*/false);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, fallthrough_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
  }

  as_.Bind(taken_label);
  if (taken_pc == start_pc_ && params_.allow_in_region_loops && loop_header_label_ != nullptr) {
    // In-region self-loop back-edge: check pending signals, then jump straight
    // to loop_header_label_ without TranslationCache lookup or indirect Jr.
    auto* sig_exit = as_.MakeLabel();
    as_.Lbu(as_.t1,
            {.base = Rv64RegisterCache::kStateReg,
             .disp = static_cast<int32_t>(offsetof(ThreadState, pending_signals_status))});
    as_.Addi(as_.t1, as_.t1, -static_cast<int32_t>(kPendingSignalsPresent));
    as_.Beqz(as_.t1, *sig_exit);
    as_.Jal(as_.zero, *loop_preload_label_);
    as_.Bind(sig_exit);
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitLoadHostSymbol(as_.t1, DiskRelocSymbol::kEntryExitGeneratedCode);
    as_.Jr(as_.t1);
  } else if (params_.allow_dispatch) {
    EmitDirectDispatchReloc(taken_pc, /*check_pending_signals=*/offset <= 0);
  } else {
    EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, taken_pc);
    EmitExitGeneratedCodeReloc(Rv64RegisterCache::kInsnAddrReg);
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
    MaterializeLazyFlags();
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
    DiscardLazyFlags();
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
  // Exit the translated region via unchained dispatch (EmitIndirectDispatchReloc) so
  // subsequent fetches always re-probe TranslationCache and never remain inside
  // a pre-invalidated trace after self-modifying code.
  EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, pc_ + 4);
  ExitRegionIndirect(Rv64RegisterCache::kInsnAddrReg);
}

void LiteTranslator::IcIvau(uint8_t rt) {
  if (rt == 31) {
    // IC IVAU, XZR is a no-op (matches ARM64 interpreter contract).
    return;
  }
  MaterializeLazyFlags();
  Register addr = GetReg(rt);
  as_.Mv(Rv64RegisterCache::kScratchReg, addr);
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();

  EmitLoadGuestAddr(as_.t0, pc_);
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
  as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  as_.Mv(as_.a0, Rv64RegisterCache::kScratchReg);
  EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kInvalidateGuestCacheLine);
  as_.Jalr(as_.t0);

  as_.Ld(Rv64RegisterCache::kTpidrReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
  as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, pc_ + 4);
  ExitRegionIndirect(Rv64RegisterCache::kInsnAddrReg);
}

void LiteTranslator::IcIallu() {
  MaterializeLazyFlags();
  reg_cache_.FlushAll();
  vreg_cache_.FlushAll();
  freg_cache_.FlushAll();

  EmitLoadGuestAddr(as_.t0, pc_);
  as_.Sd(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, cpu.insn_addr))});
  as_.Li(as_.t0, static_cast<int64_t>(kOutsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  EmitLoadHostSymbol(as_.t0, DiskRelocSymbol::kInvalidateAllGuestCode);
  as_.Jalr(as_.t0);

  as_.Ld(Rv64RegisterCache::kTpidrReg,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, tls))});
  as_.Li(as_.t0, static_cast<int64_t>(kInsideGeneratedCode));
  as_.Sb(as_.t0,
         {.base = Rv64RegisterCache::kStateReg,
          .disp = static_cast<int32_t>(offsetof(ThreadState, residence))});

  EmitLoadGuestAddr(Rv64RegisterCache::kInsnAddrReg, pc_ + 4);
  ExitRegionIndirect(Rv64RegisterCache::kInsnAddrReg);
}

void LiteTranslator::Undefined() {
  EmitInterpreterFallback(/*ends_region=*/true);
}

// Rare / extension fallbacks (MTE, FCMA, BF16, DotProd, I8MM, SHA3/SHA512/SM3/SM4).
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

}  // namespace berberis
