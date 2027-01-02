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

#include "berberis/lite_translator/lite_translate_region.h"

#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/config_globals.h"
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "lite_translator/arm64_to_riscv64/lite_translator.h"
#include "lite_translator/arm64_to_riscv64/stack_frame_fsm.h"

namespace berberis {

namespace {

// Fast backward NZCV liveness pass over AArch64 blocks and bounded fallthrough/
// branch traces. Prunes dead flag updates on ADDS, SUBS, ANDS, BICS, CMP, CMN,
// and TST while defaulting to strict ABI/signal safety at unlinked exits.
enum class FlagBehavior : uint8_t {
  kNone,        // Neither reads nor writes NZCV.
  kWriteAll,    // Unconditionally overwrites all 4 NZCV bits.
  kRead,        // Reads NZCV (may also write NZCV, e.g. ADC/SBC/CCMP/FCCMP/CSEL/MRS NZCV).
  kBranchCond,  // B.cond: reads NZCV (when cond < 14) and terminates block.
  kExitAbi,     // BL / BLR / RET: terminates block; NZCV is caller-saved under AAPCS64.
  kExitBranch,  // B / CBZ / CBNZ / TBZ / TBNZ: terminates block without reading NZCV.
  kExitOpaque,  // BR / SVC / BRK / ISB / unknown barrier: always assume live.
};

bool IsTerminator(FlagBehavior b) {
  return b == FlagBehavior::kBranchCond || b == FlagBehavior::kExitAbi ||
         b == FlagBehavior::kExitBranch || b == FlagBehavior::kExitOpaque;
}

FlagBehavior ClassifyInsnFlags(uint32_t insn) {
  uint32_t op0 = (insn >> 25) & 0xf;

  // Branches, Exception Generating and System instructions: op0 == 101x.
  if ((op0 & 0xe) == 0xa) {
    // B.cond: 01010100 imm19 0 cond
    if ((insn & 0xff00'0010u) == 0x5400'0000u) {
      uint8_t cond = static_cast<uint8_t>(insn & 0xfu);
      return (cond >= 14u) ? FlagBehavior::kExitBranch : FlagBehavior::kBranchCond;
    }
    // Unconditional branch B (000101 imm26) / BL (100101 imm26).
    if ((insn & 0xfc00'0000u) == 0x1400'0000u) {
      return FlagBehavior::kExitBranch;
    }
    if ((insn & 0xfc00'0000u) == 0x9400'0000u) {
      return FlagBehavior::kExitAbi;
    }
    // CBZ / CBNZ: x011010x ...
    if ((insn & 0x7e00'0000u) == 0x3400'0000u) {
      return FlagBehavior::kExitBranch;
    }
    // TBZ / TBNZ: x011011x ...
    if ((insn & 0x7e00'0000u) == 0x3600'0000u) {
      return FlagBehavior::kExitBranch;
    }
    // BLR (11010110 00111111 000000 Rn 00000) / RET (11010110 01011111 000000 Rn 00000).
    if ((insn & 0xffff'fc1fu) == 0xd63f'0000u || (insn & 0xffff'fc1fu) == 0xd65f'0000u) {
      return FlagBehavior::kExitAbi;
    }
    // NOP / IC IVAU XZR / DMB / DSB hints.
    if (insn == 0xd503'201fu || insn == 0xd50b'753fu) {
      return FlagBehavior::kNone;
    }
    if ((insn & 0xffff'f0ffu) == 0xd503'30bfu ||  // DMB
        (insn & 0xffff'f0ffu) == 0xd503'309fu) {  // DSB
      return FlagBehavior::kNone;
    }
    if ((insn & 0xffff'f0ffu) == 0xd503'30dfu) {  // ISB (unchained region exit)
      return FlagBehavior::kExitOpaque;
    }
    // MRS/MSR TPIDR_EL0: does not touch NZCV.
    if ((insn & 0xffff'ffe0u) == 0xd53b'd040u || (insn & 0xffff'ffe0u) == 0xd51b'd040u) {
      return FlagBehavior::kNone;
    }
    // MRS Xt, NZCV / MSR NZCV, Xt.
    if ((insn & 0xffff'ffe0u) == 0xd53b'4200u) {
      return FlagBehavior::kRead;
    }
    if ((insn & 0xffff'ffe0u) == 0xd51b'4200u) {
      return FlagBehavior::kWriteAll;
    }
    // All other branches/system insns (BR, SVC, BRK, IC, etc.).
    return FlagBehavior::kExitOpaque;
  }

  // Data Processing -- Immediate: op0 == 100x.
  if ((op0 & 0xe) == 0x8) {
    uint32_t op = (insn >> 23) & 0x7;
    if (op == 0b010) {
      // ADD/ADDS/SUB/SUBS/CMP/CMN (immediate): bit 29 is S.
      return ((insn >> 29) & 1u) ? FlagBehavior::kWriteAll : FlagBehavior::kNone;
    }
    if (op == 0b100) {
      // Logical (immediate): opc = bits[30:29]; 11 == ANDS/TST.
      return (((insn >> 29) & 0x3u) == 0x3u) ? FlagBehavior::kWriteAll : FlagBehavior::kNone;
    }
    if (op == 0b000 || op == 0b001 || op == 0b101 || op == 0b110 || op == 0b111) {
      // ADR/ADRP, MOVZ/MOVN/MOVK, Bitfield, Extract.
      return FlagBehavior::kNone;
    }
    return FlagBehavior::kExitOpaque;
  }

  // Data Processing -- Register: op0 == x101.
  if ((op0 & 0x7) == 0x5) {
    // Logical (shifted register): bit28=0, bit24=0.
    if ((insn & 0x1f00'0000u) == 0x0a00'0000u) {
      return (((insn >> 29) & 0x3u) == 0x3u) ? FlagBehavior::kWriteAll : FlagBehavior::kNone;
    }
    // Add/Sub (shifted or extended register): bit28=0, bit24=1.
    if ((insn & 0x1f00'0000u) == 0x0b00'0000u) {
      return ((insn >> 29) & 1u) ? FlagBehavior::kWriteAll : FlagBehavior::kNone;
    }
    // Add/Sub (with carry): ADC/ADCS/SBC/SBCS read C.
    if ((insn & 0x1fe0'fc00u) == 0x1a00'0000u) {
      return FlagBehavior::kRead;
    }
    // Conditional compare (CCMP/CCMN): reads & writes NZCV.
    if ((insn & 0x1fe0'0400u) == 0x1a40'0000u) {
      return FlagBehavior::kRead;
    }
    // Conditional select (CSEL/CSINC/CSINV/CSNEG): reads NZCV.
    if ((insn & 0x1fe0'0000u) == 0x1a80'0000u) {
      return FlagBehavior::kRead;
    }
    // Data-processing 1-source / 2-source / 3-source (MUL/MADD/DIV/CLZ/RBIT/REV/etc.).
    if ((insn & 0x1fe0'0000u) == 0x1ac0'0000u || (insn & 0x1f00'0000u) == 0x1b00'0000u) {
      return FlagBehavior::kNone;
    }
    return FlagBehavior::kExitOpaque;
  }

  // Loads and Stores: op0 == x1x0.
  if ((op0 & 0x5) == 0x4) {
    return FlagBehavior::kNone;
  }

  // Data Processing -- Scalar Floating-Point and Advanced SIMD: op0 == x111.
  if ((op0 & 0x7) == 0x7) {
    // FCMP / FCMPE: overwrites all 4 NZCV bits.
    if ((insn & 0x5f20'fc00u) == 0x1e20'2000u) {
      return FlagBehavior::kWriteAll;
    }
    // FCCMP / FCCMPE: reads & writes NZCV.
    if ((insn & 0x5f20'0c00u) == 0x1e20'0400u) {
      return FlagBehavior::kRead;
    }
    // FCSEL: reads NZCV.
    if ((insn & 0x5f20'0c00u) == 0x1e20'0c00u) {
      return FlagBehavior::kRead;
    }
    // FJCVTZS: writes Z, clears N/C/V.
    if ((insn & 0xffff'fc00u) == 0x1e7e'0000u) {
      return FlagBehavior::kWriteAll;
    }
    return FlagBehavior::kRead;
  }

  // Conservative default: assume live NZCV is required.
  return FlagBehavior::kRead;
}

bool SameGuestPage(GuestAddr a, GuestAddr b) {
  return (a & ~GuestAddr{0xfff}) == (b & ~GuestAddr{0xfff});
}

// Bounded lookahead along a straight-line successor path (same 4KB page, within
// [min_pc, end_pc)) used only when aggressive cross-exit dead-flag elision is enabled.
// Returns true iff every instruction along the path unconditionally kills NZCV
// (via kWriteAll or AAPCS64 kExitAbi) before any flag read or opaque exit.
bool PathKillsFlagsBeforeRead(GuestAddr pc, GuestAddr origin_pc, GuestAddr end_pc) {
  constexpr uint32_t kMaxLookaheadInsns = 8;
  for (uint32_t step = 0; step < kMaxLookaheadInsns; ++step) {
    GuestAddr cur = pc + static_cast<GuestAddr>(step) * 4;
    if (cur >= end_pc || !SameGuestPage(cur, origin_pc)) {
      return false;
    }
    uint32_t insn = 0;
    std::memcpy(&insn, ToHostAddr<const void>(cur), sizeof(insn));
    FlagBehavior b = ClassifyInsnFlags(insn);
    switch (b) {
      case FlagBehavior::kNone:
        continue;
      case FlagBehavior::kWriteAll:
      case FlagBehavior::kExitAbi:
        return true;
      case FlagBehavior::kRead:
      case FlagBehavior::kBranchCond:
      case FlagBehavior::kExitBranch:
      case FlagBehavior::kExitOpaque:
        return false;
    }
  }
  return false;
}

int64_t SignExtendOffset(uint32_t raw, uint8_t bits) {
  uint32_t shift = 32u - bits;
  return static_cast<int64_t>(static_cast<int32_t>(raw << shift) >> shift);
}

bool ComputeExitFlagsLive(GuestAddr last_pc,
                          uint32_t last_insn,
                          FlagBehavior last_behavior,
                          GuestAddr end_pc,
                          bool aggressive) {
  if (!aggressive) {
    // Strict default: always preserve architectural NZCV at region exits.
    return true;
  }
  if (last_behavior == FlagBehavior::kExitAbi) {
    // Under AAPCS64, NZCV is caller-saved across BL / BLR / RET.
    return false;
  }
  if (last_behavior == FlagBehavior::kExitOpaque) {
    return true;
  }
  if (!IsTerminator(last_behavior)) {
    // Region hit max instruction count; inspect fallthrough trace.
    return !PathKillsFlagsBeforeRead(last_pc + 4, last_pc, end_pc);
  }
  // Unconditional direct B: 000101 imm26.
  if ((last_insn & 0xfc00'0000u) == 0x1400'0000u) {
    int64_t off = SignExtendOffset(last_insn & 0x03ff'ffffu, 26) * 4;
    GuestAddr target = static_cast<GuestAddr>(static_cast<int64_t>(last_pc) + off);
    return !PathKillsFlagsBeforeRead(target, last_pc, end_pc);
  }
  // Conditional branch B.cond / CBZ / CBNZ (imm19) or TBZ / TBNZ (imm14).
  GuestAddr fallthrough = last_pc + 4;
  GuestAddr target = 0;
  if ((last_insn & 0xff00'0010u) == 0x5400'0000u ||
      (last_insn & 0x7e00'0000u) == 0x3400'0000u) {
    int64_t off = SignExtendOffset((last_insn >> 5) & 0x7ffffu, 19) * 4;
    target = static_cast<GuestAddr>(static_cast<int64_t>(last_pc) + off);
  } else if ((last_insn & 0x7e00'0000u) == 0x3600'0000u) {
    int64_t off = SignExtendOffset((last_insn >> 5) & 0x3fffu, 14) * 4;
    target = static_cast<GuestAddr>(static_cast<int64_t>(last_pc) + off);
  } else {
    return true;
  }
  // Both taken and fallthrough paths must kill flags before reading them.
  return !(PathKillsFlagsBeforeRead(fallthrough, last_pc, end_pc) &&
           PathKillsFlagsBeforeRead(target, last_pc, end_pc));
}

bool ResolveAggressiveFlagElision(FlagLivenessMode mode) {
  switch (mode) {
    case FlagLivenessMode::kStrict:
      return false;
    case FlagLivenessMode::kAggressive:
      return true;
    case FlagLivenessMode::kDefault:
      return IsAggressiveFlagElisionEnabled();
  }
  return false;
}

bool TryDecodeUncondDirectBranchTarget(GuestAddr pc, uint32_t insn, GuestAddr* out_target) {
  // Unconditional direct B: 000101 imm26.
  if ((insn & 0xfc00'0000u) == 0x1400'0000u) {
    int64_t off = SignExtendOffset(insn & 0x03ff'ffffu, 26) * 4;
    *out_target = static_cast<GuestAddr>(static_cast<int64_t>(pc) + off);
    return true;
  }
  // Unconditional B.al / B.nv: 01010100 imm19 0 111x.
  if ((insn & 0xff00'0010u) == 0x5400'0000u && (insn & 0xfu) >= 14u) {
    int64_t off = SignExtendOffset((insn >> 5) & 0x7ffffu, 19) * 4;
    *out_target = static_cast<GuestAddr>(static_cast<int64_t>(pc) + off);
    return true;
  }
  return false;
}

bool TryDecodeCondBranchTarget(GuestAddr pc, uint32_t insn, GuestAddr* out_target) {
  // B.cond (cond < 14) or CBZ/CBNZ (imm19).
  if (((insn & 0xff00'0010u) == 0x5400'0000u && (insn & 0xfu) < 14u) ||
      (insn & 0x7e00'0000u) == 0x3400'0000u) {
    int64_t off = SignExtendOffset((insn >> 5) & 0x7ffffu, 19) * 4;
    *out_target = static_cast<GuestAddr>(static_cast<int64_t>(pc) + off);
    return true;
  }
  // TBZ/TBNZ (imm14).
  if ((insn & 0x7e00'0000u) == 0x3600'0000u) {
    int64_t off = SignExtendOffset((insn >> 5) & 0x3fffu, 14) * 4;
    *out_target = static_cast<GuestAddr>(static_cast<int64_t>(pc) + off);
    return true;
  }
  return false;
}

bool ComputeTakenBranchFlagsLive(GuestAddr pc,
                                 uint32_t insn,
                                 GuestAddr end_pc,
                                 bool aggressive) {
  if (!aggressive) {
    return true;
  }
  GuestAddr target = 0;
  if (!TryDecodeCondBranchTarget(pc, insn, &target)) {
    return true;
  }
  return !PathKillsFlagsBeforeRead(target, pc, end_pc);
}

struct TraceStep {
  GuestAddr pc = 0;
  uint32_t insn = 0;
  FlagBehavior behavior = FlagBehavior::kNone;
  bool merge_fallthrough = false;
  bool merged_uncond_branch = false;
  bool flags_live_after = true;
  bool side_exit_flags_live = true;
  bool skip_zext32 = false;
};

// Discovers a multi-block ("BigBlock") trace starting at `start_pc`, merging
// conditional branch fallthroughs and strictly-forward same-page unconditional
// direct branches (`B`) up to `max_insns`, and computes exact backward NZCV
// liveness across all merged blocks and side-exits.
std::vector<TraceStep> DiscoverTraceAndFlagLiveness(GuestAddr start_pc,
                                                    const LiteTranslateParams& params,
                                                    uint32_t max_insns,
                                                    bool aggressive) {
  constexpr uint32_t kMaxBigBlockSpanBytes = 2048;
  std::vector<TraceStep> steps;
  steps.reserve(max_insns);

  GuestAddr cur_pc = start_pc;
  while (steps.size() < max_insns && cur_pc < params.end_pc) {
    uint32_t insn = 0;
    std::memcpy(&insn, ToHostAddr<const void>(cur_pc), sizeof(insn));
    FlagBehavior b = ClassifyInsnFlags(insn);

    GuestAddr uncond_target = 0;
    if (params.enable_trace_merging &&
        TryDecodeUncondDirectBranchTarget(cur_pc, insn, &uncond_target) &&
        uncond_target > cur_pc && SameGuestPage(uncond_target, start_pc) &&
        uncond_target < params.end_pc &&
        (uncond_target + 4 - start_pc) <= kMaxBigBlockSpanBytes &&
        steps.size() + 1 < max_insns) {
      steps.push_back(TraceStep{
          cur_pc,
          insn,
          FlagBehavior::kNone,
          /*merge_fallthrough=*/false,
          /*merged_uncond_branch=*/true,
          /*flags_live_after=*/true,
          /*side_exit_flags_live=*/true,
      });
      cur_pc = uncond_target;
      continue;
    }

    GuestAddr cond_target = 0;
    if (params.enable_trace_merging &&
        TryDecodeCondBranchTarget(cur_pc, insn, &cond_target) &&
        !(params.allow_in_region_loops && cond_target == start_pc)) {
      GuestAddr fallthrough = cur_pc + 4;
      if (SameGuestPage(fallthrough, start_pc) && fallthrough < params.end_pc &&
          (fallthrough + 4 - start_pc) <= kMaxBigBlockSpanBytes &&
          steps.size() + 1 < max_insns) {
        steps.push_back(TraceStep{
            cur_pc,
            insn,
            b,
            /*merge_fallthrough=*/true,
            /*merged_uncond_branch=*/false,
            /*flags_live_after=*/true,
            /*side_exit_flags_live=*/true,
        });
        cur_pc = fallthrough;
        continue;
      }
    }

    steps.push_back(TraceStep{
        cur_pc,
        insn,
        b,
        /*merge_fallthrough=*/false,
        /*merged_uncond_branch=*/false,
        /*flags_live_after=*/true,
        /*side_exit_flags_live=*/true,
    });
    if (IsTerminator(b)) {
      break;
    }

    GuestAddr next_pc = cur_pc + 4;
    if (!SameGuestPage(next_pc, start_pc) || (next_pc - start_pc) >= kMaxBigBlockSpanBytes) {
      break;
    }
    cur_pc = next_pc;
  }

  if (steps.empty()) {
    return steps;
  }

  const TraceStep& last = steps.back();
  bool live = ComputeExitFlagsLive(last.pc, last.insn, last.behavior, params.end_pc, aggressive);
  for (size_t i = steps.size(); i-- > 0;) {
    TraceStep& step = steps[i];
    if (step.merge_fallthrough) {
      bool taken_live = ComputeTakenBranchFlagsLive(step.pc, step.insn, params.end_pc, aggressive);
      step.side_exit_flags_live = taken_live;
      step.flags_live_after = live;
      if (step.behavior == FlagBehavior::kBranchCond) {
        live = true;
      } else {
        live = live || taken_live;
      }
      continue;
    }
    if (step.merged_uncond_branch) {
      step.flags_live_after = live;
      continue;
    }

    step.flags_live_after = live;
    switch (step.behavior) {
      case FlagBehavior::kNone:
      case FlagBehavior::kExitAbi:
      case FlagBehavior::kExitBranch:
        break;
      case FlagBehavior::kWriteAll:
        // Previous flag writers before this instruction are dead.
        live = false;
        break;
      case FlagBehavior::kRead:
      case FlagBehavior::kBranchCond:
      case FlagBehavior::kExitOpaque:
        live = true;
        break;
    }
  }

  // Backward W32 dead-upper-32-bits liveness pass: bit r in `w32_dead_hi_mask`
  // is 1 iff register r's upper 32 bits [63:32] are guaranteed NEVER observed
  // before r is unconditionally overwritten (within the same trace, prior to any
  // branch/exit/64-bit-read). Only then can a 32-bit ADD/SUB/ROR/AND/ORR/EOR
  // skip the trailing `add.uw` zero-extension safely.
  uint32_t w32_dead_hi_mask = 0;
  for (size_t i = steps.size(); i-- > 0;) {
    TraceStep& step = steps[i];
    if (step.merge_fallthrough || step.merged_uncond_branch || IsTerminator(step.behavior)) {
      w32_dead_hi_mask = 0;
      continue;
    }
    uint32_t insn = step.insn;
    uint32_t rd = insn & 31u;
    uint32_t rn = (insn >> 5) & 31u;
    uint32_t rm = (insn >> 16) & 31u;
    // 32-bit ADD/SUB (shifted reg, S=0, shift=0): 0b00001011 000 rm 000000 rn rd (bit 30 = op)
    if ((insn & 0xbf20'fc00u) == 0x0b00'0000u && rd < 31u) {
      step.skip_zext32 = ((w32_dead_hi_mask & (1u << rd)) != 0);
      // This instruction unconditionally overwrites rd and only reads rn/rm[31:0]:
      // old rd[63:32] is dead before this insn, and rn/rm keep their existing dead-hi status.
      w32_dead_hi_mask |= (1u << rd);
      continue;
    }
    // 32-bit Logical (shifted reg, opc!=3, N=0, shift=0):
    if ((insn & 0x9fe0'fc00u) == 0x0a00'0000u && ((insn >> 29) & 3u) != 3u && rd < 31u) {
      step.skip_zext32 = ((w32_dead_hi_mask & (1u << rd)) != 0);
      w32_dead_hi_mask |= (1u << rd);
      continue;
    }
    // 32-bit ROR (EXTR sf=0, Rn == Rm, 0 < imm6 < 32):
    uint32_t lsb = (insn >> 10) & 63u;
    if ((insn & 0xffc0'0000u) == 0x1380'0000u && rn == rm && lsb != 0 && lsb < 32u && rd < 31u) {
      step.skip_zext32 = ((w32_dead_hi_mask & (1u << rd)) != 0);
      w32_dead_hi_mask |= (1u << rd);
      continue;
    }
    w32_dead_hi_mask = 0;
  }
  return steps;
}

}  // namespace

std::tuple<bool, GuestAddr> TryLiteTranslateRegion(GuestAddr start_pc,
                                                   MachineCode* machine_code,
                                                   LiteTranslateParams params) {
  const uint32_t max_insns =
      params.max_trace_insns > 0 ? params.max_trace_insns : GetBigBlockMaxInsns();
  const bool aggressive_flag_elision = ResolveAggressiveFlagElision(params.flag_liveness_mode);
  std::vector<TraceStep> steps =
      DiscoverTraceAndFlagLiveness(start_pc, params, max_insns, aggressive_flag_elision);

  // Hybrid Ssdtso / intra-trace Stack-Frame FSM pass for memory ordering tags.
  std::vector<uint32_t> trace_insns;
  trace_insns.reserve(steps.size());
  for (const auto& s : steps) {
    trace_insns.push_back(s.insn);
  }
  const bool use_hardware_tso = TryEnableThreadDynamicTso();
  const StackFrameFsmResult fsm_result = AnalyzeTraceStackFrameFsm(trace_insns, use_hardware_tso);

  LiteTranslator translator(machine_code, start_pc, params);
  SemanticsPlayer<LiteTranslator> player(&translator);
  Decoder<SemanticsPlayer<LiteTranslator>> decoder(&player);

  // If the region ends with an in-region self-loop back-edge to start_pc,
  // collect a conservative mask of loop-carried guest GPRs (x0..x30) to
  // preload once before loop_header_label_ so the back-edge skips FlushAll().
  uint32_t loop_preload_gpr_mask = 0;
  if (params.allow_in_region_loops && params.enable_reg_mapping && !steps.empty() &&
      steps.size() <= 48) {
    GuestAddr back_target = 0;
    if (TryDecodeCondBranchTarget(steps.back().pc, steps.back().insn, &back_target) &&
        back_target == start_pc) {
      uint32_t mask = 0;
      auto add_reg = [&](uint32_t r) {
        if (r < 31) {
          mask |= (1u << r);
        }
      };
      for (const auto& s : steps) {
        uint32_t insn = s.insn;
        uint32_t op0 = (insn >> 25) & 0xfu;
        if ((op0 & 0xeu) == 0x8u) {
          // Data processing (immediate): Rd=[4:0], Rn=[9:5].
          add_reg(insn & 31u);
          add_reg((insn >> 5) & 31u);
        } else if (op0 == 0x5u || op0 == 0xdu) {
          // Data processing (register): Rd=[4:0], Rn=[9:5], Rm=[20:16], Ra=[14:10].
          add_reg(insn & 31u);
          add_reg((insn >> 5) & 31u);
          add_reg((insn >> 16) & 31u);
          if ((insn & 0x1f00'0000u) == 0x1b00'0000u) {
            add_reg((insn >> 10) & 31u);  // MADD/MSUB Ra
          }
        } else if ((op0 & 0x5u) == 0x4u) {
          // Loads and stores: Rn=[9:5], plus Rt=[4:0] for non-SIMD (bit26=0),
          // Rm=[20:16] for register-offset loads/stores, and Rt2=[14:10] for LDP/STP.
          add_reg((insn >> 5) & 31u);
          if (((insn >> 26) & 1u) == 0) {
            add_reg(insn & 31u);
            if ((insn & 0x3a00'0000u) == 0x2800'0000u) {
              add_reg((insn >> 10) & 31u);  // LDP/STP Rt2
            }
          }
          if ((insn & 0x3b20'0c00u) == 0x3820'0800u) {
            add_reg((insn >> 16) & 31u);  // [Rn, Rm, extend/shift]
          }
        } else if ((insn & 0x7e00'0000u) == 0x3400'0000u ||
                   (insn & 0x7e00'0000u) == 0x3600'0000u) {
          // CBZ/CBNZ/TBZ/TBNZ: Rt=[4:0].
          add_reg(insn & 31u);
        }
      }
      if (mask != 0 &&
          static_cast<size_t>(__builtin_popcount(mask)) <= Rv64RegisterCache::kBaseCacheRegs) {
        loop_preload_gpr_mask = mask;
      }
    }
  }
  const bool loop_kills_flags_before_read =
      (loop_preload_gpr_mask != 0 && !steps.empty() &&
       PathKillsFlagsBeforeRead(start_pc, steps.back().pc, params.end_pc));

  // Collect strictly read-only loop-invariant vector and scalar FP registers so
  // they are preloaded once before loop_header_label_ and stay clean across the
  // back-edge (zero reloads per iteration, zero stores on exit).
  // Soundness rule: ANY unrecognized SIMD/FP instruction aborts preloading so we
  // can never misclassify a modified register as read-only or dead-at-header.
  uint32_t loop_preload_vreg_mask = 0;
  uint32_t loop_preload_freg_s_mask = 0;
  uint32_t loop_preload_freg_d_mask = 0;
  uint32_t loop_vreg_dead_at_header_mask = 0;
  if (loop_preload_gpr_mask != 0) {
    uint32_t v_read = 0;
    uint32_t v_written = 0;
    uint32_t v_dead_before_read = 0;
    uint32_t f_s_read = 0;
    uint32_t f_d_read = 0;
    uint32_t f_written = 0;
    bool simd_scan_ok = true;
    bool seen_side_exit = false;
    for (const auto& s : steps) {
      if (s.merge_fallthrough) {
        seen_side_exit = true;
      }
      uint32_t insn = s.insn;
      uint32_t op0 = (insn >> 25) & 0xfu;
      const bool is_simd_or_fp = ((op0 & 0x7u) == 0x7u) ||
                                 (((op0 & 0x5u) == 0x4u) && (((insn >> 26) & 1u) == 1u));
      if (!is_simd_or_fp) {
        continue;
      }
      uint32_t rd = insn & 31u;
      uint32_t rn = (insn >> 5) & 31u;
      uint32_t rm = (insn >> 16) & 31u;
      uint32_t ra = (insn >> 10) & 31u;
      // 1. AdvSimd vector by indexed element (Q=1: fmul/fmla/fmls v.4s/2d):
      if ((insn & 0xbf00'0400u) == 0x0f00'0000u && ((insn >> 30) & 1u) == 1u) {
        v_read |= (1u << rn) | (1u << rd);  // conservative rd read covers fmla/fmls
        v_written |= (1u << rd) | (1u << rm);
        f_written |= (1u << rd) | (1u << rm);
      // 2. AdvSimd three same (Q=1):
      } else if ((insn & 0xdf20'0400u) == 0x4e20'0400u) {
        v_read |= (1u << rn) | (1u << rm) | (1u << rd);  // conservative rd read covers fmla/mla/bsl
        v_written |= (1u << rd);
        f_written |= (1u << rd);
      // 3. SIMD/FP single-register load/store (imm, unscaled, pre/post, reg-offset; excludes LDP/STP):
      } else if ((insn & 0x3e00'0000u) == 0x3c00'0000u) {
        uint32_t size = (insn >> 30) & 3u;
        uint32_t opc = (insn >> 22) & 3u;
        bool is_load = (opc == 1u) || (opc == 3u);
        if (is_load) {
          if (!seen_side_exit && ((v_read | f_s_read | f_d_read) & (1u << rd)) == 0) {
            v_dead_before_read |= (1u << rd);
          }
          v_written |= (1u << rd);
          f_written |= (1u << rd);
        } else {
          v_read |= (1u << rd);
          if (size == 2u && opc == 0u) {
            f_s_read |= (1u << rd);
          } else if (size == 3u && opc == 0u) {
            f_d_read |= (1u << rd);
          } else {
            f_written |= (1u << rd);
          }
        }
      // 4. FCMP / FCMPE (ftype = 00 S or 01 D):
      } else if ((insn & 0x5f20'fc00u) == 0x1e20'2000u) {
        uint32_t ftype = (insn >> 22) & 3u;
        bool with_zero = ((insn >> 3) & 1u) != 0;
        if (ftype == 0u) {
          f_s_read |= (1u << rn) | (with_zero ? 0u : (1u << rm));
          v_written |= (1u << rn) | (with_zero ? 0u : (1u << rm));
        } else if (ftype == 1u) {
          f_d_read |= (1u << rn) | (with_zero ? 0u : (1u << rm));
          v_written |= (1u << rn) | (with_zero ? 0u : (1u << rm));
        } else {
          simd_scan_ok = false;
          break;
        }
      // 5. Scalar FP 2-source (0x1e20'0800) or 3-source FMA (0x1f00'0000), S/D only:
      } else if ((insn & 0x5f20'0c00u) == 0x1e20'0800u ||
                 (insn & 0x5f00'0000u) == 0x1f00'0000u) {
        uint32_t ftype = (insn >> 22) & 3u;
        const bool is_fma = (insn & 0x1f00'0000u) == 0x1f00'0000u;
        if (ftype == 0u) {
          f_s_read |= (1u << rn) | (1u << rm) | (is_fma ? (1u << ra) : 0u);
          f_written |= (1u << rd);
          v_written |= (1u << rd) | (1u << rn) | (1u << rm) | (is_fma ? (1u << ra) : 0u);
        } else if (ftype == 1u) {
          f_d_read |= (1u << rn) | (1u << rm) | (is_fma ? (1u << ra) : 0u);
          f_written |= (1u << rd);
          v_written |= (1u << rd) | (1u << rn) | (1u << rm) | (is_fma ? (1u << ra) : 0u);
        } else {
          simd_scan_ok = false;
          break;
        }
      } else {
        // Unrecognized SIMD/FP instruction: bail out conservatively.
        simd_scan_ok = false;
        break;
      }
    }
    if (simd_scan_ok) {
      uint32_t v_ro = v_read & ~v_written;
      if (__builtin_popcount(v_ro) <= 8) {
        loop_preload_vreg_mask = v_ro;
        loop_vreg_dead_at_header_mask = v_dead_before_read & ~v_ro;
      }
      uint32_t fs_ro = f_s_read & ~f_written & ~f_d_read & ~loop_preload_vreg_mask;
      uint32_t fd_ro = f_d_read & ~f_written & ~f_s_read & ~loop_preload_vreg_mask;
      if (__builtin_popcount(fs_ro | fd_ro) <= 6) {
        loop_preload_freg_s_mask = fs_ro;
        loop_preload_freg_d_mask = fd_ro;
      }
    }
  }

  translator.StartRegion(start_pc, loop_preload_gpr_mask, loop_kills_flags_before_read,
                         loop_preload_vreg_mask, loop_preload_freg_s_mask,
                         loop_preload_freg_d_mask, loop_vreg_dead_at_header_mask);

  GuestAddr max_pc_end = start_pc;
  GuestAddr next_exit_pc = start_pc;
  uint32_t insn_count = 0;

  for (size_t idx = 0; idx < steps.size() && !translator.is_region_end_reached();) {
    // Always honor the byte-budget stop so B-type branches stay within +/-4096.
    // Stopping when `flags_live_after == false` is safe because backward liveness
    // guarantees the trace suffix starting at `steps[idx]` does not read NZCV
    // before overwriting it.
    if (insn_count > 0 && translator.ShouldStopRegion(insn_count)) {
      next_exit_pc = steps[idx].pc;
      break;
    }

    const TraceStep& step = steps[idx];
    if (step.pc + 4 > max_pc_end) {
      max_pc_end = step.pc + 4;
    }
    next_exit_pc = step.pc + 4;

    if (step.merged_uncond_branch) {
      // Unconditional forward B merged inline: zero RV64 instructions emitted;
      // cached GPRs and register-held lazy NZCV flow straight to target.
      ++idx;
      ++insn_count;
      continue;
    }

    const MemOrderingTag mem_ordering =
        idx < fsm_result.ordering_tags.size() ? fsm_result.ordering_tags[idx]
                                              : MemOrderingTag::kShared;
    const bool allow_skip_zext =
        step.skip_zext32 && (idx + 1 < steps.size()) && (insn_count + 1 < max_insns);
    translator.StartInstruction(step.pc, step.flags_live_after, step.merge_fallthrough,
                                step.side_exit_flags_live, mem_ordering, allow_skip_zext);
    uint8_t insn_size = decoder.Decode(ToHostAddr<const uint16_t>(step.pc));
    translator.EndInstruction();
    uint32_t extra = translator.extra_consumed_bytes();
    if (step.pc + insn_size + extra > max_pc_end) {
      max_pc_end = step.pc + insn_size + extra;
    }
    next_exit_pc = step.pc + insn_size + extra;
    uint32_t consumed_insns = 1u + (extra / 4u);
    idx += consumed_insns;
    insn_count += consumed_insns;
  }

  translator.FinishRegion(next_exit_pc);
  return {translator.success(), max_pc_end};
}

}  // namespace berberis
