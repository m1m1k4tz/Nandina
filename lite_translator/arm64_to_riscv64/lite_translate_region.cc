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
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "lite_translator/arm64_to_riscv64/lite_translator.h"

namespace berberis {

namespace {

// Lightweight single-block forward pre-scan of ARM64 instructions to determine
// per-instruction NZCV liveness. If a flag-setting instruction is followed
// within the same basic block by another instruction that overwrites all 4 NZCV
// bits before any flag-reading instruction or block terminator, its NZCV pack
// can be elided safely without changing architectural state at block exit.
enum class FlagBehavior : uint8_t {
  kNone,      // Neither reads nor writes NZCV
  kWriteAll,  // Unconditionally overwrites all 4 NZCV bits (ADDS/SUBS/ANDS/BICS)
  kRead,      // Reads NZCV (may also write NZCV, e.g. ADC/SBC/CCMP/FCCMP)
  kExit,      // Terminates basic block or conservative barrier (assume live)
};

FlagBehavior ClassifyInsnFlags(uint32_t insn) {
  // Unconditional / conditional / compare / test / register branches & system calls.
  uint32_t op0 = (insn >> 25) & 0xf;

  // Branches, Exception Generating and System instructions: op0 == 101x.
  if ((op0 & 0xe) == 0xa) {
    // B.cond: 01010100 ...
    if ((insn & 0xff00'0010u) == 0x5400'0000u) {
      return FlagBehavior::kExit;
    }
    // NOP / DMB / DSB / ISB hints.
    if (insn == 0xd503'201fu) {
      return FlagBehavior::kNone;
    }
    if ((insn & 0xffff'f0ffu) == 0xd503'30bfu ||  // DMB
        (insn & 0xffff'f0ffu) == 0xd503'309fu) {  // DSB
      return FlagBehavior::kNone;
    }
    if ((insn & 0xffff'f0ffu) == 0xd503'30dfu) {  // ISB (unchained region exit)
      return FlagBehavior::kExit;
    }
    // MRS/MSR TPIDR_EL0: safe, does not touch NZCV.
    if ((insn & 0xffff'ffe0u) == 0xd53b'd040u || (insn & 0xffff'ffe0u) == 0xd51b'd040u) {
      return FlagBehavior::kNone;
    }
    // All other branches/system insns (B, BL, CBZ, CBNZ, TBZ, TBNZ, RET, BR, BLR, SVC, MRS NZCV).
    return FlagBehavior::kExit;
  }

  // Data Processing -- Immediate: op0 == 100x.
  if ((op0 & 0xe) == 0x8) {
    uint32_t op = (insn >> 23) & 0x7;
    if (op == 0b010) {
      // ADD/ADDS/SUB/SUBS (immediate): bit 29 is S.
      return ((insn >> 29) & 1u) ? FlagBehavior::kWriteAll : FlagBehavior::kNone;
    }
    if (op == 0b100) {
      // Logical (immediate): opc = bits[30:29]; 11 == ANDS.
      return (((insn >> 29) & 0x3u) == 0x3u) ? FlagBehavior::kWriteAll : FlagBehavior::kNone;
    }
    if (op == 0b000 || op == 0b001 || op == 0b101 || op == 0b110 || op == 0b111) {
      // ADR/ADRP, MOVZ/MOVN/MOVK, Bitfield, Extract.
      return FlagBehavior::kNone;
    }
    return FlagBehavior::kExit;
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
    // Add/Sub (with carry): ADC/ADCS/SBC/SBCS read C!
    if ((insn & 0x1fe0'fc00u) == 0x1a00'0000u) {
      return FlagBehavior::kRead;
    }
    // Conditional compare (CCMP/CCMN): reads & writes NZCV!
    if ((insn & 0x1fe0'0400u) == 0x1a40'0000u) {
      return FlagBehavior::kRead;
    }
    // Conditional select (CSEL/CSINC/CSINV/CSNEG): reads NZCV!
    if ((insn & 0x1fe0'0000u) == 0x1a80'0000u) {
      return FlagBehavior::kRead;
    }
    // Data-processing 1-source / 2-source / 3-source (MUL/MADD/DIV/CLZ/RBIT/REV/etc.):
    if ((insn & 0x1fe0'0000u) == 0x1ac0'0000u || (insn & 0x1f00'0000u) == 0x1b00'0000u) {
      return FlagBehavior::kNone;
    }
    return FlagBehavior::kExit;
  }

  // Loads and Stores: op0 == x1x0.
  if ((op0 & 0x5) == 0x4) {
    return FlagBehavior::kNone;
  }

  // Conservative default (FP compare/conditional compare/unknown instructions):
  // treat as reading/needing live NZCV so we never elide a required flag update.
  return FlagBehavior::kRead;
}

std::vector<bool> ComputeFlagsLiveMap(GuestAddr start_pc, GuestAddr end_pc, uint32_t max_insns) {
  std::vector<FlagBehavior> behaviors;
  behaviors.reserve(max_insns);
  for (uint32_t i = 0; i < max_insns; ++i) {
    GuestAddr pc = start_pc + static_cast<GuestAddr>(i) * 4;
    if (pc >= end_pc) {
      break;
    }
    uint32_t insn = 0;
    std::memcpy(&insn, ToHostAddr<const void>(pc), sizeof(insn));
    FlagBehavior b = ClassifyInsnFlags(insn);
    behaviors.push_back(b);
    if (b == FlagBehavior::kExit) {
      break;
    }
  }

  std::vector<bool> live_after(behaviors.size(), true);
  bool live = true;  // Flags are conservatively live at region exit.
  for (size_t i = behaviors.size(); i-- > 0;) {
    live_after[i] = live;
    switch (behaviors[i]) {
      case FlagBehavior::kNone:
        break;
      case FlagBehavior::kWriteAll:
        // Previous flag writers before this instruction are dead!
        live = false;
        break;
      case FlagBehavior::kRead:
      case FlagBehavior::kExit:
        live = true;
        break;
    }
  }
  return live_after;
}

}  // namespace

std::tuple<bool, GuestAddr> TryLiteTranslateRegion(GuestAddr start_pc,
                                                   MachineCode* machine_code,
                                                   LiteTranslateParams params) {
  constexpr uint32_t kMaxRegionInsns = 64;
  std::vector<bool> flags_live = ComputeFlagsLiveMap(start_pc, params.end_pc, kMaxRegionInsns);

  LiteTranslator translator(machine_code, start_pc, params);
  SemanticsPlayer<LiteTranslator> player(&translator);
  Decoder<SemanticsPlayer<LiteTranslator>> decoder(&player);

  translator.StartRegion(start_pc);

  GuestAddr pc = start_pc;
  uint32_t insn_count = 0;
  while (pc < params.end_pc && !translator.is_region_end_reached() &&
         !translator.ShouldStopRegion(insn_count)) {
    bool insn_flags_live = insn_count < flags_live.size() ? flags_live[insn_count] : true;
    translator.StartInstruction(pc, insn_flags_live);
    uint8_t insn_size = decoder.Decode(ToHostAddr<const uint16_t>(pc));
    translator.EndInstruction();
    uint32_t extra = translator.extra_consumed_bytes();
    pc += insn_size + extra;
    insn_count += 1u + (extra / 4u);
  }

  translator.FinishRegion(pc);
  return {translator.success(), pc};
}

}  // namespace berberis
