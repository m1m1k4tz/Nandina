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

#include "lite_translator/arm64_to_riscv64/stack_frame_fsm.h"

#include <array>
#include <cstdint>

#include "berberis/device_arch_info/riscv64/capabilities.h"

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
#include <sys/prctl.h>
#endif

namespace berberis {

namespace {

#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
#ifndef PR_SET_MEMORY_CONSISTENCY_MODEL
#define PR_SET_MEMORY_CONSISTENCY_MODEL 71
#endif
#ifndef PR_MEMORY_CONSISTENCY_MODEL_TSO
#define PR_MEMORY_CONSISTENCY_MODEL_TSO 1
#endif
#endif

int64_t SignExtend(uint32_t raw, uint8_t bits) {
  uint32_t shift = 32u - bits;
  return static_cast<int64_t>(static_cast<int32_t>(raw << shift) >> shift);
}

struct PtrTrack {
  bool is_private = false;
  int64_t offset_from_sp = 0;  // Offset relative to current SP (valid when is_private).
};

}  // namespace

bool TryEnableThreadDynamicTso() {
  const auto& caps = device_arch_info::GetRiscv64Capabilities();
  if (caps.has_ztso) {
    return true;
  }
  if (!caps.has_ssdtso) {
    return false;
  }
#if defined(__riscv) && (__riscv_xlen == 64) && defined(__linux__)
  thread_local bool attempted = false;
  if (!attempted) {
    attempted = true;
    (void)prctl(PR_SET_MEMORY_CONSISTENCY_MODEL, PR_MEMORY_CONSISTENCY_MODEL_TSO, 0, 0, 0);
  }
#endif
  return true;
}

StackFrameFsmResult AnalyzeTraceStackFrameFsm(const std::vector<uint32_t>& insns,
                                              bool use_hardware_tso) {
  StackFrameFsmResult result;
  result.ordering_tags.assign(insns.size(),
                              use_hardware_tso ? MemOrderingTag::kHardwareTso
                                               : MemOrderingTag::kShared);
  if (use_hardware_tso || insns.empty()) {
    return result;
  }

  // Per-register tracking for X0..X30 (indices 0..30). SP is index 31.
  std::array<PtrTrack, 32> regs{};
  int64_t frame_size = 0;
  bool frame_allocated = false;
  bool frame_escaped = false;

  // Candidate steps that accessed proven private stack slots before any escape.
  std::vector<size_t> candidate_no_fence_steps;
  candidate_no_fence_steps.reserve(insns.size());

  auto shift_all_tracked_offsets = [&](int64_t delta_sp) {
    // When SP moves by `delta_sp` (negative for allocation, positive for dealloc),
    // existing pointers' offset_from_sp changes by `-delta_sp`.
    for (uint32_t r = 0; r < 31; ++r) {
      if (regs[r].is_private) {
        regs[r].offset_from_sp -= delta_sp;
      }
    }
  };

  auto check_private_access = [&](uint8_t base_reg, int64_t disp, int64_t access_bytes) -> bool {
    if (!frame_allocated || frame_escaped || frame_size <= 0) {
      return false;
    }
    int64_t eff_off = 0;
    if (base_reg == 31) {
      eff_off = disp;
    } else if (base_reg < 31 && regs[base_reg].is_private) {
      eff_off = regs[base_reg].offset_from_sp + disp;
    } else {
      return false;
    }
    return eff_off >= 0 && (eff_off + access_bytes) <= frame_size;
  };

  auto is_private_value = [&](uint8_t reg) -> bool {
    if (reg == 31) {
      return false;  // XZR in value position
    }
    return regs[reg].is_private;
  };

  for (size_t i = 0; i < insns.size(); ++i) {
    const uint32_t insn = insns[i];
    const uint32_t op0 = (insn >> 25) & 0xfu;

    // 1. Data Processing -- Immediate (op0 == 100x): ADD/SUB (immediate)
    if ((op0 & 0xeu) == 0x8u) {
      const uint32_t op = (insn >> 23) & 0x7u;
      if (op == 0b010u) {
        const bool sf = ((insn >> 31) & 1u) != 0;
        const bool is_sub = ((insn >> 30) & 1u) != 0;
        const bool set_flags = ((insn >> 29) & 1u) != 0;
        const bool sh = ((insn >> 22) & 1u) != 0;
        const uint32_t imm12 = (insn >> 10) & 0xfffu;
        const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1fu);
        const uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
        const int64_t imm = static_cast<int64_t>(sh ? (imm12 << 12) : imm12);
        const int64_t signed_delta = is_sub ? -imm : imm;

        if (!set_flags && sf && rd == 31 && rn == 31) {
          // SUB SP, SP, #imm (alloc) or ADD SP, SP, #imm (dealloc).
          if (is_sub && imm > 0) {
            frame_allocated = true;
            frame_size += imm;
            if (frame_size > result.max_frame_size) {
              result.max_frame_size = frame_size;
            }
            shift_all_tracked_offsets(-imm);
          } else if (!is_sub && imm > 0) {
            frame_size -= imm;
            if (frame_size <= 0) {
              frame_size = 0;
              frame_allocated = false;
            }
            shift_all_tracked_offsets(imm);
          }
          continue;
        }

        // Deriving a pointer from SP or another private pointer (e.g. MOV X29, SP or ADD X0, SP, #16).
        if (!set_flags && sf && rd < 31) {
          if (rn == 31 && frame_allocated) {
            regs[rd] = PtrTrack{true, signed_delta};
          } else if (rn < 31 && regs[rn].is_private) {
            regs[rd] = PtrTrack{true, regs[rn].offset_from_sp + signed_delta};
          } else {
            regs[rd] = PtrTrack{false, 0};
          }
          continue;
        }

        if (rd < 31) {
          regs[rd] = PtrTrack{false, 0};
        }
        continue;
      }

      // Other immediate data-processing instructions overwrite Rd (when Rd < 31).
      uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
      if (rd < 31) {
        regs[rd] = PtrTrack{false, 0};
      }
      continue;
    }

    // 2. Data Processing -- Register (op0 == x101): track MOV Xd, Xm propagation.
    if ((op0 & 0x7u) == 0x5u) {
      const uint8_t rd = static_cast<uint8_t>(insn & 0x1fu);
      // ORR Xd, XZR, Xm (MOV Xd, Xm): 10101010 000 Rm 000000 11111 Rd
      if ((insn & 0xffe0'ffe0u) == 0xaa00'03e0u) {
        const uint8_t rm = static_cast<uint8_t>((insn >> 16) & 0x1fu);
        if (rd < 31) {
          regs[rd] = (rm < 31) ? regs[rm] : PtrTrack{false, 0};
        }
        continue;
      }
      if (rd < 31) {
        regs[rd] = PtrTrack{false, 0};
      }
      continue;
    }

    // 3. Branches, Exception Generating, System (op0 == 101x).
    if ((op0 & 0xeu) == 0xau) {
      // BL (100101 imm26) or BLR (11010110 00111111 000000 Rn 00000):
      // If any AAPCS64 argument register X0..X7 holds a private stack pointer,
      // the stack frame escapes to the callee!
      if ((insn & 0xfc00'0000u) == 0x9400'0000u || (insn & 0xffff'fc1fu) == 0xd63f'0000u) {
        for (uint8_t arg = 0; arg < 8; ++arg) {
          if (regs[arg].is_private) {
            frame_escaped = true;
            break;
          }
        }
        continue;
      }
      // SVC / BRK / HVC / SMC: kernel/trap can inspect any argument/stack address.
      if ((insn & 0xff00'0000u) == 0xd400'0000u) {
        frame_escaped = true;
        continue;
      }
      continue;
    }

    // 4. Loads and Stores (op0 == x1x0).
    if ((op0 & 0x5u) == 0x4u) {
      // 4a. Load/Store Pair (STP / LDP): bits[29:27] == 101, bit26 == 0 (GPR).
      if ((insn & 0x3e00'0000u) == 0x2800'0000u) {
        const uint32_t opc = (insn >> 30) & 0x3u;
        const bool is_load = ((insn >> 22) & 1u) != 0;
        const uint32_t mode = (insn >> 23) & 0x3u;  // 01=post, 10=signed, 11=pre
        const int64_t scale = (opc == 2) ? 8 : 4;
        const int64_t imm = SignExtend((insn >> 15) & 0x7fu, 7) * scale;
        const uint8_t rt2 = static_cast<uint8_t>((insn >> 10) & 0x1fu);
        const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1fu);
        const uint8_t rt1 = static_cast<uint8_t>(insn & 0x1fu);

        if (!is_load) {
          // Storing a private stack pointer value into memory escapes it!
          if (is_private_value(rt1) || is_private_value(rt2)) {
            frame_escaped = true;
          }
        }

        // Pre-index STP ..., [SP, #-imm]! allocates stack frame.
        if (mode == 0b11u && rn == 31 && imm < 0) {
          frame_allocated = true;
          frame_size += -imm;
          if (frame_size > result.max_frame_size) {
            result.max_frame_size = frame_size;
          }
          shift_all_tracked_offsets(imm);
          if (check_private_access(31, 0, scale * 2)) {
            candidate_no_fence_steps.push_back(i);
          }
        } else if (mode == 0b01u && rn == 31 && imm > 0) {
          // Post-index LDP ..., [SP], #imm reads before deallocating.
          if (check_private_access(31, 0, scale * 2)) {
            candidate_no_fence_steps.push_back(i);
          }
          frame_size -= imm;
          if (frame_size <= 0) {
            frame_size = 0;
            frame_allocated = false;
          }
          shift_all_tracked_offsets(imm);
        } else {
          int64_t disp = (mode == 0b10u || mode == 0b11u) ? imm : 0;
          if (check_private_access(rn, disp, scale * 2)) {
            candidate_no_fence_steps.push_back(i);
          }
        }

        if (is_load) {
          if (rt1 < 31) regs[rt1] = PtrTrack{false, 0};
          if (rt2 < 31) regs[rt2] = PtrTrack{false, 0};
        }
        continue;
      }

      // 4b. Load/Store Register (unsigned immediate): bits[29:24] == 111001, bit26 == 0 (GPR).
      if ((insn & 0x3b00'0000u) == 0x3900'0000u) {
        const uint32_t size_log2 = (insn >> 30) & 0x3u;
        const uint32_t opc = (insn >> 22) & 0x3u;
        const bool is_store = (opc == 0);
        const int64_t access_bytes = int64_t{1} << size_log2;
        const int64_t offset = static_cast<int64_t>((insn >> 10) & 0xfffu) * access_bytes;
        const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1fu);
        const uint8_t rt = static_cast<uint8_t>(insn & 0x1fu);

        if (is_store && is_private_value(rt)) {
          // Storing a private stack address into memory (heap/global/shared) escapes the frame!
          frame_escaped = true;
        }
        if (check_private_access(rn, offset, access_bytes)) {
          candidate_no_fence_steps.push_back(i);
        }
        if (!is_store && rt < 31) {
          regs[rt] = PtrTrack{false, 0};
        }
        continue;
      }

      // 4c. Load/Store Exclusive / Ordered (LDAR / STLR / LSE): bits[29:24] == 001000 or 111000.
      if ((insn & 0x3f00'0000u) == 0x0800'0000u ||
          ((insn & 0x3b20'0c00u) == 0x3820'0000u)) {
        const uint32_t size_log2 = (insn >> 30) & 0x3u;
        const int64_t access_bytes = int64_t{1} << size_log2;
        const uint8_t rn = static_cast<uint8_t>((insn >> 5) & 0x1fu);
        const uint8_t rt = static_cast<uint8_t>(insn & 0x1fu);
        const bool is_stlr_or_store = ((insn & 0x3fff'fc00u) == 0x089f'fc00u) ||
                                      ((insn & 0x3f40'0000u) == 0x0800'0000u);
        if (is_stlr_or_store && is_private_value(rt)) {
          frame_escaped = true;
        }
        if (check_private_access(rn, 0, access_bytes)) {
          candidate_no_fence_steps.push_back(i);
        }
        if (!is_stlr_or_store && rt < 31) {
          regs[rt] = PtrTrack{false, 0};
        }
        continue;
      }

      // 4d. Other stores (unscaled/pre/post/reg-offset): check escape conservatively.
      const uint8_t rt = static_cast<uint8_t>(insn & 0x1fu);
      const uint32_t opc = (insn >> 22) & 0x3u;
      if (opc == 0 && is_private_value(rt)) {
        frame_escaped = true;
      } else if (opc != 0 && rt < 31) {
        regs[rt] = PtrTrack{false, 0};
      }
      continue;
    }
  }

  result.frame_allocated = frame_allocated || (result.max_frame_size > 0);
  result.frame_escaped = frame_escaped;

  // Only tag candidate stack accesses `kNoFence` if the frame NEVER escaped!
  if (!frame_escaped) {
    for (size_t idx : candidate_no_fence_steps) {
      result.ordering_tags[idx] = MemOrderingTag::kNoFence;
    }
  }

  return result;
}

}  // namespace berberis
