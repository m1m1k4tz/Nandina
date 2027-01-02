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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_STACK_FRAME_FSM_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_STACK_FRAME_FSM_H_

#include <cstdint>
#include <vector>

namespace berberis {

// Memory ordering tag assigned per guest instruction by the hybrid
// Ssdtso / intra-trace Stack-Frame FSM pass.
enum class MemOrderingTag : uint8_t {
  // Shared / potentially escaping memory: preserve full RVWMO ordering
  // (.aq/.rl or fence rw, rw).
  kShared = 0,
  // Hardware TSO (Ssdtso / Ztso) active: Load->Load, Load->Store, and
  // Store->Store are ordered in hardware; elide redundant fences around
  // normal loads/stores and LDAR while preserving explicit DMB SY/ISH
  // and STLR Store->Load barriers.
  kHardwareTso = 1,
  // Proven non-escaping private stack slot in RVWMO mode: safe to elide
  // ordering fences and .aq/.rl completely (NO_FENCE).
  kNoFence = 2,
};

struct StackFrameFsmResult {
  std::vector<MemOrderingTag> ordering_tags;
  bool frame_allocated = false;
  bool frame_escaped = false;
  int64_t max_frame_size = 0;
};

// Attempts to activate Linux dynamic TSO (PR_SET_MEMORY_CONSISTENCY_MODEL)
// for the current thread when `device_arch_info.has_ssdtso` is enabled.
// Returns true if hardware TSO is active (via Ztso or Ssdtso).
bool TryEnableThreadDynamicTso();

// Pre-emission intra-trace Finite State Machine analyzing AArch64 instructions
// for SP (x31) / FP (x29) private stack-frame allocations and pointer escapes.
//
// - When `use_hardware_tso` is true (`has_ssdtso || has_ztso`): tags normal
//   memory operations `kHardwareTso` while keeping explicit `DMB` intact.
// - When `use_hardware_tso` is false (portable RVWMO fallback): tracks private
//   stack frame size [0, frame_size) allocated via `SUB SP, SP, #imm` or
//   pre-indexed `STP ..., [SP, #-imm]!`, tracks `X29` frame-pointer binding and
//   derived interior pointers, and invalidates the entire frame (`kShared`) if
//   `SP`, `X29`, or any derived interior stack pointer escapes to a call
//   argument (`X0..X7` at `BL`/`BLR`), a memory store value, or an opaque
//   barrier/syscall. Non-escaping in-bounds stack accesses are tagged `kNoFence`.
StackFrameFsmResult AnalyzeTraceStackFrameFsm(const std::vector<uint32_t>& insns,
                                              bool use_hardware_tso);

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_STACK_FRAME_FSM_H_
