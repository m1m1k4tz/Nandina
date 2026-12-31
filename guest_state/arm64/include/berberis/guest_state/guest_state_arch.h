/*
 * Copyright (C) 2018 The Android Open Source Project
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

#ifndef BERBERIS_GUEST_STATE_GUEST_STATE_ARCH_H_
#define BERBERIS_GUEST_STATE_GUEST_STATE_ARCH_H_

#include <array>
#include <atomic>
#include <cstdint>

#include "berberis/base/config.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "native_bridge_support/arm64/guest_state/guest_state_cpu_state.h"

namespace berberis {

// Guest CPU state + interface to access guest memory.
struct ThreadState {
  CPUState cpu;

  // Scratch space for host x87/MXCSR use by the inline-intrinsic lowering: some
  // host ops can only read/write memory operands. Mirrors the riscv64
  // ThreadState so the guest-agnostic inline_intrinsic.h scratch path
  // type-checks for the ARM64 optimizing backend too.
  alignas(config::kScratchAreaAlign) uint8_t intrinsics_scratch_area[config::kScratchAreaSize];

  // Guest thread pointer.
  GuestThread* thread;

  // Guest TLS pointer.
  // It can be read using MRC instruction.
  // Statically linked ARM executable initializes it by set_tls syscall.
  // For PIC objects, InitThreadState sets it either to host TLS or to (stub) thread-id.
  // TODO(b/36890513): guest should have its own TLS area for PIC objects too.
  GuestAddr tls;

  // Keep pending signals status here for fast checking in generated code.
  // TODO(b/28058920): move to GuestThread!
  std::atomic_uint_least8_t pending_signals_status;

  GuestThreadResidence residence;

  // Arbitrary per-thread data added by instrumentation.
  void* instrument_data;

  // Point to the guest thread memory start position.
  void* thread_state_storage;
};

inline constexpr unsigned kNumGuestRegs = std::size(CPUState{}.x);
inline constexpr unsigned kNumGuestSimdRegs = std::size(CPUState{}.v);

inline constexpr unsigned kGuestCacheLineSize = 64;

// ---- ARM64 NZCV flag-word layout (single source of truth) -----------------
// CPUState::flags stores NZCV in one canonical layout on EVERY host: the x86 EFLAGS-style
// layout (N=bit15, Z=bit14, C=bit8, V=bit0 -> mask 0xC101), chosen so x86_64 LAHF (AH: CF@8, ZF@14,
// SF@15) + SETO (bit 0) splat the flags into place. The layout is deliberately NOT host dependent:
// riscv64 hosts keep the same in-memory layout and the RV64 translator packs/unpacks it with
// slli/andi/bexti/srli using the constants below.
//
// ARM semantics are preserved 1:1: C holds the architectural ARM carry (NOT the inverted x86 borrow
// of SUB); the interpreter reads/writes it natively.
//
// NOTE: the external native_bridge_support header (guest_state_cpu_state.h) defines CPUState::kFlag*
// with a different layout (N=3,Z=2,C=1,V=0) on non-x86_64 hosts. Nothing in this repository may use
// CPUState::kFlag* - use the constants below. They only coincide with CPUState::kFlag* on x86_64.

inline constexpr int8_t kFlagNBit = 15;
inline constexpr int8_t kFlagZBit = 14;
inline constexpr int8_t kFlagCBit = 8;
inline constexpr int8_t kFlagVBit = 0;

inline constexpr uint16_t kFlagNMask = uint16_t{1} << kFlagNBit;
inline constexpr uint16_t kFlagZMask = uint16_t{1} << kFlagZBit;
inline constexpr uint16_t kFlagCMask = uint16_t{1} << kFlagCBit;
inline constexpr uint16_t kFlagVMask = uint16_t{1} << kFlagVBit;

// Mask selecting the four NZCV bits within cpu.flags (== 0xC101).
inline constexpr uint16_t kFlagsMask = kFlagNMask | kFlagZMask | kFlagCMask | kFlagVMask;

// Legacy spellings kept so existing code keeps compiling.
inline constexpr int8_t kFlagNegativeBit = kFlagNBit;
inline constexpr int8_t kFlagZeroBit = kFlagZBit;
inline constexpr int8_t kFlagCarryBit = kFlagCBit;
inline constexpr int8_t kFlagOverflowBit = kFlagVBit;
inline constexpr uint16_t kFlagsNZCVMask = kFlagsMask;

// Bit index of a single-bit flag mask (e.g. 1<<15 -> 15).
constexpr int8_t FlagBitIndex(uint32_t single_bit_mask) {
  int8_t i = 0;
  for (; (single_bit_mask >> i) > 1u; ++i) {
  }
  return i;
}

// Architectural NZCV (bits 31:28 of PSTATE/NZCV, as read by MRS NZCV or stored in sigcontext
// pstate) <-> cpu.flags. Pure bit moves; no inversion of C.
constexpr uint32_t FlagsToNzcv(uint16_t flags) {
  return (uint32_t{(flags & kFlagNMask) != 0} << 31) | (uint32_t{(flags & kFlagZMask) != 0} << 30) |
         (uint32_t{(flags & kFlagCMask) != 0} << 29) | (uint32_t{(flags & kFlagVMask) != 0} << 28);
}

constexpr uint16_t NzcvToFlags(uint64_t nzcv) {
  return static_cast<uint16_t>(((nzcv >> 31) & 1 ? kFlagNMask : 0) | ((nzcv >> 30) & 1 ? kFlagZMask : 0) |
                               ((nzcv >> 29) & 1 ? kFlagCMask : 0) | ((nzcv >> 28) & 1 ? kFlagVMask : 0));
}

// ARM FCMP result encodings (ARM ARM C6.2.70) as cpu.flags words:
//   greater   N0 Z0 C1 V0 -> C
//   less      N1 Z0 C0 V0 -> N
//   equal     N0 Z1 C1 V0 -> Z,C
//   unordered N0 Z0 C1 V1 -> C,V
inline constexpr uint16_t kFlagsFpGreater = kFlagCMask;
inline constexpr uint16_t kFlagsFpLess = kFlagNMask;
inline constexpr uint16_t kFlagsFpEqual = kFlagZMask | kFlagCMask;
inline constexpr uint16_t kFlagsFpUnordered = kFlagCMask | kFlagVMask;

// Host-independent checks of the canonical layout.
static_assert(kFlagsMask == 0xC101);
static_assert(FlagBitIndex(kFlagNMask) == kFlagNBit && FlagBitIndex(kFlagZMask) == kFlagZBit &&
              FlagBitIndex(kFlagCMask) == kFlagCBit && FlagBitIndex(kFlagVMask) == kFlagVBit);
static_assert(kFlagsFpGreater == 0x0100);
static_assert(kFlagsFpLess == 0x8000);
static_assert(kFlagsFpEqual == 0x4100);
static_assert(kFlagsFpUnordered == 0x0101);
static_assert(FlagsToNzcv(kFlagsMask) == 0xF000'0000u && NzcvToFlags(0xF000'0000u) == kFlagsMask);
static_assert(FlagsToNzcv(kFlagCMask) == 0x2000'0000u && NzcvToFlags(0x2000'0000u) == kFlagCMask);

// Hardware-match guarantee, only meaningful where native_bridge_support uses the x86 layout.
#if defined(__x86_64__)
static_assert(kFlagNMask == CPUState::kFlagNegative && kFlagZMask == CPUState::kFlagZero &&
              kFlagCMask == CPUState::kFlagCarry && kFlagVMask == CPUState::kFlagOverflow);
#endif

}  // namespace berberis

#endif  // BERBERIS_GUEST_STATE_GUEST_STATE_ARCH_H_
