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

#if defined(__riscv) && (__riscv_xlen == 64)
// Per-thread lightweight return prediction pair stack for RV64 shadow BL/RET.
struct Rv64ShadowRetEntry {
  uint64_t expected_guest_lr;
  uint64_t host_ret_addr;
};

inline constexpr size_t kRv64ShadowRetStackSize = 16;
inline constexpr size_t kRv64ShadowRetStackMask = kRv64ShadowRetStackSize - 1;
#endif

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

#if defined(__riscv) && (__riscv_xlen == 64)
  // Shadow BL/RET return prediction stack (circular buffer of 16 pairs).
  uint64_t shadow_ret_top;
  uint64_t shadow_ret_epoch;
  Rv64ShadowRetEntry shadow_ret_stack[kRv64ShadowRetStackSize];
#endif
};

#if defined(__riscv) && (__riscv_xlen == 64)
static_assert(offsetof(ThreadState, shadow_ret_top) <= 2040,
              "shadow_ret_top must be reachable via RV64 12-bit signed displacement from fp");
static_assert(offsetof(ThreadState, shadow_ret_stack) <= 2040,
              "shadow_ret_stack base must be reachable via RV64 12-bit signed addi from fp");
#endif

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

// Register-held deferred ("lazy") NZCV state for the RV64 lite translator.
// Inside translated RV64 traces, three dedicated callee-saved registers hold:
//   s8 (x24)  : Rv64LazyFlagOp tag (0 = kNone / already materialized in cpu.flags)
//   s9 (x25)  : lazy_lhs (or logical result for kLogic64 / kLogic32)
//   s10 (x26) : lazy_rhs (0 for kLogic64 / kLogic32)
// Synchronous trap handlers in guest_os_primitives reconstruct exact canonical
// cpu.flags (and thus PSTATE.NZCV) from (s8, s9, s10) when s8 != 0.
enum class Rv64LazyFlagOp : uint8_t {
  kNone = 0,
  kAdd64 = 1,
  kAdd32 = 2,
  kSub64 = 3,
  kSub32 = 4,
  kLogic64 = 5,
  kLogic32 = 6,
  // Ordered floating-point compare (FCMP/FCMPE with !isnan(a) && !isnan(b)):
  //   s9  = lt (a < b ? 1 : 0)
  //   s10 = eq (a == b ? 1 : 0)
  //   gt  = !(lt | eq)
  kFpOrd = 7,
};

inline constexpr uint8_t kRv64LazyFlagOpRegIdx = 24;   // s8 / x24
inline constexpr uint8_t kRv64LazyFlagLhsRegIdx = 25;  // s9 / x25
inline constexpr uint8_t kRv64LazyFlagRhsRegIdx = 26;  // s10 / x26

constexpr bool IsValidRv64LazyFlagOp(uint64_t raw_op) {
  return raw_op >= static_cast<uint64_t>(Rv64LazyFlagOp::kAdd64) &&
         raw_op <= static_cast<uint64_t>(Rv64LazyFlagOp::kFpOrd);
}

constexpr uint16_t ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp op,
                                                     uint64_t lhs,
                                                     uint64_t rhs) {
  switch (op) {
    case Rv64LazyFlagOp::kAdd64: {
      uint64_t res = lhs + rhs;
      uint16_t n = (res >> 63) ? kFlagNMask : 0;
      uint16_t z = (res == 0) ? kFlagZMask : 0;
      uint16_t c = (res < lhs) ? kFlagCMask : 0;
      uint16_t v = (((lhs ^ res) & (rhs ^ res)) >> 63) ? kFlagVMask : 0;
      return static_cast<uint16_t>(n | z | c | v);
    }
    case Rv64LazyFlagOp::kAdd32: {
      uint32_t l = static_cast<uint32_t>(lhs);
      uint32_t r = static_cast<uint32_t>(rhs);
      uint32_t res = l + r;
      uint16_t n = (res >> 31) ? kFlagNMask : 0;
      uint16_t z = (res == 0) ? kFlagZMask : 0;
      uint16_t c = (res < l) ? kFlagCMask : 0;
      uint16_t v = (((l ^ res) & (r ^ res)) >> 31) ? kFlagVMask : 0;
      return static_cast<uint16_t>(n | z | c | v);
    }
    case Rv64LazyFlagOp::kSub64: {
      uint64_t res = lhs - rhs;
      uint16_t n = (res >> 63) ? kFlagNMask : 0;
      uint16_t z = (res == 0) ? kFlagZMask : 0;
      uint16_t c = (lhs >= rhs) ? kFlagCMask : 0;
      uint16_t v = (((lhs ^ rhs) & (lhs ^ res)) >> 63) ? kFlagVMask : 0;
      return static_cast<uint16_t>(n | z | c | v);
    }
    case Rv64LazyFlagOp::kSub32: {
      uint32_t l = static_cast<uint32_t>(lhs);
      uint32_t r = static_cast<uint32_t>(rhs);
      uint32_t res = l - r;
      uint16_t n = (res >> 31) ? kFlagNMask : 0;
      uint16_t z = (res == 0) ? kFlagZMask : 0;
      uint16_t c = (l >= r) ? kFlagCMask : 0;
      uint16_t v = (((l ^ r) & (l ^ res)) >> 31) ? kFlagVMask : 0;
      return static_cast<uint16_t>(n | z | c | v);
    }
    case Rv64LazyFlagOp::kLogic64: {
      uint16_t n = (lhs >> 63) ? kFlagNMask : 0;
      uint16_t z = (lhs == 0) ? kFlagZMask : 0;
      return static_cast<uint16_t>(n | z);
    }
    case Rv64LazyFlagOp::kLogic32: {
      uint32_t res = static_cast<uint32_t>(lhs);
      uint16_t n = (res >> 31) ? kFlagNMask : 0;
      uint16_t z = (res == 0) ? kFlagZMask : 0;
      return static_cast<uint16_t>(n | z);
    }
    case Rv64LazyFlagOp::kFpOrd: {
      if (rhs != 0) {
        return static_cast<uint16_t>(kFlagZMask | kFlagCMask);
      }
      if (lhs != 0) {
        return kFlagNMask;
      }
      return kFlagCMask;
    }
    case Rv64LazyFlagOp::kNone:
      break;
  }
  return 0;
}

static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kFpOrd, 0, 1) ==
              (kFlagZMask | kFlagCMask));
static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kFpOrd, 1, 0) == kFlagNMask);
static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kFpOrd, 0, 0) == kFlagCMask);

static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kSub64, 5, 5) ==
              (kFlagZMask | kFlagCMask));
static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kSub64, 0, 1) == kFlagNMask);
static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kSub64,
                                                0x8000'0000'0000'0000ULL,
                                                1) == (kFlagCMask | kFlagVMask));
static_assert(ReconstructFlagsFromRv64LazyState(Rv64LazyFlagOp::kAdd32,
                                                0x7fff'ffffULL,
                                                1) == (kFlagNMask | kFlagVMask));

}  // namespace berberis

#endif  // BERBERIS_GUEST_STATE_GUEST_STATE_ARCH_H_
