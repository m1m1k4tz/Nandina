/*
 * Copyright (C) 2024 The Android Open Source Project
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

#include "berberis/code_gen_lib/gen_wrapper.h"

#include <algorithm>
#include <cstring>

#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/rv64i.h"
#include "berberis/base/bit_util.h"
#include "berberis/base/logging.h"
#include "berberis/guest_abi/guest_arguments.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/host_code.h"

namespace berberis {

using rv64i::Assembler;

void GenWrapGuestFunction(MachineCode* mc,
                          GuestAddr pc,
                          const char* signature,
                          HostCode guest_runner,
                          const char* name) {
  UNUSED(name);

  Assembler as(mc);

  static_assert(alignof(GuestArgumentBuffer) <= 16, "unexpected GuestArgumentBuffer alignment");

  size_t num_args = strlen(signature) - 1;
  size_t max_stack_argv_size = (num_args > 8 ? num_args - 8 : 0) * 16;
  size_t guest_argument_buffer_size = sizeof(GuestArgumentBuffer) - 8 + max_stack_argv_size;
  size_t aligned_buf_size = AlignUp(guest_argument_buffer_size, 16);
  // 16 bytes at top of frame for saved ra and fp (s0).
  size_t total_frame_size = aligned_buf_size + 16;

  as.Addi(Assembler::sp, Assembler::sp, -static_cast<int32_t>(total_frame_size));
  as.Sd(Assembler::ra,
        {.base = Assembler::sp, .disp = static_cast<int32_t>(aligned_buf_size + 8)});
  as.Sd(Assembler::fp, {.base = Assembler::sp, .disp = static_cast<int32_t>(aligned_buf_size)});
  as.Addi(Assembler::fp, Assembler::sp, static_cast<int32_t>(total_frame_size));

  constexpr int kArgcOffset = offsetof(GuestArgumentBuffer, argc);
  constexpr int kRescOffset = offsetof(GuestArgumentBuffer, resc);
  constexpr int kArgvOffset = offsetof(GuestArgumentBuffer, argv);
  constexpr int kSimdArgcOffset = offsetof(GuestArgumentBuffer, simd_argc);
  constexpr int kSimdRescOffset = offsetof(GuestArgumentBuffer, simd_resc);
  constexpr int kSimdArgvOffset = offsetof(GuestArgumentBuffer, simd_argv);
  constexpr int kStackArgcOffset = offsetof(GuestArgumentBuffer, stack_argc);
  constexpr int kStackArgvOffset = offsetof(GuestArgumentBuffer, stack_argv);

  int argc = 0;
  int simd_argc = 0;
  int stack_argc = 0;
  int host_stack_argc = 0;

  static constexpr Assembler::Register kIntParamRegs[] = {
      Assembler::a0,
      Assembler::a1,
      Assembler::a2,
      Assembler::a3,
      Assembler::a4,
      Assembler::a5,
      Assembler::a6,
      Assembler::a7,
  };
  static constexpr Assembler::FpRegister kFpParamRegs[] = {
      Assembler::f10,
      Assembler::f11,
      Assembler::f12,
      Assembler::f13,
      Assembler::f14,
      Assembler::f15,
      Assembler::f16,
      Assembler::f17,
  };

  for (size_t i = 1; signature[i] != '\0'; ++i) {
    char c = signature[i];
    if (c == 'z' || c == 'b' || c == 's' || c == 'c' || c == 'i' || c == 'p' || c == 'l') {
      if (argc < 8) {
        as.Sd(kIntParamRegs[argc], {.base = Assembler::sp, .disp = kArgvOffset + argc * 8});
      } else {
        as.Ld(Assembler::t0, {.base = Assembler::fp, .disp = host_stack_argc * 8});
        ++host_stack_argc;
        as.Sd(Assembler::t0, {.base = Assembler::sp, .disp = kStackArgvOffset + stack_argc * 8});
        ++stack_argc;
      }
      ++argc;
    } else if (c == 'f' || c == 'd') {
      if (simd_argc < 8) {
        if (c == 'f') {
          as.Fsw(kFpParamRegs[simd_argc],
                 {.base = Assembler::sp, .disp = kSimdArgvOffset + simd_argc * 16});
        } else {
          as.Fsd(kFpParamRegs[simd_argc],
                 {.base = Assembler::sp, .disp = kSimdArgvOffset + simd_argc * 16});
        }
      } else {
        as.Ld(Assembler::t0, {.base = Assembler::fp, .disp = host_stack_argc * 8});
        ++host_stack_argc;
        as.Sd(Assembler::t0, {.base = Assembler::sp, .disp = kStackArgvOffset + stack_argc * 8});
        ++stack_argc;
      }
      ++simd_argc;
    } else {
      FATAL("signature char '%c' not supported", c);
    }
  }

  as.Li(Assembler::t0, std::min(argc, 8));
  as.Sw(Assembler::t0, {.base = Assembler::sp, .disp = kArgcOffset});
  as.Li(Assembler::t0, std::min(simd_argc, 8));
  as.Sw(Assembler::t0, {.base = Assembler::sp, .disp = kSimdArgcOffset});
  as.Li(Assembler::t0, stack_argc * 8);
  as.Sw(Assembler::t0, {.base = Assembler::sp, .disp = kStackArgcOffset});

  char ret_c = signature[0];
  if (ret_c == 'z' || ret_c == 'b' || ret_c == 's' || ret_c == 'c' || ret_c == 'i' ||
      ret_c == 'p' || ret_c == 'l') {
    as.Li(Assembler::t0, 1);
    as.Sw(Assembler::t0, {.base = Assembler::sp, .disp = kRescOffset});
    as.Sw(Assembler::zero, {.base = Assembler::sp, .disp = kSimdRescOffset});
  } else if (ret_c == 'f' || ret_c == 'd') {
    as.Sw(Assembler::zero, {.base = Assembler::sp, .disp = kRescOffset});
    as.Li(Assembler::t0, 1);
    as.Sw(Assembler::t0, {.base = Assembler::sp, .disp = kSimdRescOffset});
  } else {
    CHECK_EQ('v', ret_c);
    as.Sw(Assembler::zero, {.base = Assembler::sp, .disp = kRescOffset});
    as.Sw(Assembler::zero, {.base = Assembler::sp, .disp = kSimdRescOffset});
  }

  // Call guest_runner(pc, &buf).
  as.Li(Assembler::a0, pc);
  as.Mv(Assembler::a1, Assembler::sp);
  as.Li(Assembler::t0, reinterpret_cast<uint64_t>(guest_runner));
  as.Jalr(Assembler::t0);

  if (ret_c == 'z' || ret_c == 'b' || ret_c == 's' || ret_c == 'c' || ret_c == 'i' ||
      ret_c == 'p' || ret_c == 'l') {
    as.Ld(Assembler::a0, {.base = Assembler::sp, .disp = kArgvOffset});
  } else if (ret_c == 'f') {
    as.Flw(Assembler::f10, {.base = Assembler::sp, .disp = kSimdArgvOffset});
  } else if (ret_c == 'd') {
    as.Fld(Assembler::f10, {.base = Assembler::sp, .disp = kSimdArgvOffset});
  }

  as.Ld(Assembler::fp, {.base = Assembler::sp, .disp = static_cast<int32_t>(aligned_buf_size)});
  as.Ld(Assembler::ra,
        {.base = Assembler::sp, .disp = static_cast<int32_t>(aligned_buf_size + 8)});
  as.Addi(Assembler::sp, Assembler::sp, static_cast<int32_t>(total_frame_size));
  as.Ret();

  as.Finalize();
}

}  // namespace berberis
