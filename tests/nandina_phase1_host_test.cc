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

#include <gtest/gtest.h>
#include <sys/mman.h>

#include <cstdint>
#include <cstring>
#include <thread>

#include "berberis/calling_conventions/calling_conventions_arm64.h"
#include "berberis/calling_conventions/calling_conventions_riscv64.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_abi/guest_arguments.h"
#include "berberis/guest_abi/guest_call.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/guest_function_wrapper_impl.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

#include "guest_os_primitives/arm64/guest_context_arch.h"
#include "interpreter/faulty_memory_accesses.h"

namespace berberis {
namespace {

bool g_berberis_initialized = false;

void EnsureBerberisInit() {
  if (!g_berberis_initialized) {
    InitBerberis();
    g_berberis_initialized = true;
  }
}

TEST(NandinaPhase1Test, NzcvPstateRoundTripAndSignalMutation) {
  CPUState cpu{};
  cpu.x[0] = 0x1122334455667788ULL;
  cpu.sp = 0x7fff00001000ULL;
  cpu.insn_addr = 0x400100ULL;

  // Test all 16 NZCV combinations.
  for (uint32_t nzcv_bits = 0; nzcv_bits < 16; ++nzcv_bits) {
    uint32_t arch_pstate = nzcv_bits << 28;
    uint16_t flags = NzcvToFlags(arch_pstate);
    EXPECT_EQ(FlagsToNzcv(flags), arch_pstate);

    cpu.flags = flags;
    GuestContext ctx;
    ctx.Save(&cpu);

    // Verify uc_mcontext.pstate has architectural NZCV in bits 31:28.
    auto* raw_bytes = reinterpret_cast<uint8_t*>(ctx.ptr());
    // uc_mcontext is at offset 176, pstate is at offset 272 inside uc_mcontext -> 448.
    uint64_t saved_pstate = 0;
    std::memcpy(&saved_pstate, raw_bytes + 176 + 272, sizeof(saved_pstate));
    EXPECT_EQ(saved_pstate & 0xF0000000ULL, arch_pstate);

    // Mutate pstate NZCV in the signal frame (invert bits, preserve non-NZCV bits).
    uint64_t mutated_pstate = ((~nzcv_bits & 0xFULL) << 28) | 0x3C5ULL;
    std::memcpy(raw_bytes + 176 + 272, &mutated_pstate, sizeof(mutated_pstate));

    CPUState restored{};
    ctx.Restore(&restored);
    EXPECT_EQ(restored.flags, NzcvToFlags(mutated_pstate));
    EXPECT_EQ(FlagsToNzcv(restored.flags), (~nzcv_bits & 0xFULL) << 28);
  }
}

TEST(NandinaPhase1Test, Riscv64CallingConventionsLp64d) {
  riscv64::CallingConventions conv;
  for (int i = 0; i < 8; ++i) {
    auto loc = conv.GetNextIntArgLoc(8, 8);
    EXPECT_EQ(loc.kind, riscv64::kArgLocationInt);
    EXPECT_EQ(loc.offset, static_cast<unsigned>(i));
  }
  auto stack_int = conv.GetNextIntArgLoc(8, 8);
  EXPECT_EQ(stack_int.kind, riscv64::kArgLocationStack);
  EXPECT_EQ(stack_int.offset, 0u);

  for (int i = 0; i < 8; ++i) {
    auto loc = conv.GetNextFpArgLoc(8, 8);
    EXPECT_EQ(loc.kind, riscv64::kArgLocationFp);
    EXPECT_EQ(loc.offset, static_cast<unsigned>(i));
  }
  auto stack_fp = conv.GetNextFpArgLoc(8, 8);
  EXPECT_EQ(stack_fp.kind, riscv64::kArgLocationStack);
  EXPECT_EQ(stack_fp.offset, 8u);
}

TEST(NandinaPhase1Test, FaultyLoadStoreRecovery) {
  EnsureBerberisInit();

  uint64_t valid_val = 0;
  EXPECT_FALSE(FaultyStore(&valid_val, 8, 0xCAFEBABE12345678ULL));
  auto res = FaultyLoad(&valid_val, 8);
  EXPECT_EQ(res.is_fault, 0u);
  EXPECT_EQ(res.value, 0xCAFEBABE12345678ULL);

  // Faulting load/store to unmapped page 0x0 must recover cleanly.
  // Run in a dedicated thread because HandleFaultForRecovery also queues a
  // pending SIGSEGV on the thread's GuestThread for guest delivery.
  std::thread fault_thread([]() {
    auto fault_load = FaultyLoad(nullptr, 8);
    EXPECT_NE(fault_load.is_fault, 0u);
    EXPECT_TRUE(FaultyStore(nullptr, 8, 0x1234ULL));
  });
  fault_thread.join();
}

TEST(NandinaPhase1Test, ExecuteGuestAndWrapGuestFunction) {
  EnsureBerberisInit();

  // Allocate an executable guest page with simple A64 functions:
  // fn_add10(x0..x9 -> sum of x0..x7 + stack[0] + stack[8]):
  //   0x00: add x0, x0, x1   (0x8b010000)
  //   0x04: add x0, x0, x2   (0x8b020000)
  //   0x08: add x0, x0, x3   (0x8b030000)
  //   0x0c: add x0, x0, x4   (0x8b040000)
  //   0x10: add x0, x0, x5   (0x8b050000)
  //   0x14: add x0, x0, x6   (0x8b060000)
  //   0x18: add x0, x0, x7   (0x8b070000)
  //   0x1c: ldr x9, [sp, #0] (0xf94003e9)
  //   0x20: add x0, x0, x9   (0x8b090000)
  //   0x24: ldr x9, [sp, #8] (0xf94007e9)
  //   0x28: add x0, x0, x9   (0x8b090000)
  //   0x2c: ret              (0xd65f03c0)
  //
  // fn_fp_add(d0, d1 -> d0 + d1):
  //   0x40: fadd d0, d0, d1  (0x1e612800)
  //   0x44: ret              (0xd65f03c0)
  void* mem = mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mem, MAP_FAILED);

  auto* code = reinterpret_cast<uint32_t*>(mem);
  const uint32_t fn_add10[] = {
      0x8b010000, 0x8b020000, 0x8b030000, 0x8b040000,
      0x8b050000, 0x8b060000, 0x8b070000, 0xf94003e9,
      0x8b090000, 0xf94007e9, 0x8b090000, 0xd65f03c0,
  };
  std::memcpy(code, fn_add10, sizeof(fn_add10));

  const uint32_t fn_fp_add[] = {
      0x1e612800,
      0xd65f03c0,
  };
  std::memcpy(code + 16, fn_fp_add, sizeof(fn_fp_add));

  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(mem), 4096);

  // Test WrapGuestFunction with 10 integer arguments (8 in a0-a7 + 2 on stack).
  auto add10_host = WrapGuestFunction(
      GuestType<int64_t (*)(int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t,
                            int64_t)>(ToGuestAddr(code)),
      "fn_add10");
  ASSERT_NE(add10_host, nullptr);
  EXPECT_EQ(add10_host(1, 2, 3, 4, 5, 6, 7, 8, 9, 10), 55);

  // Test WrapGuestFunction with double FP arguments and return value.
  auto fp_add_host = WrapGuestFunction(
      GuestType<double (*)(double, double)>(ToGuestAddr(code + 16)), "fn_fp_add");
  ASSERT_NE(fp_add_host, nullptr);
  EXPECT_DOUBLE_EQ(fp_add_host(1.5, 2.25), 3.75);

  munmap(mem, 4096);
}

}  // namespace
}  // namespace berberis
