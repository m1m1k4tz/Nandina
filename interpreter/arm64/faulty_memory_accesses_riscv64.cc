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

#include "../faulty_memory_accesses.h"

#include <cstdint>

#include "berberis/base/checks.h"
#include "berberis/runtime_primitives/recovery_code.h"

namespace berberis {

namespace {

extern "C" FaultyLoadResult FaultyLoad8(const void*);
extern "C" FaultyLoadResult FaultyLoad16(const void*);
extern "C" FaultyLoadResult FaultyLoad32(const void*);
extern "C" FaultyLoadResult FaultyLoad64(const void*);
extern "C" char g_faulty_load_recovery;

__asm__(
    R"(
   .globl FaultyLoad8
   .balign 4
FaultyLoad8:
   lbu a0, 0(a0)
   li a1, 0
   ret

   .globl FaultyLoad16
   .balign 4
FaultyLoad16:
   lhu a0, 0(a0)
   li a1, 0
   ret

   .globl FaultyLoad32
   .balign 4
FaultyLoad32:
   lwu a0, 0(a0)
   li a1, 0
   ret

   .globl FaultyLoad64
   .balign 4
FaultyLoad64:
   ld a0, 0(a0)
   li a1, 0
   ret

   .globl g_faulty_load_recovery
g_faulty_load_recovery:
   li a0, 0
   li a1, 1
   ret
)");

extern "C" bool FaultyStore8(void*, uint64_t);
extern "C" bool FaultyStore16(void*, uint64_t);
extern "C" bool FaultyStore32(void*, uint64_t);
extern "C" bool FaultyStore64(void*, uint64_t);
extern "C" char g_faulty_store_recovery;

__asm__(
    R"(
   .globl FaultyStore8
   .balign 4
FaultyStore8:
   sb a1, 0(a0)
   li a0, 0
   ret

   .globl FaultyStore16
   .balign 4
FaultyStore16:
   sh a1, 0(a0)
   li a0, 0
   ret

   .globl FaultyStore32
   .balign 4
FaultyStore32:
   sw a1, 0(a0)
   li a0, 0
   ret

   .globl FaultyStore64
   .balign 4
FaultyStore64:
   sd a1, 0(a0)
   li a0, 0
   ret

   .globl g_faulty_store_recovery
g_faulty_store_recovery:
   li a0, 1
   ret
)");

}  // namespace

FaultyLoadResult FaultyLoad(const void* addr, uint8_t data_bytes) {
  switch (data_bytes) {
    case 1:
      return FaultyLoad8(addr);
    case 2:
      return FaultyLoad16(addr);
    case 4:
      return FaultyLoad32(addr);
    case 8:
      return FaultyLoad64(addr);
    default:
      FATAL("Unsupported size in FaultyLoad");
  }
}

bool FaultyStore(void* addr, uint8_t data_bytes, uint64_t value) {
  switch (data_bytes) {
    case 1:
      return FaultyStore8(addr, value);
    case 2:
      return FaultyStore16(addr, value);
    case 4:
      return FaultyStore32(addr, value);
    case 8:
      return FaultyStore64(addr, value);
    default:
      FATAL("Unsupported size in FaultyStore");
  }
}

void AddFaultyMemoryAccessRecoveryCode() {
  InitExtraRecoveryCodeUnsafe({
      {reinterpret_cast<uintptr_t>(&FaultyLoad8),
       reinterpret_cast<uintptr_t>(&g_faulty_load_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyLoad16),
       reinterpret_cast<uintptr_t>(&g_faulty_load_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyLoad32),
       reinterpret_cast<uintptr_t>(&g_faulty_load_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyLoad64),
       reinterpret_cast<uintptr_t>(&g_faulty_load_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyStore8),
       reinterpret_cast<uintptr_t>(&g_faulty_store_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyStore16),
       reinterpret_cast<uintptr_t>(&g_faulty_store_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyStore32),
       reinterpret_cast<uintptr_t>(&g_faulty_store_recovery)},
      {reinterpret_cast<uintptr_t>(&FaultyStore64),
       reinterpret_cast<uintptr_t>(&g_faulty_store_recovery)},
  });
}

void* FindFaultyMemoryAccessRecoveryAddrForTesting(void* fault_addr) {
  return reinterpret_cast<void*>(
      FindRecoveryCode(reinterpret_cast<uintptr_t>(fault_addr), nullptr));
}

}  // namespace berberis
