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

// End-to-end ARM64 embedded mini-JIT self-modifying code (SMC) and guard-page
// SIGSEGV trap-handler torture test.
//
// Verifies commercial JIT runtime patterns (V8/WebView, Hermes, LuaJIT, Mono,
// Flutter) without calling mprotect between code patches:
//   1. Persistent RWX mmap arena with in-place code emission + DC CVAU / DSB ISH /
//      IC IVAU / DSB ISH / ISB cache maintenance.
//   2. Hot-loop execution (50 calls) to ensure kLiteTranslated caching + chaining,
//      followed by in-place overwrite at the exact same address and immediate
//      execution of the new machine code (no stale cached translation).
//   3. Repeated in-place multi-patch SMC stress loop.
//   4. V8/Mono-style PROT_NONE guard-page SIGSEGV trap inside the JIT buffer
//      that redirects uc_mcontext.pc to a recovery epilogue in the JIT buffer.

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

namespace {

constexpr size_t kPageSize = 4096;

// ARM64 machine-word encodings (verified against ARM ARM):
//   ADD W0, W0, #imm12        : 0x11000000 | (imm12 << 10)
//   ADD W0, W0, W0, LSL #2    : 0x0B000800  -> (x << 2) + x == 5 * x
//   LDR W0, [X0]              : 0xB9400000
//   MOVZ W0, #0x1337          : 0x528266E0
//   RET                       : 0xD65F03C0
constexpr uint32_t kInsnAddW0Imm7 = 0x11001C00u;     // add w0, w0, #7
constexpr uint32_t kInsnAddW0Lsl2 = 0x0B000800u;     // add w0, w0, w0, lsl #2
constexpr uint32_t kInsnLdrW0X0 = 0xB9400000u;       // ldr w0, [x0]
constexpr uint32_t kInsnMovzW0Recovery = 0x528266E0u;  // movz w0, #0x1337
constexpr uint32_t kInsnRet = 0xD65F03C0u;           // ret

constexpr int kRecoverySentinel = 0x1337;

constexpr uint32_t EncodeAddW0Imm(uint32_t imm12) {
  return 0x11000000u | ((imm12 & 0xfffu) << 10);
}

static inline void FlushIcacheLine(void* addr) {
#if defined(__aarch64__)
  asm volatile(
      "dc cvau, %0\n"
      "dsb ish\n"
      "ic ivau, %0\n"
      "dsb ish\n"
      "isb\n"
      :
      : "r"(addr)
      : "memory");
#else
  (void)addr;
#endif
}

using JitIntFn = int (*)(int);
using JitLoadFn = int (*)(const volatile uint32_t*);

__attribute__((noinline)) int InvokeJitInt(JitIntFn fn, int x) {
#if defined(__aarch64__)
  asm volatile("" : "+r"(fn), "+r"(x) : : "memory");
#endif
  return fn(x);
}

__attribute__((noinline)) int InvokeJitLoad(JitLoadFn fn, const volatile uint32_t* ptr) {
#if defined(__aarch64__)
  asm volatile("" : "+r"(fn), "+r"(ptr) : : "memory");
#endif
  return fn(ptr);
}

volatile sig_atomic_t g_trap_count = 0;
volatile sig_atomic_t g_trap_pc_mismatch = 0;
volatile sig_atomic_t g_trap_addr_mismatch = 0;
uintptr_t g_expected_fault_pc = 0;
uintptr_t g_recovery_epilogue_pc = 0;
void* g_guard_page = nullptr;

void GuardPageSigsegvHandler(int sig, siginfo_t* info, void* uctx_void) {
  if (sig != SIGSEGV || info == nullptr || uctx_void == nullptr) {
    _exit(99);
  }
#if defined(__aarch64__)
  auto* uctx = static_cast<ucontext_t*>(uctx_void);
  if (static_cast<uintptr_t>(uctx->uc_mcontext.pc) != g_expected_fault_pc) {
    g_trap_pc_mismatch = 1;
  }
  if (info->si_addr != g_guard_page) {
    g_trap_addr_mismatch = 1;
  }
  g_trap_count = g_trap_count + 1;
  uctx->uc_mcontext.pc = static_cast<unsigned long long>(g_recovery_epilogue_pc);
#else
  (void)uctx_void;
  _exit(98);
#endif
}

bool TestInPlaceSmc(uint8_t* rwx_page) {
  auto* code = reinterpret_cast<uint32_t*>(rwx_page);
  auto jit_fn = reinterpret_cast<JitIntFn>(rwx_page);

  // Phase 1: emit `int jit_fn(int x) { return x + 7; }`
  code[0] = kInsnAddW0Imm7;
  code[1] = kInsnRet;
  FlushIcacheLine(rwx_page);

  // Execute 50 times to guarantee kLiteTranslated caching + dispatch chaining.
  for (int i = 0; i < 50; ++i) {
    int res = InvokeJitInt(jit_fn, 10);
    if (res != 17) {
      std::fprintf(stderr, "FAIL[phase1 iter=%d]: expected 17, got %d\n", i, res);
      return false;
    }
  }

  // Phase 2: overwrite the EXACT SAME address in-place (ZERO mprotect syscalls!)
  // with `int jit_fn(int x) { return (x << 2) + x; }` -> 50 for x = 10.
  code[0] = kInsnAddW0Lsl2;
  code[1] = kInsnRet;
  FlushIcacheLine(rwx_page);

  int patched = InvokeJitInt(jit_fn, 10);
  if (patched != 50) {
    std::fprintf(stderr, "FAIL[phase2 immediate]: expected 50 (fresh SMC), got %d (stale?)\n",
                 patched);
    return false;
  }

  // Run another 50 calls to verify the re-translated version caches cleanly too.
  for (int i = 0; i < 50; ++i) {
    int res = InvokeJitInt(jit_fn, 10);
    if (res != 50) {
      std::fprintf(stderr, "FAIL[phase2 iter=%d]: expected 50, got %d\n", i, res);
      return false;
    }
  }

  // Phase 3: repeated in-place SMC re-patching stress loop (zero mprotect).
  for (uint32_t k = 1; k <= 12; ++k) {
    code[0] = EncodeAddW0Imm(k * 3);
    code[1] = kInsnRet;
    // Also exercise unaligned VA inside the same 64-byte cacheline (+4).
    FlushIcacheLine(rwx_page + ((k & 1u) ? 4u : 0u));
    const int expected = 10 + static_cast<int>(k * 3);
    for (int iter = 0; iter < 20; ++iter) {
      int res = InvokeJitInt(jit_fn, 10);
      if (res != expected) {
        std::fprintf(stderr, "FAIL[phase3 patch=%u iter=%d]: expected %d, got %d\n", k, iter,
                     expected, res);
        return false;
      }
    }
  }

  return true;
}

bool TestGuardPageTrapHandler(uint8_t* rwx_page) {
  void* guard = mmap(nullptr, kPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (guard == MAP_FAILED) {
    std::perror("mmap(PROT_NONE guard)");
    return false;
  }

  // Place trap stub on a separate 64-byte cache line (+64) inside the RWX page.
  uint8_t* stub_base = rwx_page + 64;
  auto* stub = reinterpret_cast<uint32_t*>(stub_base);
  stub[0] = kInsnLdrW0X0;         // +0x00: deliberate load (faults on PROT_NONE)
  stub[1] = kInsnRet;             // +0x04: normal return
  stub[2] = kInsnMovzW0Recovery;  // +0x08: recovery epilogue -> return 0x1337
  stub[3] = kInsnRet;             // +0x0C: recovery return
  FlushIcacheLine(stub_base);

  auto trap_fn = reinterpret_cast<JitLoadFn>(stub_base);

  // Warm up trap_fn on a valid word first so it is definitely kLiteTranslated
  // before the deliberate SIGSEGV trap fires.
  volatile uint32_t valid_word = 0x42u;
  for (int i = 0; i < 10; ++i) {
    int ok_val = InvokeJitLoad(trap_fn, &valid_word);
    if (ok_val != 0x42) {
      std::fprintf(stderr, "FAIL[trap warmup iter=%d]: expected 0x42, got 0x%x\n", i, ok_val);
      munmap(guard, kPageSize);
      return false;
    }
  }

  g_guard_page = guard;
  g_expected_fault_pc = reinterpret_cast<uintptr_t>(&stub[0]);
  g_recovery_epilogue_pc = reinterpret_cast<uintptr_t>(&stub[2]);
  g_trap_count = 0;
  g_trap_pc_mismatch = 0;
  g_trap_addr_mismatch = 0;

  struct sigaction sa {};
  struct sigaction old_sa {};
  sa.sa_sigaction = GuardPageSigsegvHandler;
  sa.sa_flags = SA_SIGINFO;
  sigemptyset(&sa.sa_mask);
  if (sigaction(SIGSEGV, &sa, &old_sa) != 0) {
    std::perror("sigaction(SIGSEGV)");
    munmap(guard, kPageSize);
    return false;
  }

  const auto* guard_ptr = static_cast<const volatile uint32_t*>(guard);
  constexpr int kNumTraps = 5;
  for (int i = 0; i < kNumTraps; ++i) {
    int res = InvokeJitLoad(trap_fn, guard_ptr);
    if (res != kRecoverySentinel) {
      std::fprintf(stderr, "FAIL[trap iter=%d]: expected recovery 0x%x, got 0x%x\n", i,
                   kRecoverySentinel, res);
      sigaction(SIGSEGV, &old_sa, nullptr);
      munmap(guard, kPageSize);
      return false;
    }
  }

  sigaction(SIGSEGV, &old_sa, nullptr);
  munmap(guard, kPageSize);

  if (g_trap_count != kNumTraps) {
    std::fprintf(stderr, "FAIL[trap count]: expected %d, got %d\n", kNumTraps,
                 static_cast<int>(g_trap_count));
    return false;
  }
  if (g_trap_pc_mismatch != 0) {
    std::fprintf(stderr, "FAIL[trap pc]: uc_mcontext.pc did not match faulting LDR PC\n");
    return false;
  }
  if (g_trap_addr_mismatch != 0) {
    std::fprintf(stderr, "FAIL[trap si_addr]: siginfo si_addr did not match PROT_NONE guard page\n");
    return false;
  }

  return true;
}

}  // namespace

int main() {
  void* page = mmap(nullptr, kPageSize, PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (page == MAP_FAILED) {
    std::perror("mmap(RWX)");
    return 1;
  }

  auto* rwx = static_cast<uint8_t*>(page);
  bool ok = TestInPlaceSmc(rwx) && TestGuardPageTrapHandler(rwx);
  munmap(page, kPageSize);

  if (!ok) {
    return 1;
  }
  std::printf("PASS: guest_minijit_smc_test_arm64 (IC IVAU/ISB SMC + guard-page SIGSEGV recovery)\n");
  return 0;
}
