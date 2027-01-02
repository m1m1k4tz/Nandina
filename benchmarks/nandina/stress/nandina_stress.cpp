// Standalone Android NDK C++17 stress-test harness for ARM64-to-RISC-V64
// NativeBridge validation (Project Nandina).
//
// Tests:
//   1. JIT / W^X: anonymous RW->RX mprotect transition and memfd_create
//      dual-mapping, executing a runtime-emitted ARM64 loop 10M times.
//   2. Signal & Fault Handling: SA_SIGINFO SIGSEGV handler catching PROT_NONE
//      page writes, flipping permissions to RW, and resuming cleanly.
//   3. Thread & futex Contention: 8 threads performing rapid atomic/futex
//      lock-unlock cycles and cross-thread wakeups (LDAR/STLR ordering).
//   4. NEON Vector Kernel: 4x4 matrix multiply and FIR filter using
//      <arm_neon.h> intrinsics (vmlaq_f32, vld1q_f32) vs scalar reference.

#if defined(__aarch64__) || defined(__arm64__)
#define NANDINA_STRESS_ARM64 1
#include <arm_neon.h>
#elif defined(__riscv) && (__riscv_xlen == 64)
#define NANDINA_STRESS_RV64 1
#if defined(__riscv_vector)
#include <riscv_vector.h>
#endif
#else
#error "nandina_stress must be compiled for aarch64/arm64-v8a or riscv64"
#endif
#include <errno.h>
#include <linux/futex.h>
#include <linux/memfd.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <vector>

namespace {

using SteadyClock = std::chrono::steady_clock;

uint64_t ElapsedNs(SteadyClock::time_point start, SteadyClock::time_point end) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
}

void FlushInstructionCache(void* addr, size_t size) {
  char* begin = static_cast<char*>(addr);
  __builtin___clear_cache(begin, begin + size);
#if defined(NANDINA_STRESS_ARM64)
  __asm__ volatile("dsb ish\n\tisb" ::: "memory");
#elif defined(NANDINA_STRESS_RV64)
  __asm__ volatile("fence.i" ::: "memory");
#endif
}

struct TestResult {
  const char* name;
  bool passed;
  uint64_t elapsed_ns;
};

void PrintResult(const TestResult& r, const char* detail = nullptr) {
  if (detail != nullptr) {
    printf("[%s] %-34s %12llu ns  (%s)\n",
           r.passed ? "PASS" : "FAIL",
           r.name,
           static_cast<unsigned long long>(r.elapsed_ns),
           detail);
  } else {
    printf("[%s] %-34s %12llu ns\n",
           r.passed ? "PASS" : "FAIL",
           r.name,
           static_cast<unsigned long long>(r.elapsed_ns));
  }
}

// ============================================================================
// 1. JIT / W^X (mprotect RW->RX and memfd_create dual-mapping)
// ============================================================================

using JitLoopFn = uint64_t (*)(uint64_t iterations, uint64_t seed);

#if defined(NANDINA_STRESS_ARM64)
// Emits:
//   loop:
//     add  x1, x1, x0           ; 0x8B000021
//     eor  x1, x1, x1, lsr #3   ; 0xCA410C21
//     subs x0, x0, #1           ; 0xF1000400
//     b.ne loop                 ; 0x54FFFFA1
//     mov  x0, x1               ; 0xAA0103E0
//     ret                       ; 0xD65F03C0
constexpr std::array<uint32_t, 6> kJitLoopCode = {
    0x8B000021u,  // add  x1, x1, x0
    0xCA410C21u,  // eor  x1, x1, x1, lsr #3
    0xF1000400u,  // subs x0, x0, #1
    0x54FFFFA1u,  // b.ne -12
    0xAA0103E0u,  // mov  x0, x1
    0xD65F03C0u,  // ret
};
#elif defined(NANDINA_STRESS_RV64)
// Emits equivalent RV64I loop (LP64 ABI: a0=iterations, a1=seed, return a0):
//   loop:
//     add  a1, a1, a0           ; 0x00A585B3
//     srli t0, a1, 3            ; 0x0035D293
//     xor  a1, a1, t0           ; 0x0055C5B3
//     addi a0, a0, -1           ; 0xFFF50513
//     bne  a0, zero, loop       ; 0xFE0518E3 (-16)
//     mv   a0, a1               ; 0x00058513
//     ret                       ; 0x00008067
constexpr std::array<uint32_t, 7> kJitLoopCode = {
    0x00A585B3u,  // add  a1, a1, a0
    0x0035D293u,  // srli t0, a1, 3
    0x0055C5B3u,  // xor  a1, a1, t0
    0xFFF50513u,  // addi a0, a0, -1
    0xFE0518E3u,  // bne  a0, zero, -16
    0x00058513u,  // mv   a0, a1
    0x00008067u,  // ret
};
#endif

uint64_t ComputeExpectedJitResult(uint64_t iterations, uint64_t seed) {
  uint64_t acc = seed;
  for (uint64_t i = iterations; i > 0; --i) {
    acc += i;
    acc ^= (acc >> 3);
  }
  return acc;
}

int CreateMemfd(const char* name) {
  return static_cast<int>(syscall(SYS_memfd_create, name, MFD_CLOEXEC));
}

TestResult RunJitWxMprotectTest() {
  constexpr uint64_t kIterations = 10'000'000ULL;
  constexpr uint64_t kSeed = 0x123456789ABCDEF0ULL;
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  void* buf = mmap(nullptr, page_size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (buf == MAP_FAILED) {
    perror("mmap(RW)");
    return {"jit_wx_mprotect_10m", false, 0};
  }

  memcpy(buf, kJitLoopCode.data(), sizeof(kJitLoopCode));
  if (mprotect(buf, page_size, PROT_READ | PROT_EXEC) != 0) {
    perror("mprotect(RX)");
    munmap(buf, page_size);
    return {"jit_wx_mprotect_10m", false, 0};
  }
  FlushInstructionCache(buf, sizeof(kJitLoopCode));

  auto fn = reinterpret_cast<JitLoopFn>(buf);
  const auto t0 = SteadyClock::now();
  const uint64_t got = fn(kIterations, kSeed);
  const auto t1 = SteadyClock::now();

  munmap(buf, page_size);

  const uint64_t expected = ComputeExpectedJitResult(kIterations, kSeed);
  const bool ok = (got == expected);
  const uint64_t ns = ElapsedNs(t0, t1);
  char detail[128];
  snprintf(detail, sizeof(detail),
           "%.2f ns/iter, got=0x%016llx%s",
           static_cast<double>(ns) / static_cast<double>(kIterations),
           static_cast<unsigned long long>(got),
           ok ? "" : " MISMATCH");
  TestResult r{"jit_wx_mprotect_10m", ok, ns};
  PrintResult(r, detail);
  return r;
}

TestResult RunJitWxMemfdDualMapTest() {
  constexpr uint64_t kIterations = 10'000'000ULL;
  constexpr uint64_t kSeed = 0x0FEDCBA987654321ULL;
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));

  const int fd = CreateMemfd("nandina_jit_wx");
  if (fd < 0) {
    perror("memfd_create");
    return {"jit_wx_memfd_dualmap_10m", false, 0};
  }
  if (ftruncate(fd, static_cast<off_t>(page_size)) != 0) {
    perror("ftruncate(memfd)");
    close(fd);
    return {"jit_wx_memfd_dualmap_10m", false, 0};
  }

  void* rw_map = mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  void* rx_map = mmap(nullptr, page_size, PROT_READ | PROT_EXEC, MAP_SHARED, fd, 0);
  close(fd);
  if (rw_map == MAP_FAILED || rx_map == MAP_FAILED) {
    perror("mmap(memfd dual)");
    if (rw_map != MAP_FAILED) munmap(rw_map, page_size);
    if (rx_map != MAP_FAILED) munmap(rx_map, page_size);
    return {"jit_wx_memfd_dualmap_10m", false, 0};
  }

  // Emit into RW alias, execute from RX alias (classic W^X dual-mapping).
  memcpy(rw_map, kJitLoopCode.data(), sizeof(kJitLoopCode));
  FlushInstructionCache(rx_map, sizeof(kJitLoopCode));

  auto fn = reinterpret_cast<JitLoopFn>(rx_map);
  const auto t0 = SteadyClock::now();
  const uint64_t got = fn(kIterations, kSeed);
  const auto t1 = SteadyClock::now();

  munmap(rx_map, page_size);
  munmap(rw_map, page_size);

  const uint64_t expected = ComputeExpectedJitResult(kIterations, kSeed);
  const bool ok = (got == expected);
  const uint64_t ns = ElapsedNs(t0, t1);
  char detail[128];
  snprintf(detail, sizeof(detail),
           "%.2f ns/iter, got=0x%016llx%s",
           static_cast<double>(ns) / static_cast<double>(kIterations),
           static_cast<unsigned long long>(got),
           ok ? "" : " MISMATCH");
  TestResult r{"jit_wx_memfd_dualmap_10m", ok, ns};
  PrintResult(r, detail);
  return r;
}

// ============================================================================
// 2. Signal & Fault Handling (SIGSEGV on PROT_NONE page writes)
// ============================================================================

struct FaultContext {
  uintptr_t base_addr = 0;
  size_t length = 0;
  size_t page_size = 0;
  std::atomic<uint32_t> fault_count{0};
  std::atomic<bool> unexpected_fault{false};
};

FaultContext g_fault_ctx;

void SigsegvProtectHandler(int /*sig*/, siginfo_t* info, void* /*ucontext*/) {
  if (info == nullptr) {
    g_fault_ctx.unexpected_fault.store(true, std::memory_order_relaxed);
    return;
  }
  const uintptr_t fault_addr = reinterpret_cast<uintptr_t>(info->si_addr);
  if (fault_addr < g_fault_ctx.base_addr ||
      fault_addr >= g_fault_ctx.base_addr + g_fault_ctx.length) {
    g_fault_ctx.unexpected_fault.store(true, std::memory_order_relaxed);
    _exit(139);
  }

  const uintptr_t page_addr = fault_addr & ~(g_fault_ctx.page_size - 1);
  if (mprotect(reinterpret_cast<void*>(page_addr),
               g_fault_ctx.page_size,
               PROT_READ | PROT_WRITE) != 0) {
    g_fault_ctx.unexpected_fault.store(true, std::memory_order_relaxed);
    _exit(139);
  }
  g_fault_ctx.fault_count.fetch_add(1, std::memory_order_relaxed);
}

TestResult RunSigsegvProtNoneTest() {
  constexpr size_t kNumPages = 16;
  constexpr size_t kRounds = 64;
  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const size_t total_size = kNumPages * page_size;

  void* region = mmap(nullptr, total_size, PROT_NONE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (region == MAP_FAILED) {
    perror("mmap(PROT_NONE)");
    return {"sigsegv_prot_none_recovery", false, 0};
  }

  g_fault_ctx.base_addr = reinterpret_cast<uintptr_t>(region);
  g_fault_ctx.length = total_size;
  g_fault_ctx.page_size = page_size;
  g_fault_ctx.fault_count.store(0, std::memory_order_relaxed);
  g_fault_ctx.unexpected_fault.store(false, std::memory_order_relaxed);

  struct sigaction sa;
  memset(&sa, 0, sizeof(sa));
  sa.sa_sigaction = SigsegvProtectHandler;
  sa.sa_flags = SA_SIGINFO;
  sigemptyset(&sa.sa_mask);

  struct sigaction old_sa;
  if (sigaction(SIGSEGV, &sa, &old_sa) != 0) {
    perror("sigaction(SIGSEGV)");
    munmap(region, total_size);
    return {"sigsegv_prot_none_recovery", false, 0};
  }

  bool values_ok = true;
  const auto t0 = SteadyClock::now();
  for (size_t round = 0; round < kRounds; ++round) {
    if (mprotect(region, total_size, PROT_NONE) != 0) {
      perror("mprotect(PROT_NONE)");
      values_ok = false;
      break;
    }
    for (size_t p = 0; p < kNumPages; ++p) {
      volatile uint64_t* slot = reinterpret_cast<volatile uint64_t*>(
          static_cast<uint8_t*>(region) + p * page_size);
      const uint64_t expected =
          0xCAFE000000000000ULL ^ (static_cast<uint64_t>(round) << 16) ^ p;
      *slot = expected;
      if (*slot != expected) {
        values_ok = false;
      }
    }
  }
  const auto t1 = SteadyClock::now();

  sigaction(SIGSEGV, &old_sa, nullptr);
  munmap(region, total_size);

  const uint32_t expected_faults = static_cast<uint32_t>(kNumPages * kRounds);
  const uint32_t actual_faults = g_fault_ctx.fault_count.load(std::memory_order_relaxed);
  const bool ok = values_ok &&
                  !g_fault_ctx.unexpected_fault.load(std::memory_order_relaxed) &&
                  (actual_faults == expected_faults);
  const uint64_t ns = ElapsedNs(t0, t1);
  char detail[128];
  snprintf(detail, sizeof(detail),
           "faults=%u/%u, %.1f ns/fault",
           actual_faults,
           expected_faults,
           actual_faults > 0
               ? static_cast<double>(ns) / static_cast<double>(actual_faults)
               : 0.0);
  TestResult r{"sigsegv_prot_none_recovery", ok, ns};
  PrintResult(r, detail);
  return r;
}

// ============================================================================
// 3. Thread & futex Contention (8 threads, LDAR/STLR ordering & wakeups)
// ============================================================================

int FutexWait(std::atomic<uint32_t>* word, uint32_t expected) {
  return static_cast<int>(syscall(SYS_futex,
                                  reinterpret_cast<uint32_t*>(word),
                                  FUTEX_WAIT_PRIVATE,
                                  expected,
                                  nullptr,
                                  nullptr,
                                  0));
}

int FutexWake(std::atomic<uint32_t>* word, int count) {
  return static_cast<int>(syscall(SYS_futex,
                                  reinterpret_cast<uint32_t*>(word),
                                  FUTEX_WAKE_PRIVATE,
                                  count,
                                  nullptr,
                                  nullptr,
                                  0));
}

// Minimal 3-state futex mutex exercising acquire/release atomics (LDAR/STLR).
class FutexMutex {
 public:
  void Lock() {
    uint32_t expected = 0;
    if (state_.compare_exchange_strong(expected, 1,
                                       std::memory_order_acquire,
                                       std::memory_order_relaxed)) {
      return;
    }
    do {
      if (expected == 2 ||
          state_.compare_exchange_strong(expected, 2,
                                         std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
        FutexWait(&state_, 2);
      }
      expected = 0;
    } while (!state_.compare_exchange_strong(expected, 2,
                                             std::memory_order_acquire,
                                             std::memory_order_relaxed));
  }

  void Unlock() {
    if (state_.fetch_sub(1, std::memory_order_release) != 1) {
      state_.store(0, std::memory_order_release);
      FutexWake(&state_, 1);
    }
  }

 private:
  // 0 = unlocked, 1 = locked (no waiters), 2 = locked (possible waiters).
  std::atomic<uint32_t> state_{0};
};

TestResult RunThreadFutexContentionTest() {
  constexpr size_t kNumThreads = 8;
  constexpr uint64_t kItersPerThread = 25'000ULL;
  constexpr uint64_t kWakeupRounds = 200ULL;

  FutexMutex mutex;
  uint64_t protected_counter = 0;
  uint64_t protected_checksum = 0;

  // Cross-thread futex relay token (0..kNumThreads-1).
  std::atomic<uint32_t> relay_turn{0};
  std::atomic<uint64_t> relay_payload{0};
  std::atomic<uint32_t> relay_errors{0};

  // Barrier to maximize contention right at start.
  std::atomic<uint32_t> ready{0};
  std::atomic<uint32_t> go{0};

  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);

  const auto t0 = SteadyClock::now();
  for (size_t tid = 0; tid < kNumThreads; ++tid) {
    threads.emplace_back([&, tid]() {
      if (ready.fetch_add(1, std::memory_order_release) + 1 == kNumThreads) {
        go.store(1, std::memory_order_release);
        FutexWake(&go, static_cast<int>(kNumThreads));
      } else {
        while (go.load(std::memory_order_acquire) == 0) {
          FutexWait(&go, 0);
        }
      }

      // Phase A: rapid mutex lock/unlock contention.
      for (uint64_t i = 0; i < kItersPerThread; ++i) {
        mutex.Lock();
        const uint64_t v = protected_counter;
        protected_counter = v + 1;
        protected_checksum ^= (v + 1 + tid);
        mutex.Unlock();
      }

      // Phase B: strict cross-thread futex wakeup ring verifying release/acquire.
      for (uint64_t r = 0; r < kWakeupRounds; ++r) {
        const uint32_t my_turn = static_cast<uint32_t>(tid);
        uint32_t cur = relay_turn.load(std::memory_order_acquire);
        while (cur != my_turn) {
          FutexWait(&relay_turn, cur);
          cur = relay_turn.load(std::memory_order_acquire);
        }
        const uint64_t expected_payload = r * kNumThreads + tid;
        if (relay_payload.load(std::memory_order_relaxed) != expected_payload) {
          relay_errors.fetch_add(1, std::memory_order_relaxed);
        }
        relay_payload.store(expected_payload + 1, std::memory_order_release);
        const uint32_t next_turn = static_cast<uint32_t>((tid + 1) % kNumThreads);
        relay_turn.store(next_turn, std::memory_order_release);
        FutexWake(&relay_turn, static_cast<int>(kNumThreads));
      }
    });
  }

  for (auto& t : threads) {
    t.join();
  }
  const auto t1 = SteadyClock::now();

  const uint64_t expected_counter = kNumThreads * kItersPerThread;
  const uint64_t expected_relay = kNumThreads * kWakeupRounds;
  const bool ok = (protected_counter == expected_counter) &&
                  (relay_payload.load(std::memory_order_relaxed) == expected_relay) &&
                  (relay_errors.load(std::memory_order_relaxed) == 0);
  const uint64_t ns = ElapsedNs(t0, t1);
  char detail[128];
  snprintf(detail, sizeof(detail),
           "locks=%llu/%llu, relay=%llu/%llu, err=%u",
           static_cast<unsigned long long>(protected_counter),
           static_cast<unsigned long long>(expected_counter),
           static_cast<unsigned long long>(relay_payload.load(std::memory_order_relaxed)),
           static_cast<unsigned long long>(expected_relay),
           relay_errors.load(std::memory_order_relaxed));
  TestResult r{"thread_futex_8t_contention", ok, ns};
  PrintResult(r, detail);
  return r;
}

// ============================================================================
// 4. NEON Vector Kernel (4x4 Matrix Multiply + FIR Filter)
// ============================================================================

void MatMul4x4Scalar(const float* a, const float* b, float* c) {
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 4; ++col) {
      float sum = 0.0f;
      for (int k = 0; k < 4; ++k) {
        sum += a[row * 4 + k] * b[k * 4 + col];
      }
      c[row * 4 + col] = sum;
    }
  }
}

#if defined(NANDINA_STRESS_ARM64)
void MatMul4x4Neon(const float* a, const float* b, float* c) {
  const float32x4_t b0 = vld1q_f32(&b[0]);
  const float32x4_t b1 = vld1q_f32(&b[4]);
  const float32x4_t b2 = vld1q_f32(&b[8]);
  const float32x4_t b3 = vld1q_f32(&b[12]);

  for (int row = 0; row < 4; ++row) {
    const float* ar = &a[row * 4];
    float32x4_t acc = vmulq_n_f32(b0, ar[0]);
    acc = vmlaq_n_f32(acc, b1, ar[1]);
    acc = vmlaq_n_f32(acc, b2, ar[2]);
    acc = vmlaq_n_f32(acc, b3, ar[3]);
    vst1q_f32(&c[row * 4], acc);
  }
}
#elif defined(NANDINA_STRESS_RV64) && defined(__riscv_vector)
void MatMul4x4Neon(const float* a, const float* b, float* c) {
  const size_t vl = __riscv_vsetvl_e32m1(4);
  const vfloat32m1_t b0 = __riscv_vle32_v_f32m1(&b[0], vl);
  const vfloat32m1_t b1 = __riscv_vle32_v_f32m1(&b[4], vl);
  const vfloat32m1_t b2 = __riscv_vle32_v_f32m1(&b[8], vl);
  const vfloat32m1_t b3 = __riscv_vle32_v_f32m1(&b[12], vl);

  for (int row = 0; row < 4; ++row) {
    const float* ar = &a[row * 4];
    vfloat32m1_t acc = __riscv_vfmul_vf_f32m1(b0, ar[0], vl);
    acc = __riscv_vfmacc_vf_f32m1(acc, ar[1], b1, vl);
    acc = __riscv_vfmacc_vf_f32m1(acc, ar[2], b2, vl);
    acc = __riscv_vfmacc_vf_f32m1(acc, ar[3], b3, vl);
    __riscv_vse32_v_f32m1(&c[row * 4], acc, vl);
  }
}
#else
void MatMul4x4Neon(const float* a, const float* b, float* c) {
  MatMul4x4Scalar(a, b, c);
}
#endif

void FirFilterScalar(const float* input,
                     const float* coeffs,
                     size_t num_samples,
                     size_t num_taps,
                     float* output) {
  for (size_t i = 0; i < num_samples; ++i) {
    float sum = 0.0f;
    for (size_t t = 0; t < num_taps; ++t) {
      sum += input[i + t] * coeffs[t];
    }
    output[i] = sum;
  }
}

#if defined(NANDINA_STRESS_ARM64)
void FirFilterNeon(const float* input,
                   const float* coeffs,
                   size_t num_samples,
                   size_t num_taps,
                   float* output) {
  size_t i = 0;
  for (; i + 4 <= num_samples; i += 4) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (size_t t = 0; t < num_taps; ++t) {
      const float32x4_t x = vld1q_f32(&input[i + t]);
      const float32x4_t c = vdupq_n_f32(coeffs[t]);
      acc = vmlaq_f32(acc, x, c);
    }
    vst1q_f32(&output[i], acc);
  }
  for (; i < num_samples; ++i) {
    float sum = 0.0f;
    for (size_t t = 0; t < num_taps; ++t) {
      sum += input[i + t] * coeffs[t];
    }
    output[i] = sum;
  }
}
#elif defined(NANDINA_STRESS_RV64) && defined(__riscv_vector)
void FirFilterNeon(const float* input,
                   const float* coeffs,
                   size_t num_samples,
                   size_t num_taps,
                   float* output) {
  for (size_t i = 0; i < num_samples;) {
    const size_t vl = __riscv_vsetvl_e32m1(num_samples - i);
    vfloat32m1_t acc = __riscv_vfmv_v_f_f32m1(0.0f, vl);
    for (size_t t = 0; t < num_taps; ++t) {
      const vfloat32m1_t x = __riscv_vle32_v_f32m1(&input[i + t], vl);
      acc = __riscv_vfmacc_vf_f32m1(acc, coeffs[t], x, vl);
    }
    __riscv_vse32_v_f32m1(&output[i], acc, vl);
    i += vl;
  }
}
#else
void FirFilterNeon(const float* input,
                   const float* coeffs,
                   size_t num_samples,
                   size_t num_taps,
                   float* output) {
  FirFilterScalar(input, coeffs, num_samples, num_taps, output);
}
#endif

TestResult RunNeonKernelTest() {
  constexpr size_t kMatIters = 100'000;
  constexpr size_t kNumSamples = 1024;
  constexpr size_t kNumTaps = 32;
  constexpr size_t kFirIters = 200;
  constexpr float kEpsilon = 1e-4f;

  alignas(16) float a[16];
  alignas(16) float b[16];
  alignas(16) float c_ref[16];
  alignas(16) float c_neon[16];

  for (int i = 0; i < 16; ++i) {
    a[i] = static_cast<float>((i * 7 + 3) % 13) * 0.25f - 1.5f;
    b[i] = static_cast<float>((i * 5 + 1) % 11) * 0.375f - 1.25f;
  }

  std::vector<float> input(kNumSamples + kNumTaps);
  std::vector<float> coeffs(kNumTaps);
  std::vector<float> out_ref(kNumSamples);
  std::vector<float> out_neon(kNumSamples);

  for (size_t i = 0; i < input.size(); ++i) {
    input[i] = std::sin(static_cast<float>(i) * 0.05f) * 2.0f;
  }
  for (size_t t = 0; t < kNumTaps; ++t) {
    coeffs[t] = (t % 2 == 0 ? 1.0f : -1.0f) / static_cast<float>(t + 4);
  }

  const auto ts0 = SteadyClock::now();
  for (size_t iter = 0; iter < kMatIters; ++iter) {
    MatMul4x4Scalar(a, b, c_ref);
  }
  for (size_t iter = 0; iter < kFirIters; ++iter) {
    FirFilterScalar(input.data(), coeffs.data(), kNumSamples, kNumTaps, out_ref.data());
  }
  const auto ts1 = SteadyClock::now();

  const auto tn0 = SteadyClock::now();
  for (size_t iter = 0; iter < kMatIters; ++iter) {
    MatMul4x4Neon(a, b, c_neon);
  }
  for (size_t iter = 0; iter < kFirIters; ++iter) {
    FirFilterNeon(input.data(), coeffs.data(), kNumSamples, kNumTaps, out_neon.data());
  }
  const auto tn1 = SteadyClock::now();

  float max_mat_err = 0.0f;
  for (int i = 0; i < 16; ++i) {
    const float err = std::fabs(c_neon[i] - c_ref[i]);
    if (err > max_mat_err) max_mat_err = err;
  }

  float max_fir_err = 0.0f;
  for (size_t i = 0; i < kNumSamples; ++i) {
    const float err = std::fabs(out_neon[i] - out_ref[i]);
    if (err > max_fir_err) max_fir_err = err;
  }

  const bool ok = (max_mat_err <= kEpsilon) && (max_fir_err <= kEpsilon);
  const uint64_t scalar_ns = ElapsedNs(ts0, ts1);
  const uint64_t neon_ns = ElapsedNs(tn0, tn1);
  char detail[160];
  snprintf(detail, sizeof(detail),
           "mat_err=%.2e, fir_err=%.2e, scalar=%llu ns (%.2fx)",
           max_mat_err,
           max_fir_err,
           static_cast<unsigned long long>(scalar_ns),
           neon_ns > 0
               ? static_cast<double>(scalar_ns) / static_cast<double>(neon_ns)
               : 0.0);
  TestResult r{"neon_matmul4x4_fir_f32", ok, neon_ns};
  PrintResult(r, detail);
  return r;
}

}  // namespace

int main() {
#if defined(NANDINA_STRESS_ARM64)
  printf("=== Nandina Android NDK Stress-Test Harness (aarch64) ===\n");
#elif defined(NANDINA_STRESS_RV64) && defined(__riscv_vector)
  printf("=== Nandina Native Baseline Stress-Test Harness (riscv64 + RVV 1.0) ===\n");
#elif defined(NANDINA_STRESS_RV64)
  printf("=== Nandina Native Baseline Stress-Test Harness (riscv64 scalar) ===\n");
#endif
  printf("page_size=%ld\n\n", sysconf(_SC_PAGESIZE));

  const std::array<TestResult, 5> results = {
      RunJitWxMprotectTest(),
      RunJitWxMemfdDualMapTest(),
      RunSigsegvProtNoneTest(),
      RunThreadFutexContentionTest(),
      RunNeonKernelTest(),
  };

  size_t passed = 0;
  for (const auto& r : results) {
    if (r.passed) ++passed;
  }

  printf("\nSummary: %zu/%zu tests passed.\n", passed, results.size());
  return passed == results.size() ? 0 : 1;
}
