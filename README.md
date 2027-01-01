# Project Nandina (`libnandina.so`)

**ARM64 (`arm64-v8a`) → RISC-V64 (`rv64gcv_zba_zbb`) Android NativeBridge and single-pass DynaRec.**

Project Nandina enables unmodified 64-bit ARM (`arm64-v8a`) Android applications, JNI libraries, and static/dynamic Linux ELF executables to run on 64-bit RISC-V (`riscv64`) Android devices and Linux hosts. Forked from Digitalis / AOSP Berberis (`android16`), Nandina is licensed under **Apache-2.0** with zero GPL/LGPL dependencies.

---

## Architecture

Nandina pairs a bit-exact Tier-0 C++ ARM64 interpreter with a single-pass RV64GCV/`Zba`/`Zbb` dynamic recompiler (`lite_translator`), omitting Berberis's x86-only `heavy_optimizer` and `backend` (MachineIR) tiers on `riscv64`.

| Layer | Directory / Target | Responsibilities |
|---|---|---|
| **A64 Decoder & Semantics** | `decoder/` | Shared 32-bit ARM64 decoder driving `SemanticsPlayer<Visitor>` across both execution tiers. |
| **Tier-0 C++ Interpreter** | `interpreter/arm64/` | Full ARM64 reference interpreter with RV64 `frm`/`fflags` FPCR/FPSR synchronization and fault-recovery tables (`faulty_memory_accesses_riscv64.cc`). |
| **RV64GCV Assembler** | `assembler/` | JSON-driven (`gen_asm.py`) `berberis::rv64i::Assembler` covering RV64GC, `Zba`, `Zbb`, `LR`/`SC`/`AMO*`, `fence`/`fence.i`, and RVV 1.0 (`vsetivli`, unit-stride loads/stores, integer/FP vector ops), verified against `llvm-mc`. |
| **Single-Pass DynaRec** | `lite_translator/arm64_to_riscv64/` | Direct A64 → RV64GCV single-pass translator for scalar ALU, branches, loads/stores, atomics, FP, and NEON (RVV 1.0 + scalar/SWAR fallback). Any unimplemented `SemanticsPlayer` callback falls back cleanly to the Tier-0 interpreter per instruction. |
| **Translation Cache & Dispatch** | `runtime_primitives/`, `code_gen_lib/all_to_riscv64/`, `runtime/` | Two-level atomic `TranslationCache` (`kInterpreted` → `kLiteTranslated`), direct/indirect dispatch chaining (`EmitDirectDispatch` / `EmitIndirectDispatch`), pending-signal checks at region exits, `__riscv_flush_icache` coherency, and `WrapGuestFunction` RV64 trampoline stubs. |
| **OS, Signals & Threads** | `guest_os_primitives/`, `kernel_api/arm64/` | Guest thread lifecycle, asm-generic ARM64 ↔ RISC-V64 syscall translation, `mprotect`/`munmap` code-cache invalidation, and RV64 `ucontext_t` ↔ ARM64 `sigcontext` signal marshaling. |
| **NativeBridge, JNI & Proxies** | `native_bridge/`, `jni/`, `proxy_loader/`, `android_api/` | Shared `libnandina.so` exporting `android::NativeBridgeCallbacks NativeBridgeItf`, 229-slot shadow `JNIEnv` / `JavaVM` bridging (AAPCS64 `va_list` `Call*MethodV` → `Call*MethodA` forwarding and `RegisterNatives` guest callback wrapping), 22 NDK proxy libraries (`libberberis_proxy_*`), plus 11 `digitalis_extra_proxy` fast-path trampoline libraries. |

### Locked RV64 Host Register Map

Translated code runs under a fixed, zero-split register convention shared across `runtime_library_riscv64.cc`, `code_gen_lib/all_to_riscv64/`, and `lite_translator/arm64_to_riscv64/`:

| RV64 Register(s) | Role | Notes |
|---|---|---|
| `s0` (`fp`, `x8`) | Pinned `ThreadState*` | Matches `runtime_library_riscv64.cc` entry prologue (`mv fp, a0`). |
| `s1` (`x9`) | Cached guest `TPIDR_EL0` | Kept live across translated regions (`ThreadState::tls`). |
| `s11` (`x27`) | Guest `insn_addr` carrier | Handed between regions and `EmitDirect/IndirectDispatch`. |
| `a0–a7`, `s2–s10` (17 regs) | Block-local LRU GPR cache | Caches ARM64 `x0–x30` / `sp` (`a0–a7` spilled around host helper calls). |
| `t0–t5` (6 regs) | Translator scratch pool | Strict 6-register scratch invariant; no hidden macro-assembler scratch. |
| `t6` (`x31`) | Dispatcher / macro temp | Reserved for `EmitDirect/IndirectDispatch` and long-branch stubs. |
| `sp`, `tp`, `gp`, `ra` | Host-reserved | Host TLS (`tp`) is never clobbered by translated code. |

---

## Standalone Linux Build & Test (CMake + `qemu-riscv64-static`)

Nandina includes a standalone CMake/Ninja harness for cross-compiling on x86_64/arm64 Linux hosts and running under QEMU user-mode emulation without a full AOSP checkout.

### Prerequisites

- `clang` / `clang++` (LLVM 17+ with `riscv64-linux-gnu` sysroot and `lld`)
- `cmake` (≥ 3.24), `ninja-build`, `python3`
- `qemu-riscv64-static` (or `qemu-riscv64`) with RVV 1.0 + `Zba`/`Zbb` support
- `googletest` sources at `/usr/src/googletest` (override with `-DNANDINA_GTEST_DIR=...`)
- Read-only `refs/native_bridge_support` checkout for standalone Android shim headers

### Configure & Build

```bash
cmake -S . -B build-rv64 -G Ninja \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR=riscv64 \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_ASM_COMPILER=clang \
  -DCMAKE_C_COMPILER_TARGET=riscv64-linux-gnu \
  -DCMAKE_CXX_COMPILER_TARGET=riscv64-linux-gnu \
  -DCMAKE_ASM_COMPILER_TARGET=riscv64-linux-gnu \
  -DCMAKE_C_FLAGS="-march=rv64gcv_zba_zbb" \
  -DCMAKE_CXX_FLAGS="-march=rv64gcv_zba_zbb" \
  -DCMAKE_ASM_FLAGS="-march=rv64gcv_zba_zbb" \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld"

cmake --build build-rv64 --target nandina nandina_program_runner_arm64 nandina_host_tests
```

This produces:
- `build-rv64/libnandina.so` — Shared Android NativeBridge library exporting `NativeBridgeItf` and shadow `JNIEnv`
- `build-rv64/nandina_program_runner_arm64` — Standalone ARM64 ELF runner
- `build-rv64/nandina_host_tests` — Phase 1/2/3 unit, assembler, lockstep DynaRec, and `dlopen("libnandina.so")` NativeBridge/JNI test suite

### Run Tests Under QEMU (`rv64gcv_zba_zbb`)

```bash
qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-rv64/nandina_host_tests
```

### Run a Standalone ARM64 Binary

```bash
qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-rv64/nandina_program_runner_arm64 /path/to/arm64_binary [args...]
```

---

## Runtime Configuration Flags

Nandina accepts `NANDINA_*` environment variables (and Android `nandina.*` / `ro.nandina.*` system properties), falling back to legacy `BERBERIS_*` / `berberis.*` / `ro.berberis.*` names when `NANDINA_*` is unset.

| Environment Variable | Android Property | Values / Behavior |
|---|---|---|
| `NANDINA_MODE` (`BERBERIS_MODE`) | `nandina.mode` (`berberis.mode`) | `lite` / `lite-only` (default): single-pass RV64 DynaRec.<br>`interpret-only` / `interpreter`: force Tier-0 C++ interpreter only. |
| `NANDINA_DISABLE_RVV` | — | Set to `1` (or any non-empty value other than `0`) to disable RVV 1.0 vector codegen in `lite_translator/arm64_to_riscv64` and force scalar/SWAR NEON paths (even when `AT_HWCAP` advertises `V` with `vlenb >= 16`). |
| `NANDINA_FLAGS` (`BERBERIS_FLAGS`) | `ro.nandina.flags` (`ro.berberis.flags`) | Comma-separated runtime flags, e.g. `disable-ir-check`, `disable-reg-map`, `verbose-translation`, `accurate-sigsegv`, `top-byte-ignore`, `print-translated-addrs`. |
| `NANDINA_TRACING` (`BERBERIS_TRACING`) | `nandina.tracing` (`berberis.tracing`) | Enable runtime tracing diagnostics. |
| `NANDINA_PROFILING` (`BERBERIS_PROFILING`) | `nandina.profiling` (`berberis.profiling`) | Enable perf/profiling map output for translated regions. |

Example — compare DynaRec vs. Tier-0 interpreter or test without RVV:

```bash
# Force scalar/SWAR NEON path (no RVV 1.0 codegen)
NANDINA_DISABLE_RVV=1 qemu-riscv64-static -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true ./build-rv64/nandina_host_tests

# Force Tier-0 interpreter only
NANDINA_MODE=interpret-only qemu-riscv64-static -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true ./build-rv64/nandina_program_runner_arm64 /path/to/arm64_binary
```

---

## AOSP Integration (`TARGET_ARCH=riscv64`)

Nandina integrates into AOSP 16 as a drop-in replacement for `frameworks/libs/binary_translation` without regressing existing `arm64_to_x86_64` or `riscv64_to_x86_64` targets.

### 1. Product Board & Device Configuration

In your RISC-V64 product board makefile (`BoardConfig.mk`), configure ARM64 as the native bridge ABI:

```makefile
TARGET_ARCH := riscv64
TARGET_ARCH_VARIANT := riscv64
TARGET_CPU_ABI := riscv64

TARGET_NATIVE_BRIDGE_ARCH := arm64
TARGET_NATIVE_BRIDGE_ARCH_VARIANT := armv8-a
TARGET_NATIVE_BRIDGE_CPU_VARIANT := generic
TARGET_NATIVE_BRIDGE_ABI := arm64-v8a
```

In your product makefile (`device.mk`), include `enable_arm64_to_riscv64.mk`:

```makefile
$(call inherit-product, frameworks/libs/binary_translation/enable_arm64_to_riscv64.mk)
```

`enable_arm64_to_riscv64.mk` configures:
- `$(call soong_config_set,berberis,translation_arch,arm64_to_riscv64)`
- `ro.dalvik.vm.native.bridge=libnandina.so`
- `ro.dalvik.vm.isa.arm64=riscv64`
- `ro.enable.native.bridge.exec=1`
- `ro.berberis.flags=disable-ir-check`
- `PRODUCT_PACKAGES += $(BERBERIS_PRODUCT_PACKAGES_ARM64_TO_RISCV64)` — ships `/system/lib64/libnandina.so`, `berberis_program_runner_arm64`, `berberis_program_runner_binfmt_misc_arm64`, `nandina_program_runner_arm64`, all 22 host `riscv64` NDK proxy libraries (`libberberis_proxy_*`, backed by `libnandina.so` + `libberberis_digitalis_extra_proxy_arm64`), `libberberis_exec_region`, guest `arm64` Bionic/system libraries, `libnative_bridge_vdso.so`, `ld.config.arm64.txt`, and `berberis.rc` (`binfmt_misc` registration for `ro.dalvik.vm.isa.arm64=riscv64`).

### 2. Build in AOSP

```bash
source build/envsetup.sh
lunch <your_riscv64_product>-trunk_staging-userdebug
m berberis_all
```

Or build the NativeBridge shared library directly:

```bash
m libnandina nandina_program_runner_arm64
```

### 3. Crash Reporting & Debugging

On Android, `libnandina.so` exports `berberis_get_cpu_state` (via `libberberis_guest_state_arm64`) so `debuggerd` automatically appends guest ARM64 register state and backtraces to `/data/tombstones/tombstone_*` alongside the host RISC-V64 thread dump.
