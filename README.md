# Project Nandina (`libnandina.so`)

[![RISC-V64 CI](https://github.com/m1m1k4tz/Nandina/actions/workflows/ci-riscv64.yml/badge.svg)](https://github.com/m1m1k4tz/Nandina/actions/workflows/ci-riscv64.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**ARM64 (`arm64-v8a`) → RISC-V64 (`rv64gcv_zba_zbb` + runtime RVA23 fast-paths) Android NativeBridge and single-pass DynaRec (`v0.2.0`).**

Project Nandina enables unmodified 64-bit ARM (`arm64-v8a`) Android applications, dynamic JNI `.so` libraries, embedded ARM64 JITs (V8/WebView, Hermes, LuaJIT, Mono, Flutter), and static/dynamic Linux ELF executables to run on 64-bit RISC-V (`riscv64`) Android devices and Linux hosts. Forked from Digitalis / AOSP Berberis (`android16`), Nandina is licensed under **Apache-2.0** with zero GPL/LGPL dependencies.

---

## Architecture

Nandina pairs a bit-exact Tier-0 C++ ARM64 interpreter with a single-pass RV64GCV/`Zba`/`Zbb` dynamic recompiler (`lite_translator`), omitting Berberis's x86-only `heavy_optimizer` and `backend` (MachineIR) tiers on `riscv64`.

| Layer | Directory / Target | Responsibilities |
|---|---|---|
| **A64 Decoder & Semantics** | `decoder/` | Shared 32-bit ARM64 decoder driving `SemanticsPlayer<Visitor>` across both execution tiers. |
| **Tier-0 C++ Interpreter** | `interpreter/arm64/` | Full ARM64 reference interpreter with RV64 `frm`/`fflags` FPCR/FPSR synchronization and fault-recovery tables (`faulty_memory_accesses_riscv64.cc`). |
| **RV64GCV Assembler** | `assembler/` | JSON-driven (`gen_asm.py`) `berberis::rv64i::Assembler` covering RV64GC, `Zba`, `Zbb`, `LR`/`SC`/`AMO*`, `fence`/`fence.i`, and RVV 1.0 (`vsetivli`, unit-stride loads/stores, integer/FP vector ops), verified against `llvm-mc`. |
| **Single-Pass DynaRec** | `lite_translator/arm64_to_riscv64/` | Direct A64 → RV64GCV single-pass translator for scalar ALU, branches, loads/stores, atomics, FP, and NEON (RVV 1.0 + scalar/SWAR fallback), with runtime-probed **RVA23 fast-paths** (`HostRva23Caps`: `Zicond`, `Zfa`, `Zvbb`, `Zalasr`) and direct embedded-JIT **`IC IVAU` / `IC IALLU` / `ISB`** self-modifying code handling. Any unimplemented `SemanticsPlayer` callback falls back cleanly to the Tier-0 interpreter per instruction. |
| **Translation Cache & Dispatch** | `runtime_primitives/`, `code_gen_lib/all_to_riscv64/`, `runtime/` | Two-level atomic `TranslationCache` (`kInterpreted` → `kLiteTranslated`), direct/indirect dispatch chaining (`EmitDirectDispatch` / `EmitIndirectDispatch`), 64-byte cacheline invalidation (`InvalidateGuestRange`) on `IC IVAU` + unchained dispatch exits on `ISB`, pending-signal checks at region exits, `__riscv_flush_icache` coherency, and `WrapGuestFunction` RV64 trampoline stubs. |
| **OS, Signals & Threads** | `guest_os_primitives/`, `kernel_api/arm64/` | Guest thread lifecycle, asm-generic ARM64 ↔ RISC-V64 syscall translation, `mprotect`/`munmap` code-cache invalidation, and RV64 `ucontext_t` ↔ ARM64 `sigcontext` signal marshaling (including V8/Mono-style `PROT_NONE` guard-page `SIGSEGV` recovery). |
| **NativeBridge, JNI & Proxies** | `native_bridge/`, `jni/`, `proxy_loader/`, `android_api/` | Shared `libnandina.so` exporting `android::NativeBridgeCallbacks NativeBridgeItf`, 229-slot shadow `JNIEnv` / `JavaVM` bridging (AAPCS64 `va_list` `Call*MethodV` → `Call*MethodA` forwarding and `RegisterNatives` guest callback wrapping), 22 NDK proxy libraries (`libberberis_proxy_*`), plus 11 `digitalis_extra_proxy` fast-path trampoline libraries. |
| **AOSP Integration Kit** | `aosp_patches/` | Automated, idempotent `frameworks/libs/native_bridge_support` RV64 host patcher (`apply_aosp_riscv64_native_bridge.py`), `local_manifest_nandina.xml`, and Soong/`PRODUCT_PACKAGES` validation. |
| **Benchmarks & Guest JIT Tests** | `examples/`, `tests/` | Self-contained ARM64 24-bit ANSI CLI raymarcher (`examples/raymarcher_arm64.cc`), freestanding cross-compiled ARM64 `ET_DYN` JNI `.so` simulation (`tests/guest_jni_test_lib_arm64.cc`, `tests/nandina_phase4_dynamic_apk_sim_test.cc`), and end-to-end embedded mini-JIT SMC (`IC IVAU`/`ISB`) + guard-page `SIGSEGV` trap torture test (`tests/guest_minijit_smc_test_arm64.cc`). |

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

Nandina includes a standalone CMake/Ninja harness (validated automatically in GitHub Actions via `.github/workflows/ci-riscv64.yml`) for cross-compiling on x86_64/arm64 Linux hosts and running under QEMU user-mode emulation without a full AOSP checkout.

### Prerequisites (Ubuntu 24.04)

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  cmake ninja-build clang lld python3 \
  binutils-riscv64-linux-gnu gcc-riscv64-linux-gnu g++-riscv64-linux-gnu libc6-dev-riscv64-cross \
  gcc-aarch64-linux-gnu g++-aarch64-linux-gnu libc6-dev-arm64-cross \
  libgtest-dev qemu-user-static
```

Also place a read-only checkout of AOSP `native_bridge_support` at `refs/native_bridge_support`:

```bash
mkdir -p refs
git clone --depth=1 \
  https://android.googlesource.com/platform/frameworks/libs/native_bridge_support \
  refs/native_bridge_support
```

### Configure & Build

```bash
cmake -S . -B build-riscv64 -G Ninja \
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

cmake --build build-riscv64 --target \
  nandina \
  nandina_program_runner_arm64 \
  nandina_host_tests \
  nandina_test_guest_jni \
  raymarcher_arm64_target \
  guest_minijit_smc_test_arm64_target
```

This produces:
- `build-riscv64/libnandina.so` — Shared Android NativeBridge library exporting `NativeBridgeItf` and shadow `JNIEnv`
- `build-riscv64/nandina_program_runner_arm64` — Standalone ARM64 ELF runner
- `build-riscv64/libnandina_test_guest_jni.so` — Cross-compiled freestanding `arm64-v8a` dynamic `.so` exercising `R_AARCH64_RELATIVE` + `R_AARCH64_JUMP_SLOT`/`GLOB_DAT`, `JNI_OnLoad`, `RegisterNatives`, 128-bit NEON, imported host proxy FMA trampolines, and AAPCS64 `CallIntMethodV`
- `build-riscv64/raymarcher_arm64` — Official `-O2 -static` ARM64 3D raymarcher benchmark
- `build-riscv64/guest_minijit_smc_test_arm64` — End-to-end ARM64 embedded mini-JIT SMC (`DC CVAU` / `IC IVAU` / `ISB`, zero `mprotect`) + `PROT_NONE` guard-page `SIGSEGV` trap-handler torture test
- `build-riscv64/nandina_host_tests` — Full Phase 1–5 unit, assembler, lockstep DynaRec, `IC IVAU`/`ISB` SMC, `dlopen("libnandina.so")` NativeBridge/JNI, and dynamic `.so` APK simulation test suite

### Run Host Tests & Mini-JIT SMC Tests Under QEMU (RVA22 & RVA23)

```bash
# Profile 1: RVA22 + RVV 1.0 vector codegen
NANDINA_RVA23=0 NANDINA_RVV=1 qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-riscv64/nandina_host_tests

# Profile 2: RVA22 Scalar/SWAR NEON fallback (RVV disabled)
NANDINA_RVA23=0 NANDINA_RVV=0 qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-riscv64/nandina_host_tests

# Profile 3: RVA23 fast-paths (pass extensions supported by your QEMU build)
NANDINA_RVA23=1 NANDINA_RVV=1 qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true,zicond=true,zfa=true,zvbb=true \
  ./build-riscv64/nandina_host_tests

# Embedded mini-JIT SMC (IC IVAU/ISB) + guard-page SIGSEGV recovery test
for mode in interpreter lite; do
  NANDINA_MODE="${mode}" qemu-riscv64-static \
    -L /usr/riscv64-linux-gnu \
    -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
    ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/guest_minijit_smc_test_arm64
done
```

### Run the Official ARM64 3D Raymarcher Demo & Checksum Benchmark

Render the 24-bit ANSI half-block (`▀`) 3D raymarched scene directly in your terminal through Nandina's RV64GCV DynaRec:

```bash
qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/raymarcher_arm64
```

Verify bit-exact framebuffer parity across Tier-0 interpreter, RVV 1.0 DynaRec, and scalar/SWAR DynaRec using `--checksum`:

```bash
for cfg in "NANDINA_MODE=interpreter" "NANDINA_MODE=lite NANDINA_RVV=1" "NANDINA_MODE=lite NANDINA_RVV=0"; do
  echo "=== ${cfg} ==="
  env ${cfg} qemu-riscv64-static \
    -L /usr/riscv64-linux-gnu \
    -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
    ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/raymarcher_arm64 --checksum
done
```

Measured on `qemu-riscv64-static` (`rv64,v=true,vlen=128,zba=true,zbb=true`, `80x48` `nandina_sdf_v1`):

| Mode | FNV-1a Checksum | Elapsed | Speedup vs. Tier-0 |
|---|---|---|---|
| **DynaRec + RVV 1.0** (`NANDINA_MODE=lite`, default) | `9a0aec7bcbc53c7d` | **1,829.64 ms** | **12.6×** |
| **DynaRec Scalar/SWAR** (`NANDINA_DISABLE_RVV=1`) | `9a0aec7bcbc53c7d` | **1,813.55 ms** | **12.7×** |
| **Tier-0 Interpreter** (`NANDINA_MODE=interpret-only`) | `9a0aec7bcbc53c7d` | **23,056.40 ms** | 1.0× |

---

## Runtime Configuration Flags

Nandina accepts `NANDINA_*` environment variables (and Android `nandina.*` / `ro.nandina.*` system properties), falling back to legacy `BERBERIS_*` / `berberis.*` / `ro.berberis.*` names when `NANDINA_*` is unset.

| Environment Variable | Android Property | Values / Behavior |
|---|---|---|
| `NANDINA_MODE` (`BERBERIS_MODE`) | `nandina.mode` (`berberis.mode`) | `lite` / `lite-only` (default): single-pass RV64 DynaRec.<br>`interpret-only` / `interpreter`: force Tier-0 C++ interpreter only. |
| `NANDINA_RVV` / `NANDINA_DISABLE_RVV` | — | Set `NANDINA_RVV=0` or `NANDINA_DISABLE_RVV=1` to disable RVV 1.0 vector codegen in `lite_translator/arm64_to_riscv64` and force scalar/SWAR NEON paths (even when `AT_HWCAP` advertises `V` with `vlenb >= 16`). Default (`NANDINA_RVV=1`) enables RVV 1.0 when supported by hardware. |
| `NANDINA_RVA23` | — | Master toggle for runtime-detected **RVA23** fast-paths (`HostRva23Caps`). Set `NANDINA_RVA23=0` to force baseline RVA22 codegen; set `NANDINA_RVA23=1` (default when supported by host hwprobe) to enable detected RVA23 extensions. |
| `NANDINA_ZICOND`, `NANDINA_ZFA`, `NANDINA_ZVBB`, `NANDINA_ZALASR` | — | Per-extension overrides (`0` = force off, `1` = force on) for individual RVA23 fast-paths (`Zicond` branchless conditional select, `Zfa` FP min/max/round/imm, `Zvbb` vector bitmanip, `Zalasr` load-acquire/store-release). |
| `NANDINA_FLAGS` (`BERBERIS_FLAGS`) | `ro.nandina.flags` (`ro.berberis.flags`) | Comma-separated runtime flags, e.g. `disable-ir-check`, `disable-reg-map`, `verbose-translation`, `accurate-sigsegv`, `top-byte-ignore`, `print-translated-addrs`. |
| `NANDINA_TRACING` (`BERBERIS_TRACING`) | `nandina.tracing` (`berberis.tracing`) | Enable runtime tracing diagnostics. |
| `NANDINA_PROFILING` (`BERBERIS_PROFILING`) | `nandina.profiling` (`berberis.profiling`) | Enable perf/profiling map output for translated regions. |

### Embedded Guest JIT Self-Modifying Code (`IC IVAU` / `ISB`)

Commercial ARM64 JIT runtimes (V8/WebView, React Native/Hermes, LuaJIT, Mono, Flutter) patch persistent RWX or dual-mapped code arenas in place using `DC CVAU, Xt; DSB ISH; IC IVAU, Xt; DSB ISH; ISB` without calling `mprotect`:
- **`IC IVAU, Xt`** (`0xD50B7520 | Rt`, `op1=3, CRn=7, CRm=5, op2=1`) is wired in both the Tier-0 interpreter and RV64 `LiteTranslator` to align `Xt` down to a 64-byte cacheline boundary and invoke `InvalidateGuestRange(line, line + 64)` (`XZR` is ignored per ARM64 semantics), followed by an unchained region exit.
- **`IC IALLU` / `IC IALLUIS`** invalidates the entire guest `TranslationCache` range and exits via unchained dispatch.
- **`ISB`** terminates the active RV64 translated region via `EmitIndirectDispatch` (preserving live NZCV flags across the barrier) so post-patch fetches always re-probe `TranslationCache` and never execute a stale chained trace.

---

## AOSP Integration (`TARGET_ARCH=riscv64`)

Nandina integrates into AOSP 16 as a drop-in replacement for `frameworks/libs/binary_translation` without regressing existing `arm64_to_x86_64` or `riscv64_to_x86_64` targets. Because upstream AOSP `frameworks/libs/native_bridge_support` currently lacks `riscv64` host stanzas, Nandina ships a complete, automated AOSP integration kit in `aosp_patches/` (see [`aosp_patches/README.md`](aosp_patches/README.md)).

### 1. Drop Nandina Into an AOSP Tree

Copy `aosp_patches/local_manifest_nandina.xml` into `.repo/local_manifests/` and sync, then patch `frameworks/libs/native_bridge_support` for `riscv64` host builds:

```bash
cp frameworks/libs/binary_translation/aosp_patches/local_manifest_nandina.xml \
   .repo/local_manifests/nandina.xml
repo sync -j$(nproc) frameworks/libs/binary_translation

# Dry-run validate against a temporary copy first, then apply in-place:
python3 frameworks/libs/binary_translation/aosp_patches/apply_aosp_riscv64_native_bridge.py \
  --nbs-dir frameworks/libs/native_bridge_support \
  --nandina-dir frameworks/libs/binary_translation \
  --apply
```

The patcher is idempotent, never modifies `refs/native_bridge_support` during standalone CMake/CTest runs (`ctest -R nandina_phase4_aosp_wiring_test`), and verifies 100% `PRODUCT_PACKAGES` module resolution against `enable_arm64_to_riscv64.mk`.

### 2. Product Board & Device Configuration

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

### 3. Build in AOSP

```bash
source build/envsetup.sh
lunch <your_riscv64_product>-trunk_staging-userdebug
m berberis_all
```

Or build the NativeBridge shared library directly:

```bash
m libnandina nandina_program_runner_arm64
```

### 4. Crash Reporting & Debugging

On Android, `libnandina.so` exports `berberis_get_cpu_state` (via `libberberis_guest_state_arm64`) so `debuggerd` automatically appends guest ARM64 register state and backtraces to `/data/tombstones/tombstone_*` alongside the host RISC-V64 thread dump.
