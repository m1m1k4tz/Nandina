# Project Nandina (`libnandina.so`)

[![RISC-V64 CI](https://github.com/m1m1k4tz/Nandina/actions/workflows/ci-riscv64.yml/badge.svg)](https://github.com/m1m1k4tz/Nandina/actions/workflows/ci-riscv64.yml)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**ARM64 (`arm64-v8a`) → RISC-V64 (`rv64gcv_zba_zbb` + runtime RVA23, Vector Crypto, `Ssdtso`, `Zicfilp`, and VLA RVV 1.0 fast-paths) Android NativeBridge and multi-tier DynaRec (`v0.4.0`).**

Project Nandina enables unmodified 64-bit ARM (`arm64-v8a`) Android applications, dynamic JNI `.so` libraries, embedded ARM64 JITs (V8/WebView, Hermes, LuaJIT, Mono, Flutter), and static or dynamic Linux `aarch64-linux-gnu` ELF executables (`PT_INTERP`) to run on 64-bit RISC-V (`riscv64`) Android devices and Linux hosts. Forked from Digitalis / AOSP Berberis (`android16`), Nandina is licensed under **Apache-2.0** with zero GPL/LGPL dependencies.

---

## Architecture

Nandina pairs a bit-exact Tier-0 C++ ARM64 interpreter with a single-pass RV64GCV/`Zba`/`Zbb` dynamic recompiler (`lite_translator`), omitting Berberis's x86-only `heavy_optimizer` and `backend` (MachineIR) tiers on `riscv64`.

| Layer | Directory / Target | Responsibilities |
|---|---|---|
| **A64 Decoder & Semantics** | `decoder/` | Shared 32-bit ARM64 decoder driving `SemanticsPlayer<Visitor>` across both execution tiers. |
| **Tier-0 C++ Interpreter** | `interpreter/arm64/` | Full ARM64 reference interpreter with RV64 `frm`/`fflags` FPCR/FPSR synchronization and fault-recovery tables (`faulty_memory_accesses_riscv64.cc`). |
| **RV64GCV Assembler** | `assembler/` | JSON-driven (`gen_asm.py`) `berberis::rv64i::Assembler` covering RV64GC, `Zba`, `Zbb`, `LR`/`SC`/`AMO*`, `fence`/`fence.i`, RVV 1.0, RVA23 (`Zicond`, `Zfa`, `Zvbb`, `Zalasr`), and Vector Crypto (`Zvkned`, `Zvknhb`, `Zvbc`), verified against `llvm-mc` and ratified encodings. |
| **Runtime Capability Gating** | `device_arch_info/riscv64/` | Standardized `device_arch_info::Riscv64Capabilities` runtime probing via Linux `riscv_hwprobe`, `AT_HWCAP`, `vlenb`, and `prctl(PR_GET_MEMORY_CONSISTENCY_MODEL)` with deterministic env/property overrides for `V` (`vlen_bits` 128/256/512), `Zba`/`Zbb`/`Zbs`, `Zicond`, `Zicclsm`, `Zicbom`/`Zicbop`, `Zfa`, `Zalasr`, `Zacas`/`Zabha`, `Zvbb`/`Zvkb`/`Zvkt`/`Zvkned`/`Zvknhb`/`Zvbc`/`Zvkn`, `Ztso`/`Ssdtso`, `Zicfilp`/`Zicfiss`, and `Supm`. Every extension optimization gates strictly on `device_arch_info` with baseline RV64GC+V fallbacks. |
| **Single-Pass DynaRec & Tier-2 Optimizer** | `lite_translator/arm64_to_riscv64/`, `runtime/arm64/tier2_worker.cc` | Direct A64 → RV64GCV single-pass translator with **backward NZCV flag liveness**, **direct compare + branch/select fusion** (`B.cond`, `CSEL`/`CSINC`/`CSINV`/`CSNEG`/`FCSEL` with `Zicond` fast-path), **register-held lazy NZCV** (`s8–s10`) with trap reconstruction, **BigBlock multi-block trace merging**, **shadow `BL`/`RET` return prediction** + `Zicfilp` `lpad`, **hybrid `Ssdtso` + intra-trace Stack-Frame FSM fence elision** (`stack_frame_fsm.{h,cc}`), **asynchronous Tier-2 recompilation worker** (hotness threshold `10,000` + lock-free `memory_order_release` hot-swap), runtime RVA23 & Vector Crypto fast-paths, and `VLEN >= 256`-safe 128-bit ASIMD NEON lowering. |
| **Translation Cache, Inline PIC & Persistent PGO Cache** | `runtime_primitives/`, `code_gen_lib/all_to_riscv64/`, `runtime/` | Two-level atomic `TranslationCache` (`kInterpreted` → `kLiteTranslated` → `kHeavyOptimized`), **W^X-compliant thread-safe 2-entry inline polymorphic jump cache (PIC)** for `BR`/`BLR` (`indirect_branch_pic.{h,cc}`), **persistent on-disk PGO JIT cache** (`disk_translation_cache.{h,cc}` keyed by ELF64 `NT_GNU_BUILD_ID` + capability fingerprint including `vlen_bits` and `has_ssdtso`, 64-bit FNV-1a checksums, atomic `rename()`), direct/indirect dispatch chaining, pending-signal checks at region exits, and `__riscv_flush_icache` coherency. |
| **Speculative SMC Deopt & ELF VLA RVV Hooks** | `guest_os_primitives/speculative_smc.{h,cc}`, `runtime/arm64/elf_signature_scanner.cc`, `intrinsics/all_to_riscv64/vla_rvv_hooks.{h,cc}` | **Signal-driven speculative SMC deoptimization**: write-protects guest-writable translated code pages (`mprotect(PROT_READ)`), intercepts `SIGSEGV`/`SIGBUS` write faults via a lock-free async-signal-safe page table, reconstructs exact AArch64 GPR + `NZCV` state, steps the faulting store, invalidates affected blocks/PIC entries, and recompiles cleanly. **Static ELF64 signature scanner** matches stripped `.text` hot routines (`memcpy`, `memset`, `memmove`, `memcmp`, `adler32`, `crc32`, AES-128, SHA-256) and redirects them directly to hand-tuned **VLA RVV 1.0** (`vsetvli`, scaling automatically across `VLEN=128/256/512`) and **`Zvkn`** native RISC-V routines. |
| **OS, Signals & Dynamic Linux Loader** | `guest_os_primitives/`, `guest_loader/`, `kernel_api/arm64/`, `program_runner/` | Guest thread lifecycle, asm-generic ARM64 ↔ RISC-V64 syscall translation, RV64 `ucontext_t` ↔ ARM64 `sigcontext` signal marshaling, and dynamic Linux `aarch64` `ET_DYN` + `PT_INTERP` execution (`/lib/ld-linux-aarch64.so.1` + `/etc/ld.so.cache` + `/lib/aarch64-linux-gnu/*` redirected via `NANDINA_SYSROOT`) with `tools/register_binfmt_arm64.sh`. |
| **NativeBridge, JNI & Proxies** | `native_bridge/`, `jni/`, `proxy_loader/`, `android_api/` | Shared `libnandina.so` exporting `android::NativeBridgeCallbacks NativeBridgeItf`, 229-slot shadow `JNIEnv` / `JavaVM` bridging (AAPCS64 `va_list` `Call*MethodV` → `Call*MethodA` forwarding and `RegisterNatives` guest callback wrapping), 22 NDK proxy libraries (`libberberis_proxy_*`), plus 11 `digitalis_extra_proxy` fast-path trampoline libraries. |
| **AOSP Integration Kit** | `aosp_patches/` | Automated, idempotent `frameworks/libs/native_bridge_support` RV64 host patcher (`apply_aosp_riscv64_native_bridge.py`), `local_manifest_nandina.xml`, and Soong/`PRODUCT_PACKAGES` validation. |
| **Benchmarks & Guest Tests** | `examples/`, `tests/` | ARM64 24-bit ANSI CLI raymarcher (`examples/raymarcher_arm64.cc`), freestanding ARM64 `ET_DYN` JNI `.so` simulation (`tests/guest_jni_test_lib_arm64.cc`), embedded mini-JIT SMC + guard-page `SIGSEGV` test (`tests/guest_minijit_smc_test_arm64.cc`), dynamically linked `aarch64-linux-gnu` C++17 guest test (`tests/guest_dynamic_linux_test_arm64.cc`), Vector Crypto NIST lockstep tests (`tests/nandina_phase6_crypto_test.cc`), and ASLR-shifted disk JIT cache tests (`tests/nandina_phase6_disk_cache_test.cc`). |

### Locked RV64 Host Register Map

Translated code runs under a fixed, zero-split register convention shared across `runtime_library_riscv64.cc`, `code_gen_lib/all_to_riscv64/`, and `lite_translator/arm64_to_riscv64/`:

| RV64 Register(s) | Role | Notes |
|---|---|---|
| `s0` (`fp`, `x8`) | Pinned `ThreadState*` | Matches `runtime_library_riscv64.cc` entry prologue (`mv fp, a0`). |
| `s1` (`x9`) | Cached guest `TPIDR_EL0` | Kept live across translated regions (`ThreadState::tls`). |
| `s11` (`x27`) | Guest `insn_addr` carrier | Handed between regions and `EmitDirect/IndirectDispatch`. |
| `a0–a7`, `s2–s7` (14 regs) | Block-local LRU GPR cache | Caches ARM64 `x0–x30` / `sp` (`a0–a7` spilled around host helper calls). |
| `s8–s10` (3 regs) | Deferred ("lazy") `NZCV` state | Holds `(lazy_op_type, lazy_lhs, lazy_rhs)` across merged blocks; materialized on demand and reconstructed in `SIGSEGV`/`SIGBUS` handlers. |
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
  guest_minijit_smc_test_arm64_target \
  guest_dynamic_linux_test_arm64_target
```

This produces:
- `build-riscv64/libnandina.so` — Shared Android NativeBridge library exporting `NativeBridgeItf` and shadow `JNIEnv`
- `build-riscv64/nandina_program_runner_arm64` — Standalone ARM64 ELF runner (static `ET_EXEC` and dynamic `ET_DYN` `PT_INTERP` via `NANDINA_SYSROOT`)
- `build-riscv64/libnandina_test_guest_jni.so` — Cross-compiled freestanding `arm64-v8a` dynamic `.so` exercising `R_AARCH64_RELATIVE` + `R_AARCH64_JUMP_SLOT`/`GLOB_DAT`, `JNI_OnLoad`, `RegisterNatives`, 128-bit NEON, imported host proxy FMA trampolines, and AAPCS64 `CallIntMethodV`
- `build-riscv64/raymarcher_arm64` — Official `-O2 -static` ARM64 3D raymarcher benchmark
- `build-riscv64/guest_minijit_smc_test_arm64` — End-to-end ARM64 embedded mini-JIT SMC (`DC CVAU` / `IC IVAU` / `ISB`, zero `mprotect`) + `PROT_NONE` guard-page `SIGSEGV` trap-handler torture test
- `build-riscv64/guest_dynamic_linux_test_arm64` — Dynamically linked (non-`-static`, `ET_DYN` PIE with `PT_INTERP=/lib/ld-linux-aarch64.so.1`) AArch64 C++17 test exercising `libc.so.6`, `libm.so.6`, `libstdc++.so.6`, `auxv`, `uname`, and TLS under `NANDINA_SYSROOT`
- `build-riscv64/nandina_host_tests` — Full Phase 1–6 unit, assembler, Vector Crypto NIST lockstep, persistent disk JIT cache, `IC IVAU`/`ISB` SMC, `dlopen("libnandina.so")` NativeBridge/JNI, and dynamic `.so` APK simulation test suite

### Run Host Tests, Dynamic Linux Runner & Mini-JIT Tests Under QEMU (RVA22 & RVA23)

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

# Profile 3: RVA23 + Vector Crypto fast-paths (pass extensions supported by your QEMU build)
NANDINA_RVA23=1 NANDINA_RVV=1 qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true,zicond=true,zfa=true,zvbb=true,zvkned=true,zvknhb=true,zvbc=true \
  ./build-riscv64/nandina_host_tests

# Dynamic Linux aarch64 C++17 executable (PT_INTERP under NANDINA_SYSROOT)
NANDINA_SYSROOT=/usr/aarch64-linux-gnu qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/guest_dynamic_linux_test_arm64

# Persistent on-disk JIT cache (cold populate -> warm reload)
NANDINA_CACHE_DIR=/tmp/nandina_jit_cache qemu-riscv64-static \
  -L /usr/riscv64-linux-gnu \
  -cpu rv64,v=true,vlen=128,zba=true,zbb=true \
  ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/raymarcher_arm64 --checksum

# Optional: register binfmt_misc on a native RISC-V64 Linux host
sudo ./tools/register_binfmt_arm64.sh register \
  --runner ./build-riscv64/nandina_program_runner_arm64 \
  --sysroot /usr/aarch64-linux-gnu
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

Measured on `qemu-riscv64-static` (`80x48` `nandina_sdf_v1`, Release `-O3` build, `raymarcher_riscv64` native baseline vs. translated `raymarcher_arm64`):

| Mode | FNV-1a Checksum | Elapsed | Speedup vs. Tier-0 | Overhead vs. Native RV64 |
|---|---|---:|---:|---:|
| **Native RV64** (`raymarcher_riscv64`, `VLEN=256` RVA23) | `01ab462f135e270a` | **56.41 ms** | *(native baseline)* | **1.00×** |
| **Native RV64** (`raymarcher_riscv64`, `VLEN=128` RVA22) | `01ab462f135e270a` | **57.44 ms** | *(native baseline)* | 1.02× |
| **DynaRec Scalar/SWAR** (`NANDINA_RVV=0`, `VLEN=128`) | `9a0aec7bcbc53c7d` | **408.84 ms** | **9.51×** | **7.25×** |
| **DynaRec RVA23 + Warm PGO Disk Cache** (`VLEN=256`) | `9a0aec7bcbc53c7d` | **410.08 ms** | **9.48×** | **7.27×** |
| **DynaRec RVA22 + RVV 1.0** (`VLEN=128`, default) | `9a0aec7bcbc53c7d` | **418.09 ms** | **9.30×** | **7.41×** |
| **DynaRec RVA23 + Cold PGO Disk Cache** (`VLEN=256`) | `9a0aec7bcbc53c7d` | **481.58 ms** | **8.07×** | 8.54× |
| **Tier-0 Interpreter** (`NANDINA_MODE=interpreter`) | `9a0aec7bcbc53c7d` | **3,886.23 ms** | 1.00× | 68.89× |

*(Note: native `raymarcher_riscv64` and translated `raymarcher_arm64` use different compiler libm `sinf`/`cosf` rounding implementations, so their checksums differ by 1 ULP while all translated modes match `9a0aec7bcbc53c7d` bit-for-bit.)*

#### `bench_rva23_arm64` Microbenchmark (`qemu-riscv64-static`, bit-exact checksum `c9580c2b4c6e6f7b`)

| Kernel / Total | `interpreter` | `rva22` (`VLEN=128`) | `rva23` (`VLEN=256`, `Zicond`+`Zfa`+`Zvbb`) | RVA23 vs. RVA22 |
|---|---:|---:|---:|---:|
| `zicond_csel` (`CSEL`/`CSINC`/`CSINV`/`CSNEG`) | 47.16 ms | 6.61 ms | 7.12 ms | 0.93× |
| `zalasr_ldar_stlr` (`LDAR*`/`STLR*`) | 37.58 ms | 1.40 ms | 3.69 ms | — |
| `zfa_fmov_fjcvtzs` (`FMOV #imm` + `FJCVTZS`) | 256.06 ms | 9.52 ms | 14.90 ms | — |
| `zvbb_neon_bitmanip` (`RBIT`/`CNT`/`CLZ`/`BIC`/`REV*`) | 134.59 ms | 91.88 ms | **56.18 ms** | **1.64×** |
| **Total** | **475.39 ms** | **109.41 ms** | **81.90 ms** | **1.34×** (**5.80×** vs. Tier-0) |

---

## Android 17 RISC-V64 Cuttlefish E2E Runtime Verification & Performance Benchmarking

Nandina includes an end-to-end runtime verification and performance harness ([`tools/e2e_cuttlefish_riscv64.sh`](tools/e2e_cuttlefish_riscv64.sh)) validated against a live **Android 17 (`aosp_cf_riscv64_phone`)** Cuttlefish VM running in Docker (`cuttlefish`, ADB forwarded on `1555 -> 6520`, WebRTC on `8443`).

### Key Findings from Live Android 17 RISC-V64 Boot & Runtime Verification

1. **Real BPF/BTF Support (No `super.img` / `bpfloader` Workarounds):**
   - Stock `aosp_cf_riscv64_phone` (`6.19.0-mainline-g365b87b792fe-ab15017353`) ships with `# CONFIG_DEBUG_INFO_BTF is not set`, causing `NetBpfLoad` to reject `/apex/com.android.tethering/etc/bpf/mainline/netd@funcs.o` (`ingress_stats_7_12_75_26q2` calls `find_accecn_options_offset(struct __sk_buff *)`, failing with `btf_vmlinux is malformed` / `R1 type=ctx expected=fp` and triggering `reboot,bpfloader-failed`).
   - **Proper Fix:** Cross-compile `kernel/common` at the exact commit (`365b87b792fe`) from `boot.img`'s embedded `IKCONFIG` with `CONFIG_DEBUG_INFO_BTF=y` and **`CONFIG_DEBUG_INFO_BTF_MODULES=n`** (critical: enabling `DEBUG_INFO_BTF_MODULES` alters `struct module` and breaks `module_layout` for prebuilt `vendor_boot`/`vendor_dlkm` `.ko` modules), and repack `boot.img` with `mkbootimg --header_version 4` + `avbtool add_hash_footer --partition_size 67108864`. With `/sys/kernel/btf/vmlinux` (5.9 MB) present, `NetBpfLoad` loads `netd@funcs.o` cleanly and `bpfloader` exits `0` on an unmodified `super.img`.
2. **QEMU 10.2.90 RVA23 Extensions Required by Android 17 `zygote64`:**
   - Android 17's `libcrypto_httpengine.so` (`keccak_f_x2`) executes `vror.vi` (`Zvbb`/`Zvkb`), causing `zygote64` to `SIGILL` if Cuttlefish launches QEMU with only baseline `-cpu rv64,v=true,elen=64,vlen=128,zba=true,zbb=true,zbs=true`.
   - Appending `,zvbb=true,zvkb=true,zicond=true,zfa=true,zalasr=true` on Cuttlefish's QEMU 10.2.90 resolves the `zygote64` crash and enables full live hardware RVA23 execution for Nandina inside Android 17.
3. **Static RV64 Runner for Android Bionic:**
   - Standalone glibc-linked `nandina_program_runner_arm64` (`PT_INTERP=/lib/ld-linux-riscv64-lp64d.so.1`) cannot execute directly under Android's Bionic linker (`/system/bin/linker64`). Build `nandina_program_runner_arm64_static` (`-static`) alongside `raymarcher_riscv64` (native RV64 baseline) and `bench_rva23_arm64` for zero-dependency execution under `/data/local/tmp/nandina/`.
4. **Operational Gotchas:**
   - Use `/cvd/start_riscv.sh` (`--resume=false`) only for cold boots or after image/kernel changes; use `--resume` (`/cvd/resume_riscv.sh`, `--resume=true`) once `/data` is initialized for much faster boots.
   - Avoid `adb root` over TCP `127.0.0.1:6520` (restarting `adbd` can leave it stuck `offline` under RISC-V TCG emulation); use `adb -s 127.0.0.1:6520 shell "su 0 ..."` for root checks (`/sys/kernel/btf/vmlinux`, `bpf.progs_loaded`, `/sys/fs/bpf/`).
   - Never combine `pkill -f` and a launch command in the same `docker exec` subshell; tear down stale processes in a separate Python `/proc` pass and always pass `-i` to `docker exec` for heredocs.

### Running Automated E2E Verification & Performance Benchmarks

```bash
# Build static runner, native RV64 baseline, and ARM64 benchmarks:
cmake --build build-riscv64 --target \
  nandina_program_runner_arm64_static raymarcher_riscv64 raymarcher_arm64_target bench_rva23_arm64_target -j$(nproc)

# Cold-boot Cuttlefish RISC-V64 and verify all E2E gates (BTF, NetBpfLoad, sys.boot_completed, live BPF, Nandina E2E):
./tools/e2e_cuttlefish_riscv64.sh --timeout 1800

# Fast-resume an existing instance:
./tools/e2e_cuttlefish_riscv64.sh --resume --timeout 1800

# Run full performance matrix + JSON report & optional regression gate against an already-booted VM:
# (Uses SHA-256 hash-cached adb push; add --stop-ui to pause surfaceflinger/bootanim during benchmarks)
./tools/e2e_cuttlefish_riscv64.sh --skip-boot --perf --runs 3 --width 60 --height 36 --iters 10000 \
  --report build-riscv64/perf_report.json
# Optional regression check:
# ./tools/e2e_cuttlefish_riscv64.sh --skip-boot --perf --compare baseline.json --max-regression 15

# Instant QMP VM freeze/unfreeze (0% CPU when idle, <0.1s resume):
./tools/e2e_cuttlefish_riscv64.sh --vm-pause
./tools/e2e_cuttlefish_riscv64.sh --vm-cont
```

### Live Android 17 RISC-V64 Performance Results (Native `aarch64` QEMU `v10.2.4` RVA23, 6 vCPUs, 1 GiB TCG Cache)

Replacing the stock Rosetta-emulated `x86_64` QEMU binary inside `cuttlefish` with a native `aarch64` QEMU `v10.2.4` build (`-accel tcg,thread=multi,tb-size=1024`, `zvbb,zvkb,zicond,zfa`) cuts Android 17 `--resume` boot time from ~38 min down to **4m 43s (`283s`, `8.2×` faster)** (`NetBpfLoad` at `63s`) and speeds up live benchmarks by **3.9×–6.5×**.

#### RVA23 Microbenchmark ([`examples/bench_rva23_arm64.cc`](examples/bench_rva23_arm64.cc), `iters=10000`, median of 3 runs)
Bit-exact checksum `ab79b0729a9e762d` across all modes (`rva23_rvv` auto-detected via Linux 6.19 `riscv_hwprobe`):

| Kernel / Total | `interpreter` | `rva22_rvv` | `rva23_rvv` | RVA23 vs. RVA22 |
|---|---:|---:|---:|---:|
| `zicond_csel` (`CSEL`/`CSINC`/`CSINV`/`CSNEG`) | 83.38 ms | 9.65 ms | **8.19 ms** | **1.18×** |
| `zalasr_ldar_stlr` (`LDAR*`/`STLR*`) | 85.01 ms | 9.47 ms | **8.17 ms** | **1.16×** |
| `zfa_fmov_fjcvtzs` (`FMOV #imm` + `FJCVTZS`) | 550.61 ms | 50.25 ms | **46.12 ms** | **1.09×** |
| `zvbb_neon_bitmanip` (`RBIT`/`CNT`/`CLZ`/`BIC`/`REV*`) | 245.72 ms | 105.81 ms | **43.12 ms** | **2.45×** |
| **Total** | **945.09 ms** | **166.50 ms** | **106.87 ms** | **1.56×** (**8.84×** vs. Tier-0) |

#### Raymarcher `60x36` ([`examples/raymarcher_arm64.cc`](examples/raymarcher_arm64.cc), median of 3 runs)
Bit-exact checksum `339b45295a73e903` across all 5 modes (including native RV64):

| Mode | Median | Min | Speedup vs. Tier-0 | Overhead vs. Native RV64 |
|---|---:|---:|---:|---:|
| `native_riscv64` (`raymarcher_riscv64`) | 114.32 ms | 105.15 ms | *(native baseline)* | 1.00× |
| `interpreter` (`NANDINA_MODE=interpreter`) | 9,748.37 ms | 9,607.63 ms | 1.00× | 85.27× |
| `rva22_scalar` (`RVV=0, RVA23=0`) | **1,233.02 ms** | **1,103.94 ms** | **7.91×** | **10.79×** |
| `rva22_rvv` (`RVV=1, RVA23=0`) | 1,233.57 ms | 1,189.65 ms | **7.90×** | 10.79× |
| `rva23_rvv` (`RVV=1`, `riscv_hwprobe` auto) | 1,551.12 ms | 1,200.94 ms | **6.28×** *(8.00× min)* | 13.57× |

---

## Runtime Configuration Flags

Nandina accepts `NANDINA_*` environment variables (and Android `nandina.*` / `ro.nandina.*` system properties), falling back to legacy `BERBERIS_*` / `berberis.*` / `ro.berberis.*` names when `NANDINA_*` is unset.

| Environment Variable | Android Property | Values / Behavior |
|---|---|---|
| `NANDINA_MODE` (`BERBERIS_MODE`) | `nandina.mode` (`berberis.mode`) | `lite` / `lite-only` (default): single-pass RV64 DynaRec.<br>`interpret-only` / `interpreter`: force Tier-0 C++ interpreter only. |
| `NANDINA_RVV` / `NANDINA_DISABLE_RVV` | — | Set `NANDINA_RVV=0` or `NANDINA_DISABLE_RVV=1` to disable RVV 1.0 vector codegen in `lite_translator/arm64_to_riscv64` and force scalar/SWAR NEON paths (even when `AT_HWCAP` advertises `V` with `vlenb >= 16`). Default (`NANDINA_RVV=1`) enables RVV 1.0 when supported by hardware. |
| `NANDINA_RVA23` | `ro.nandina.rva23` | Master toggle for runtime-detected **RVA23 & Vector Crypto** fast-paths (`HostRva23Caps`). Set `NANDINA_RVA23=0` to force baseline RVA22 codegen; default (`1`) enables detected extensions. |
| `NANDINA_ZICOND`, `NANDINA_ZFA`, `NANDINA_ZVBB`, `NANDINA_ZALASR` | `ro.nandina.*` | Per-extension overrides (`0` = force off, `1` = force on) for RVA23 fast-paths (`Zicond` branchless select, `Zfa` FP min/max/round/imm, `Zvbb` vector bitmanip, `Zalasr` load-acquire/store-release). |
| `NANDINA_ZVKN`, `NANDINA_ZVKNED`, `NANDINA_ZVKNHB`, `NANDINA_ZVBC` | `ro.nandina.*` | Per-extension overrides (`0` = force off, `1` = force on) for RVA23 Vector Crypto fast-paths (`Zvkn` suite, `Zvkned` AES, `Zvknhb` SHA-256, `Zvbc` carryless multiply for `PMULL`/`PMULL2`). When disabled or unsupported, Nandina routes ARMv8 crypto to compiled C++ intrinsic thunks with zero `InterpretInsn` bailouts. |
| `NANDINA_SSDTSO`, `NANDINA_ZICFILP`, `NANDINA_ZICFISS`, `NANDINA_SUPM` | `ro.nandina.*` | Per-extension overrides (`0`/`1`) for dynamic TSO (`prctl` `PR_SET_MEMORY_CONSISTENCY_MODEL`), landing pads (`lpad 0`), shadow stacks, and user-mode pointer masking. |
| `NANDINA_BIGBLOCK_MAX_INSNS` | — | Configurable instruction cap for multi-block BigBlock trace merging (default `64`; Tier-2 uses `128`). |
| `NANDINA_AGGRESSIVE_FLAG_ELISION` | — | Set `1` to enable aggressive cross-exit dead-flag elision (default `0`: strict ABI/signal safety at unlinked exits). |
| `NANDINA_TIER2` / `NANDINA_TIER2_THRESHOLD` | — | Enable/disable asynchronous Tier-2 background recompilation (`1`/`0`, default `1`) and set hotness hit threshold (default `10000`). |
| `NANDINA_SPECULATIVE_SMC` | — | Enable/disable signal-driven speculative SMC write-protection (`mprotect(PROT_READ)`) and `SIGSEGV`/`SIGBUS` deoptimization (default `1`). |
| `NANDINA_ELF_HOOKS` | — | Enable/disable static ELF64 `.text` signature scanning and direct native VLA RVV 1.0 / `Zvkn` function hooking (default `1`). |
| `NANDINA_CACHE_DIR` / `NANDINA_DISK_CACHE` | — | Set `NANDINA_CACHE_DIR=<dir>` to enable the persistent on-disk PGO RV64 JIT translation cache (keyed by ELF64 `NT_GNU_BUILD_ID` / module hash, ABI version, `device_arch_info` capability fingerprint including `vlen_bits` & `has_ssdtso`; symbolic relocations only; 64-bit FNV-1a checksum + atomic `rename()`, restored via read-only `mmap`). On Android (`__BIONIC__`), defaults to `/data/misc/nandina/cache` when `NANDINA_CACHE_DIR` is unset. Disabled cleanly when `NANDINA_DISK_CACHE=0`. |
| `NANDINA_BOOT_PROFILE` | `persist.nandina.boot_profile` | Set `1` to enable the zero-overhead-when-off `BootProfiler` (`base/boot_profiler.{h,cc}`), logging wall-clock µs for `NativeBridge::initialize`, ELF loading, symbol/thunk binding, DynaRec compile vs. block/interpreter execution, and `mmap`/`mprotect` syscalls once `sys.boot_completed` transitions to `1`. |
| `NANDINA_JIT_THRESHOLD` | `persist.nandina.jit_threshold` | Tiered cold-start basic-block execution threshold before invoking the RV64 DynaRec compiler (default **`64`** during Android boot, **`16`** after `sys.boot_completed=1`). Keeps one-shot `.init_array` constructors and `JNI_OnLoad` blocks in the fast straight-line interpreter path. |
| `NANDINA_CODE_ARENA_MB` | `persist.nandina.code_arena_mb` | Size in MiB of each lazily allocated bulk dual-mapped `memfd` code arena (`RW` write view + `RX` execute view, bump-allocated with zero per-block `mprotect` flips). Default `4` MiB (clamped `1`–`64` MiB). |
| `NANDINA_SYSROOT` | — | Guest ARM64 Linux sysroot directory (e.g. `/usr/aarch64-linux-gnu`) used by `nandina_program_runner_arm64` to resolve `PT_INTERP` (`/lib/ld-linux-aarch64.so.1`) and redirect `/etc/ld.so.cache`, `/etc/ld.so.preload`, and `/lib/aarch64-linux-gnu/*` opens. Also configurable via `-r <sysroot>`. |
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
