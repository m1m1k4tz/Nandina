# AGENTS.md — Project Nandina (`libnandina.so`)

ARM64 (`arm64-v8a`) → RISC-V64 Android NativeBridge + single-pass DynaRec, forked from
`DigitalisX64/platform_frameworks_libs_binary_translation` (branch `android16`, AOSP Berberis).
License: Apache-2.0. Reference-only (never copied wholesale / never linked): MIT `a64-on-rv`, MIT `box64`
(`src/dynarec/rv64`), Apache-2.0 `native_bridge_support`. **No GPL/LGPL code (no QEMU TCG).**

## Implementation Status

| Phase | Scope | Status |
|---|---|---|
| **Phase 1** (`c3d0c01`) | Standalone CMake/Ninja cross-build (`riscv64-linux-gnu`), RV64 host runtime (`runtime_library_riscv64.cc`, `host_entries.cc`, `code_gen_lib/all_to_riscv64/`), Tier-0 ARM64 interpreter on RV64 (`frm`/`fflags`, `faulty_memory_accesses_riscv64.cc`), 128-bit reservation path without `-mcx16`, RV64 `ucontext_t` ↔ ARM64 `sigcontext` signal marshaling, `NANDINA_*` config aliases, `nandina_program_runner_arm64`, and Phase 1 QEMU host tests. | **Complete** |
| **Phase 2** (`314dd65`) | JSON-driven RV64GC + `Zba` + `Zbb` + `LR`/`SC`/`AMO*` + `fence`/`fence.i` + RVV 1.0 extensions in `assembler/` (`llvm-mc`-verified `rv64_assembler_test.cc`), single-pass `lite_translator/arm64_to_riscv64/` (17-GPR LRU register cache, 6-scratch pool, scalar/branch/memory/atomic/FP/NEON with RVV 1.0 + scalar/SWAR fallback and `NANDINA_DISABLE_RVV`), `runtime/arm64/translator_riscv64.cc`, and lockstep differential tests against the Tier-0 interpreter. | **Complete** |
| **Phase 3A** (`6ea9dc7`) | `-fPIC` `nandina_core` + shared `libnandina.so` (`WHOLE_ARCHIVE` single-runtime linkage) exporting `NativeBridgeItf`, 229-slot shadow `JNIEnv`/`JavaVM` parity (`jni/`), `#if defined(__riscv) && (__riscv_xlen == 64)` enabled across all 11 `android_api/digitalis_extra_proxy/*.cc` files, `#if !defined(__BIONIC__)` standalone shims, and `tests/nandina_phase3_native_bridge_test.cc`. | **Complete** |
| **Phase 3B** | AOSP Soong `Android.bp` wiring (`berberis.translation_arch` = `arm64_to_riscv64`, `libnandina`, `nandina_program_runner_arm64`, `libberberis_lite_translator_arm64_to_riscv64`, `libberberis_proxy_*` + `libvulkan` + `libc` `free_quarantine` on `riscv64`, zero `heavy_optimizer`/`backend`/`-mcx16` on `riscv64`), `berberis_config.mk`, `enable_arm64_to_riscv64.mk`, `prebuilt/system/etc/init/berberis.rc` (`ro.dalvik.vm.isa.arm64=riscv64`), and updated `README.md` / `AGENTS.md`. | **Complete** |
| **Phase 4A** | Automated AOSP `frameworks/libs/native_bridge_support` RV64 host patcher (`aosp_patches/apply_aosp_riscv64_native_bridge.py` with `--self-test`/`--dry-run`/`--apply`/`--check`), `aosp_patches/local_manifest_nandina.xml`, `aosp_patches/README.md`, and `nandina_phase4_aosp_wiring_test` CTest validation. | **Complete** |
| **Phase 4B** (`v0.1.0`) | Freestanding cross-compiled ARM64 `ET_DYN` JNI library (`tests/guest_jni_test_lib_arm64.cc` → `libnandina_test_guest_jni.so`), dynamic APK/JNI/NEON/host-proxy simulation test (`tests/nandina_phase4_dynamic_apk_sim_test.cc`), `NANDINA_RVV=0`/`1` support in `lite_translator.cc`, official ARM64 24-bit ANSI raymarcher benchmark (`examples/raymarcher_arm64.cc` with `--checksum`), GitHub Actions CI (`.github/workflows/ci-riscv64.yml`), and `v0.1.0` release docs. | **Complete** |
| **Phase 5** (`v0.2.0`) | RVA23 runtime capability detection & fast-paths (`HostRva23Caps`, `NANDINA_RVA23`, `NANDINA_ZICOND`/`ZFA`/`ZVBB`/`ZALASR`), embedded-JIT SMC hardening (`IC IVAU`/`IC IALLU` direct cacheline/full invalidation + `ISB` unchained `EmitIndirectDispatch` exit in RV64 `LiteTranslator` & Tier-0 interpreter, clean `kEntryExitGeneratedCode` SIGSEGV recovery stubs), end-to-end ARM64 mini-JIT SMC + guard-page trap torture test (`tests/guest_minijit_smc_test_arm64.cc`, CTest `nandina_phase5_minijit_smc_test_*`), and dual RVA22/RVA23 dynamic-probe CI with 4-way raymarcher checksum parity. | **Complete** |

## Workspace Layout

| Path | Role |
|---|---|
| `/` (repo root) | Editable target: flattened Digitalis `android16` @ `f0b31d1` (see `UPSTREAM.md`), tracked as first-party files |
| `CMakeLists.txt`, `cmake/android_shims/` | Standalone Linux/QEMU `riscv64` build harness (`nandina_core`, `libnandina.so`, `nandina_program_runner_arm64`, `nandina_host_tests`, `nandina_test_guest_jni`, `raymarcher_arm64`, `guest_minijit_smc_test_arm64`) |
| `aosp_patches/` | Automated AOSP `native_bridge_support` RV64 host patcher, repo local manifest, and integration guide |
| `examples/raymarcher_arm64.cc` | Official self-contained C++17 ARM64 24-bit ANSI half-block raymarcher benchmark (`--checksum`) |
| `tests/guest_minijit_smc_test_arm64.cc` | End-to-end ARM64 embedded mini-JIT SMC (`IC IVAU`/`ISB`, zero `mprotect`) + `PROT_NONE` guard-page `SIGSEGV` recovery test |
| `.github/workflows/ci-riscv64.yml` | GitHub Actions `ubuntu-24.04` cross-compile + dynamic QEMU RVA22/RVA23 CI matrix + 4-way raymarcher checksum parity |
| `refs/digitalis-meta/` | Pristine Digitalis clone for diffing / inspection. Do not edit. (git-ignored) |
| `refs/native_bridge_support` | AOSP `frameworks/libs/native_bridge_support` (read-only) |
| `refs/a64-on-rv` | `joakimeriksson/a64-on-rv` — ARM64→RV64 reg caching, dead-NZCV lookahead, scalar/SWAR NEON (read-only; no Rust FFI) |
| `refs/box64` | Sparse checkout, only `src/dynarec/rv64/` — RV64GC/Zba/Zbb/RVV encoding patterns (read-only) |

## Final Module Map (ARM64 Guest on RISC-V64 Host)

Guest/host wiring in Soong is selected by `berberis.translation_arch` (`arm64_to_riscv64`, `arm64_to_x86_64`, `riscv64_to_x86_64`) and `NATIVE_BRIDGE_GUEST_ARCH_ARM64` + `BERBERIS_GUEST_LP64=1` (via `berberis_arm64_defaults`).

- **`decoder/`** — `include/berberis/decoder/arm64/{decoder.h,semantics_player.h}`. Shared 32-bit A64 decoder driving `SemanticsPlayer<Visitor>` for both Tier-0 interpreter and `lite_translator`.
- **`interpreter/arm64/`** — Tier-0 C++ interpreter (`interpreter.h`, `interpreter-main.cc`) with RV64 `frm`/`fflags` FPCSR helpers and `faulty_memory_accesses_riscv64.cc` recovery table (wired under `arch: { riscv64: ... }` in `interpreter/Android.bp`).
- **`assembler/`** — `gen_asm.py` + `instructions/insn_def_riscv{,64}.json` generating `berberis::rv64i::Assembler` with RV64GC, `Zba`, `Zbb`, `LR`/`SC`/`AMO*`, `fence`/`fence.i`, and RVV 1.0 encodings, plus `MachineCode::Install` (`__riscv_flush_icache`) and `rv64_assembler_test.cc`.
- **`lite_translator/arm64_to_riscv64/`** — Single-pass DynaRec (`lite_translate_region.cc`, `lite_translator.{h,cc}`, `lite_translator_scalar.cc`, `lite_translator_fp_neon.cc`, `register_cache.h`, `lite_translator_arm64_to_riscv64_lockstep_test.cc`) with runtime-detected RVA23 fast-paths (`HostRva23Caps`), direct `IC IVAU`/`IC IALLU` cache invalidation, `ISB` unchained region exit (`EmitIndirectDispatch`), and `kEntryExitGeneratedCode` `SIGSEGV` recovery stubs. Built in Soong as `libberberis_lite_translator_arm64_to_riscv64`. **`heavy_optimizer/` and `backend/` (MachineIR) are never built or linked on `riscv64`.**
- **`guest_state/arm64/`** — `CPUState` (`x0–x30`, `sp`, `insn_addr`, `v0–v31`, `fpcr`/`fpsr`, canonical `flags` layout `0xC101`, `tpidr_el0`), `ThreadState`, and `berberis_get_cpu_state` for Android `debuggerd`.
- **`calling_conventions/` & `guest_abi/arm64/`** — AAPCS64 guest marshalling (`GuestArguments`, `GuestParams`, `GuestCall`, `TrampolineFuncGenerator`); host LP64D ABI handled natively by the C++ compiler (`calling_conventions_riscv64_test.cc` verified).
- **`code_gen_lib/all_to_riscv64/`** — `code_gen_lib.cc` (`EmitDirectDispatch` / `EmitIndirectDispatch` with `TranslationCache` two-level walk and pending-signal checks) and `gen_wrapper.cc` (`GenTrampolineAdaptor` for `WrapGuestFunction` host→guest stubs).
- **`runtime/` & `runtime_primitives/`** — `runtime/runtime_library_riscv64.cc` (entry/exit trampoline preserving `s0–s11`, `fs0–fs11`, `ra`, leaving host `tp` untouched), `runtime/arm64/translator_riscv64.cc` (`kInterpreted` → `kLiteTranslated`, `NANDINA_MODE` dispatch), `runtime_primitives/memory_region_reservation.cc` (lock-backed 128-bit reservation on RV64; `-mcx16` stays strictly `x86_64`-only in `runtime_primitives/Android.bp`), `host_entries.cc`, `translation_cache.cc`, `exec_region_anonymous.cc`.
- **`guest_os_primitives/` & `kernel_api/arm64/`** — `arm64/gen_syscall_numbers_riscv64.cc`, `unmap_and_exit_riscv64.cc`, `guest_signal_*` (RV64 `ucontext_t` ↔ ARM64 `sigcontext`), `guest_thread_clone.cc`, and asm-generic ARM64 syscall emulation (`kernel_api/Android.bp` `riscv64:` stanza).
- **`native_bridge/`, `jni/`, `proxy_loader/`** — `native_bridge/native_bridge.cc` (exports `android::NativeBridgeCallbacks NativeBridgeItf`, with standalone linker-namespace weak stubs strictly guarded by `#if !defined(__BIONIC__)`), `native_bridge/arm64/{native_bridge.cc,digitalis_app_support.*}`, `jni/` (229-slot `JNINativeInterface` shadow table via `gen_jni_trampolines.py` + `api.json`, AAPCS64 `va_list` forwarding, `RegisterNatives` wrapping), and `proxy_loader/` (with `NATIVE_BRIDGE_GUEST_ARCH_ARM64` extras registry).
- **`android_api/`** — `android_api/Android.bp` selects `shared_libs: ["libnandina"]` when `translation_arch == "arm64_to_riscv64"`; `android_api/libvulkan/Android.bp` generates `vulkan_xml-inl.h` for `--guest_arch arm64 --host_arch riscv64`; `android_api/libc/Android.bp` enables `free_quarantine.cc` (`-Wl,--wrap=free`) on `riscv64`; all 11 `android_api/digitalis_extra_proxy/*_trampolines.cc` files compile for `#if defined(__x86_64__) || (defined(__riscv) && (__riscv_xlen == 64))` and link whole into `libnandina`.
- **`program_runner/` & `prebuilt/`** — `berberis_program_runner_arm64` and `berberis_program_runner_binfmt_misc_arm64` link `libberberis_arm64` on `x86_64` and `libnandina` on `riscv64`; `nandina_program_runner_arm64` is exposed on `riscv64`; `prebuilt/system/etc/init/berberis.rc` registers `arm64_exe`/`arm64_dyn` for both `ro.dalvik.vm.isa.arm64=x86_64` and `ro.dalvik.vm.isa.arm64=riscv64`.
- **AOSP Product Packaging** — Root `Android.bp` exposes `cc_library_shared { name: "libnandina", ... }` (`riscv64`-only) and `berberis_all_arm64_to_riscv64_defaults`; `berberis_config.mk` defines `BERBERIS_PRODUCT_PACKAGES_ARM64_TO_RISCV64` and `BERBERIS_DISTRIBUTION_ARTIFACTS_ARM64_TO_RISCV64`; `enable_arm64_to_riscv64.mk` wires `TARGET_ARCH=riscv64` + `TARGET_NATIVE_BRIDGE_ARCH=arm64` (`ro.dalvik.vm.native.bridge=libnandina.so`, `ro.dalvik.vm.isa.arm64=riscv64`, `ro.enable.native.bridge.exec=1`, `ro.berberis.flags=disable-ir-check`).
- **`base/config_globals.cc`** — Supports `NANDINA_FLAGS`, `NANDINA_TRACING`, `NANDINA_MODE`, `NANDINA_PROFILING`, `NANDINA_ENTRY_POINT` (and Android `nandina.*` / `ro.nandina.*`) with `BERBERIS_*` / `berberis.*` fallback; `lite_translator/arm64_to_riscv64/lite_translator.cc` reads `NANDINA_RVV` / `NANDINA_DISABLE_RVV`, `NANDINA_RVA23`, and per-extension RVA23 overrides (`NANDINA_ZICOND`, `NANDINA_ZFA`, `NANDINA_ZVBB`, `NANDINA_ZALASR`).

## Guardrails & Locked Conventions

- **Host guards**: Guard all RV64 host-specific code with `#if defined(__riscv) && (__riscv_xlen == 64)` and `riscv64:` Soong stanzas; never regress `x86_64` host targets (`libberberis_arm64`, `libberberis_riscv64`, `berberis_host_tests`, `berberis_arm64_host_tests`).
- **Bionic vs. standalone Linux**: Both CMake and AOSP define `-DANDROID`, whereas only Android Bionic defines `__BIONIC__`. Any standalone glibc shim or weak linker-namespace fallback MUST be guarded with `#if !defined(__BIONIC__)`.
- **Strict compiler discipline**: C++20, `-Wall -Wextra -fno-exceptions -fno-rtti`. Zero exceptions, `try`/`catch`, `typeid`, or `dynamic_cast`.
- **Tier-0 fallback invariant**: Unimplemented `SemanticsPlayer` callbacks in `lite_translator/arm64_to_riscv64` MUST fall back to the Tier-0 interpreter per instruction — never `nop` or drop flags. Never wire `heavy_optimizer`, `backend`, or `-mcx16` into `riscv64` targets.
- **Locked RV64 register map** (audited against `refs/native_bridge_support`, `code_gen_lib/all_to_riscv64`, `runtime/runtime_library_riscv64.cc`, and `rv64i::Assembler`):
  | RV64 Reg(s) | Role | Notes |
  |---|---|---|
  | `s0` (`fp`, `x8`) | Pinned `ThreadState*` | Matches `runtime_library_riscv64.cc` (`mv fp, a0`). |
  | `s1` (`x9`) | Guest `TPIDR_EL0` (`ThreadState::tls`) | Cached across translated regions. |
  | `s11` (`x27`) | Guest `insn_addr` between regions | Matches `code_gen_lib/all_to_riscv64` & `runtime_library_riscv64.cc`. |
  | `a0–a7`, `s2–s10` (17 regs) | Block-local LRU cache over `x0–x30`/`sp` | `s11` excluded; `a0–a7` spilled around host calls. |
  | `t0–t5` (6 regs) | Translator scratch (6-reg spill invariant) | `rv64i::Assembler` has no hidden macro scratch. |
  | `t6` (`x31`) | Dispatcher / assembler temp | Free for `EmitDirect/IndirectDispatch` & macros. |
  | `sp`, `tp`, `gp`, `ra` | Host-reserved | `tp` untouched (host TLS); `ra` for calls. |
- **Code-cache coherency, SMC & signals**: `MachineCode::Install` invokes `__riscv_flush_icache`; `IC IVAU, Xt` aligns `Xt` to a 64-byte cacheline and invokes `InvalidateGuestRange(line, line + 64)` (`IC IALLU`/`IC IALLUIS` invalidates all entries); `ISB` terminates the RV64 translated region via unchained `EmitIndirectDispatch` (and is marked `FlagBehavior::kExit` in NZCV liveness); `EmitDirectDispatch` and lite-translator block exits check `ThreadState::pending_signals_status` (`kPendingSignalsPresent`) so pending guest signals are never starved.
- **Standalone harness**: CMake/Ninja, `clang++ --target=riscv64-linux-gnu -march=rv64gcv_zba_zbb`, executed under `qemu-riscv64-static -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=128,zba=true,zbb=true` (plus dynamically probed RVA23 flags `zicond`, `zfa`, `zvbb`, `zalasr`).
- **Read-only references**: Never modify `refs/` (incl. `refs/digitalis-meta/`). `/refs/`, `/build*/`, `/.spannercg/` are git-ignored.
- **Code search**: SpannerCG repo ids `m1m1k4tz/Nandina` (root), `refs/native_bridge_support`, `refs/a64-on-rv`, `refs/box64`. Always pass `--repo` and re-run `spannercg sync --no-local-state` (with `SPANNERCG_REGISTRY_REPO_ID`) after committing.
