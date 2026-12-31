# AGENTS.md — Project Nandina (`libnandina.so`)

ARM64 (`arm64-v8a`) → RISC-V64 Android NativeBridge + single-pass DynaRec, forked from
`DigitalisX64/platform_frameworks_libs_binary_translation` (branch `android16`, AOSP Berberis).
License: Apache-2.0. Reference-only (never copied wholesale / never linked): MIT `a64-on-rv`, MIT `box64`
(`src/dynarec/rv64`), Apache-2.0 `native_bridge_support`. **No GPL/LGPL code (no QEMU TCG).**

## Workspace layout

| Path | Role |
|---|---|
| `nandina/` | Editable target (this tree), shallow clone of Digitalis `android16` @ `f0b31d1` |
| `digitalis-meta/` | Pristine Digitalis clone for diffing / inspection. Do not edit. |
| `refs/native_bridge_support` | AOSP `frameworks/libs/native_bridge_support` (read-only) |
| `refs/a64-on-rv` | `joakimeriksson/a64-on-rv` — ARM64→RV64 reg caching, dead-NZCV lookahead, scalar/SWAR NEON (read-only; no Rust FFI) |
| `refs/box64` | Sparse checkout, only `src/dynarec/rv64/` — RV64GC/Zba/Zbb/RVV encoding patterns (read-only) |

`digitalis-meta` findings: no `AGENT*`/`AGENTS.md`, no Dockerfile / standalone Docker scripts, no
CMake. Only `README.md`, `docs/berberis_modules.pdf`, `tools/difflist.sh`, and Soong (`Android.bp`) +
product makefiles (`berberis_config.mk`, `enable_arm64_to_x86_64.mk`, `enable_riscv64_to_x86_64.mk`).
So the standalone host-Linux CMake/Ninja harness is net-new work for Nandina (Phase 1).

## How Digitalis wires the modules (guest = arm64)

Guest arch is selected by the Soong config var `berberis.translation_arch` (`arm64_to_x86_64`,
`riscv64_to_x86_64`, `riscv64_to_arm64`) and `NATIVE_BRIDGE_GUEST_ARCH_ARM64` / `_RISCV64` defines.

- **`decoder/`** — `include/berberis/decoder/arm64/{decoder.h,semantics_player.h}`. `Decoder` decodes one 32-bit
  A64 insn and calls into a `SemanticsPlayer<Visitor>`; the `SemanticsPlayer` is the shared semantic layer
  that both backends implement. Test corpus in `decoder/arm64_test/`.
- **`interpreter/arm64/`** — Tier-0 C++ interpreter (`interpreter.h` is a ~10k-line header; `interpreter-main.cc` does
  fetch/decode/`FinalizeInsn`). Plays `SemanticsPlayer`. Host-specific bits: `faulty_memory_accesses_x86_64.cc`,
  `ProgramHostMxcsrFromFpcr` (x86 `stmxcsr`), `SpecialFmaSingle/Double` (`#if __x86_64__`).
- **`guest_state/arm64/`** — `CPUState` (`x0–x30`, `sp`, `pc`, `v0–v31`, `fpcr/fpsr`, `flags`, `tpidr_el0`…), `ThreadState`
  via `guest_state/guest_state.cc` (per-arch/host `#if`), `get_cpu_state`. `flags` stores NZCV in an **x86 EFLAGS-style
  layout** (`kFlagsNZCVMask==0xC101`, N=15, Z=14, C=8, V=0), with `static_assert`s pinned for `__x86_64__`.
- **`calling_conventions/`** — header-only `calling_conventions_{arm,arm64,riscv64,x86_32,x86_64}.h` describing arg/result
  location classification (`GetNextArgLoc`, `kArgumentClass…`). **A host `riscv64` LP64D header already exists**
  (written for the riscv64 *guest*); Phase 1 verifies it covers host (host == `riscv64::CallingConventions`)
  usage in `guest_abi` templates, incl. a0–a7 / fa0–fa7, `va_list`.
- **`guest_abi/`** — `include/berberis/guest_abi/*` (`GuestArguments`, `GuestParams`, `GuestCall`, `GuestFunctionWrapper`,
  `HostFunctionWrapper`) templated on guest arch; `guest_abi/arm64/` provides AAPCS64 instantiation + `guest_call.cc`
  (`GuestCall::Run` → `RunGuestCall` → `Interpret`/translator). The `native_bridge_support` `api_*.json`
  generate trampolines (`android_api/*` + `digitalis_extra_proxy/*`) that use these templates.
- **`runtime_primitives/`** — glue between guest and host: `translation_cache`, `guest_code_region`, `code_pool`,
  `exec_region_anonymous/elf_backed`, `recovery_code`, `signal_queue`, `memory_region_reservation`,
  `virtual_guest_call_frame_{arm64,riscv64}`, `interpret_helpers_arm64.cc`, `checks_arm64.cc`,
  `guest_function_wrapper_impl.cc` (**`WrapGuestFunction`** → host-code stub that jumps to guest pc),
  `host_function_wrapper_impl.cc`, `known_guest_function_wrapper.cc`, `host_entries.cc` (host entry thunks emitted via
  `x86_64::Assembler` or `riscv::Assembler`), `platform.{h,cc}`, `host_code.h` (`HostCode` / `kEntryPointNo…`).
- **`exec_region/`** + `base/exec_region.h` — `exec_region.cc`, `sections.ld`: reserved RWX/RX region for the code cache.
- **`lite_translator/`** — single-pass translator. Only `arm64_to_x86_64/` (`lite_translator.{h,cc}` + `.inc` per
  A64 class, `register_maintainer.h`, `allocator.h`, `lite_translate_region.cc`, fuzz/lockstep tests
  `differential_fuzz_tests.cc`, `memory_differential_fuzz_tests.cc`) and `riscv64_to_x86_64/`. **This is the
  template for `lite_translator/arm64_to_riscv64/`.** `heavy_optimizer/`, `backend/` (MachineIR) are NOT to be ported.
- **`assembler/`** — `gen_asm.py` + `instructions/insn_def_{x86_64,riscv32,riscv64,riscv}.json` generate
  `x86_64.h`, `riscv64.h` (+ `rv32i.h`, `rv64i.h`, `riscv.h`), `MachineCode` buffer + label/branch patching.
  **A `riscv64` assembler already exists as a code generator target**; Nandina's `berberis::rv64::Assembler` adds
  Zba/Zbb/Zalasr/RVV and `llvm-mc` encoding tests.
- **`kernel_api/arm64/`**, **`guest_os_primitives/`** — syscall emulation (`syscall_emulation.cc`, `open_emulation.cc`),
  guest threads, signals (`guest_signal_*`, `unmap_and_exit_*.S`), `get_tls.h`.
- **`native_bridge/`** — `native_bridge.cc` defines `android::NativeBridgeCallbacks NativeBridgeItf` (line ~859, the
  symbol name is an ABI); `arm64/native_bridge.cc` + `digitalis_app_support.*` are guest-arch specifics.
  Product wiring: `enable_arm64_to_x86_64.mk` sets `ro.dalvik.vm.native.bridge=libberberis_arm64.so`,
  `ro.dalvik.vm.isa.arm64=x86_64`, `ro.berberis.flags=disable-ir-check`.
- **`program_runner/`** — `berberis_program_runner_arm64` / binfmt_misc variants (`main.cc`, `program_runner.cc`).
- **`base/config_globals.cc`** — env/property config: `BERBERIS_FLAGS`, `BERBERIS_TRACING`, `BERBERIS_MODE`,
  `BERBERIS_PROFILING`, `BERBERIS_ENTRY_POINT` (also Android props `ro.berberis.flags`, `berberis.*`). Nandina must also
  accept `NANDINA_*` aliases (not yet present).

## Hardcoded x86_64 host assumptions blocking a `riscv64` host `libnandina.so`

(Already riscv-aware: `base/raw_syscall_riscv64.S`, `guest_os_primitives/get_tls.h` (`mv %0, tp`),
`guest_state.cc` has an `ARM64 && __riscv` branch, `code_gen_lib.h` has `__riscv` branch.)

**Build system**
1. `Android.bp` (root): `arch: { x86_64: {...} }` stanzas pull `*_arm64_to_x86_64`, `*_riscv64_to_x86_64`
   libs; `soong_config` `translation_arch` has no `arm64_to_riscv64` value; `program_runner/Android.bp` (arch x86_64,
   `*_arm64_to_x86_64` defaults), `native_bridge/Android.bp`, `interpreter/Android.bp` (`faulty_memory_accesses_x86_64.cc`).
2. `berberis_config.mk` / `enable_arm64_to_x86_64.mk`: only x86_64-host product packages; need
   `enable_arm64_to_riscv64.mk`, `TARGET_ARCH=riscv64`, `TARGET_NATIVE_BRIDGE_ARCH=arm64`, `ro.dalvik.vm.isa.arm64=riscv64`.
3. `runtime_primitives/Android.bp`: `-mcx16` (x86 CMPXCHG16B) stanza; `memory_region_reservation` 128-bit CAS needs a
   riscv64 path (no cmpxchg16b; use LR/SC or lock-based).
4. `base/mmap_posix.cc` (`#if __x86_64__` MAP_32BIT low-4G allocation) — lines ~136–316; guest 64-bit code-cache placement
   must not rely on it for riscv64.

**Guest state / interpreter**
5. `guest_state/arm64/.../guest_state_arch.h`: NZCV encoded in x86 EFLAGS layout (0xC101, C at bit 8) so x86 `LAHF`/`SETcc`
   map directly; `static_assert`s guarded `__x86_64__`. RV64 has no flags → keep the same canonical in-memory layout
   (shared with the interpreter) and have the RV64 translator pack/unpack, or add a riscv64 layout under `#if`.
6. `interpreter/arm64/interpreter.h` + `interpreter-main.cc`: `ProgramHostMxcsrFromFpcr` (`stmxcsr/ldmxcsr`), x86 FPSR
   exception-flag harvest, `SpecialFmaSingle/Double`; needs RV64 `frm`/`fflags` (`fsrm`, `frflags`) equivalents.
7. `interpreter/arm64/faulty_memory_accesses_x86_64.cc` + `interpreter/riscv64/faulty_memory_accesses_x86_64.cc`: x86
   fault-address→recovery tables; no riscv64 file for guest arm64.
8. `intrinsics/` (`gen_text_asm_intrinsics.cc`, `all_to_x86_32_or_x86_64`, `simd_register.h` x86 `__m128`/SSE,
   `common/intrinsics_float.h`, `constants_pool.h`): SSE/AVX inline-asm intrinsics; riscv64 host needs plain-C++ or RVV paths.

**Runtime primitives / host entry**
9. `runtime_primitives/host_entries.cc` (`#if __x86_64__` builds entry trampolines with `x86_64::Assembler`);
   `platform.h/.cc` (`kPlatformX86…`, `__x32__`), `host_code.h` (`HostCode` encoding of 32-bit entry offsets
   `#if __x86_64__`), `exec_region_anonymous.cc` (and `*_test.cc`, `code_pool_test.cc`): MAP_32BIT/x86 assumptions.
10. Missing `berberis_entry_Interpret` / `ExecuteGuestCall` asm entry/exit trampoline for riscv64 host
    (callee-saved `s0–s11`, `fs0–fs11`, `ra`; leave `tp` alone). Existing arch asm: `base/raw_syscall_*.S`,
    `guest_os_primitives/unmap_and_exit_{x86_32,x86_64,arm64}.S` (no `riscv64` .S; `unmap_and_exit_riscv64.cc` exists
    for the riscv64 guest).
11. `guest_function_wrapper_impl.cc` / `host_function_wrapper_impl.cc`: wrapper stubs emitted with the x86_64
    `MacroAssembler`; need an RV64 stub (`lui/addi` guest_pc, jump to dispatcher) + `fence.i` / `__builtin___clear_cache`.
12. `code_gen_lib/include/berberis/code_gen_lib/code_gen_lib.h` + `code_gen_lib_*`: emits recovery/exit/chain code
    for x86_64 only (a `__riscv` branch exists for the riscv guest only).
13. `exec_region/sections.ld`, `backend/common/reg_alloc.cc`, `backend/include/.../code_emitter.h` (x86 MachineIR
    only; will not be ported).

**OS primitives**
14. `guest_os_primitives/guest_thread_clone.cc`: `sys_clone` arg order `#if __x86_64__` (riscv64 uses the
    "new_tls before child_tid" order, same as the non-x86 branch).
15. `guest_signal_action.cc`, `guest_signal_handling.cc` (+ `*_arch.cc`): host `ucontext_t` / `mcontext_t` `gregs`
    (`REG_RIP`, `REG_RSP`, EFLAGS) for fault → guest pc recovery and signal-frame translation; need
    `__riscv_{d,v}_ext_state` handling.
16. `kernel_api/arm64/syscall_emulation.cc`, `open_emulation.cc`: x86_64 host syscall quirks (`__NR_*` that exist only
    on x86, e.g. `open`, `stat`, `epoll_wait`); arm64 and riscv64 share asm-generic numbers → mostly passes through.
17. `program_runner/main.cc`: x86_64 host-specific stack/auxv/TLS handling; `android_api/digitalis_extra_proxy/*_trampolines.cc`
    (`#if __x86_64__` host call redirects / PLT stubs).

**Tests**
18. Many `*_test.cc` (`assembler_test.cc`, `bit_util_test.cc`, `mmap_test.cc`, `code_pool_test.cc`,
    `exec_region_*_test.cc`, `intrinsics_float_test.cc`, riscv64 interpreter tests) guard x86 paths; must compile
    cleanly on riscv64 host.

## Plan / guardrails (carried to later phases)
- Guard new host code with `#if defined(__riscv) && (__riscv_xlen == 64)` and `riscv64/` subdirs; never regress x86_64 host.
- Unimplemented `SemanticsPlayer` callbacks in `lite_translator/arm64_to_riscv64` MUST fall back to the Tier-0 interpreter
  per-instruction — never `nop` or drop flags.
- Planned RV64 regs: `s0`=`ThreadState*`, `s1`=guest `TPIDR_EL0`, `t0–t5` scratch (6-reg spill invariant),
  `a0–a7`+`s2–s11` block-local LRU cache over `x0–x30`/`sp`; `sp`/`tp`/`gp` reserved.
- Standalone harness: CMake/Ninja, `clang++ --target=riscv64-linux-gnu -march=rv64gcv_zba_zbb`, run under
  `qemu-riscv64 -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=128,zba=true,zbb=true`.
- Never modify `refs/` or `digitalis-meta/`.
- Code search note: this tree is not yet indexed by SpannerCG; index it (`spannercg-local-omni`) before Phase 1.
