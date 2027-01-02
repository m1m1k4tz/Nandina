cmake_minimum_required(VERSION 3.24)
project(nandina LANGUAGES C CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(
  -Wall
  -Wextra
  -Wno-unused-parameter
  -Wno-missing-field-initializers
  -fno-exceptions
  -fno-rtti
)

add_compile_definitions(
  ANDROID
  BERBERIS_GUEST_LP64
  NATIVE_BRIDGE_GUEST_ARCH_ARM64
)

set(NANDINA_GEN_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/gen_include)
set(NANDINA_GEN_ASM_DIR ${NANDINA_GEN_INCLUDE_DIR}/berberis/assembler)
file(MAKE_DIRECTORY ${NANDINA_GEN_ASM_DIR})

set(NANDINA_ASM_COMMON_INL ${NANDINA_GEN_ASM_DIR}/gen_assembler_common_riscv-inl.h)
set(NANDINA_ASM_RV64_INL ${NANDINA_GEN_ASM_DIR}/gen_assembler_riscv64-inl.h)
set(NANDINA_ASM_RV64_USING_INL ${NANDINA_GEN_ASM_DIR}/gen_assembler_riscv64-using-inl.h)
set(NANDINA_JNI_TRAMPOLINES_INL ${NANDINA_GEN_INCLUDE_DIR}/jni_trampolines-inl.h)

add_custom_command(
  OUTPUT ${NANDINA_ASM_COMMON_INL} ${NANDINA_ASM_RV64_INL}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/assembler/gen_asm.py
    --binary-assembler
    ${NANDINA_ASM_COMMON_INL}
    ${NANDINA_ASM_RV64_INL}
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv.json
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv64.json
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/gen_asm.py
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/asm_defs.py
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv.json
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv64.json
  COMMENT "Generating RV64 assembler headers"
)

add_custom_command(
  OUTPUT ${NANDINA_ASM_RV64_USING_INL}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/assembler/gen_asm.py
    --using
    ${NANDINA_ASM_RV64_USING_INL}
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv.json
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv64.json
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/gen_asm.py
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/asm_defs.py
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv.json
    ${CMAKE_CURRENT_SOURCE_DIR}/assembler/instructions/insn_def_riscv64.json
  COMMENT "Generating RV64 assembler using-declarations"
)

add_custom_target(nandina_gen_asm DEPENDS
  ${NANDINA_ASM_COMMON_INL}
  ${NANDINA_ASM_RV64_INL}
  ${NANDINA_ASM_RV64_USING_INL}
)

add_custom_command(
  OUTPUT ${NANDINA_JNI_TRAMPOLINES_INL}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/jni/gen_jni_trampolines.py
    ${NANDINA_JNI_TRAMPOLINES_INL}
    ${CMAKE_CURRENT_SOURCE_DIR}/jni/api.json
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/jni/gen_jni_trampolines.py
    ${CMAKE_CURRENT_SOURCE_DIR}/jni/api.json
  COMMENT "Generating JNI trampoline dispatch table"
)

add_custom_target(nandina_gen_jni DEPENDS
  ${NANDINA_JNI_TRAMPOLINES_INL}
)

option(NANDINA_BIONIC "Build against Android Bionic sysroot (NDK)" OFF)

set(NANDINA_INCLUDE_DIRS
  ${NANDINA_GEN_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/refs/native_bridge_support/guest_state/include
  ${CMAKE_CURRENT_SOURCE_DIR}/refs/native_bridge_support/guest_state_accessor/include
  ${CMAKE_CURRENT_SOURCE_DIR}/refs/native_bridge_support/android_api/linker/include
  ${CMAKE_CURRENT_SOURCE_DIR}/android_api/digitalis_extra_proxy/include
  ${CMAKE_CURRENT_SOURCE_DIR}/proxy_loader/include
  ${CMAKE_CURRENT_SOURCE_DIR}/assembler/include
  ${CMAKE_CURRENT_SOURCE_DIR}/base/include
  ${CMAKE_CURRENT_SOURCE_DIR}/calling_conventions/include
  ${CMAKE_CURRENT_SOURCE_DIR}/code_gen_lib/arm64_to_all/include
  ${CMAKE_CURRENT_SOURCE_DIR}/code_gen_lib/include
  ${CMAKE_CURRENT_SOURCE_DIR}/decoder/include
  ${CMAKE_CURRENT_SOURCE_DIR}/device_arch_info/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_abi/arm64/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_abi/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_loader/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_os_primitives/arm64/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_os_primitives/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_state/arm64/include
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_state/include
  ${CMAKE_CURRENT_SOURCE_DIR}/instrument/include
  ${CMAKE_CURRENT_SOURCE_DIR}/interpreter/arm64/include
  ${CMAKE_CURRENT_SOURCE_DIR}/interpreter/include
  ${CMAKE_CURRENT_SOURCE_DIR}/intrinsics/all_to_riscv64/include
  ${CMAKE_CURRENT_SOURCE_DIR}/intrinsics/arm64_to_all/include
  ${CMAKE_CURRENT_SOURCE_DIR}/intrinsics/include
  ${CMAKE_CURRENT_SOURCE_DIR}/jni/include
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel_api/arm64/include
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel_api/include
  ${CMAKE_CURRENT_SOURCE_DIR}/lite_translator/include
  ${CMAKE_CURRENT_SOURCE_DIR}/native_activity/include
  ${CMAKE_CURRENT_SOURCE_DIR}/native_bridge/include
  ${CMAKE_CURRENT_SOURCE_DIR}/program_runner/include
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime_primitives/include
  ${CMAKE_CURRENT_SOURCE_DIR}/tiny_loader/include
)
if(NANDINA_BIONIC)
  # Let NDK Bionic headers win for android/fdsan.h, android/log.h, jni.h,
  # sys/system_properties.h, etc.; fall back to shims only for AOSP-internal
  # headers (android-base/*, cutils/log.h, procinfo/process_map.h, ziparchive/*).
  add_compile_options("SHELL:-idirafter ${CMAKE_CURRENT_SOURCE_DIR}/cmake/android_shims")
else()
  list(INSERT NANDINA_INCLUDE_DIRS 1 ${CMAKE_CURRENT_SOURCE_DIR}/cmake/android_shims)
endif()

set(NANDINA_CORE_SRCS
  # assembler
  assembler/machine_code.cc

  # base
  base/boot_profiler.cc
  base/config_globals.cc
  base/exec_region.cc
  base/format_buffer.cc
  base/large_mmap.cc
  base/mapped_file_fragment.cc
  base/maps_snapshot.cc
  base/memfd_backed_mmap.cc
  base/mmap_posix.cc
  base/prctl_helpers.cc
  base/raw_syscall_riscv64.S
  base/tracing.cc

  # device_arch_info
  device_arch_info/riscv64/capabilities.cc

  # tiny_loader
  tiny_loader/tiny_loader.cc
  tiny_loader/tiny_symbol_table.cc

  # proxy_loader
  proxy_loader/proxy_library_builder.cc
  proxy_loader/proxy_loader.cc

  # guest_state (arm64)
  guest_state/guest_state.cc
  guest_state/arm64/get_cpu_state.cc
  guest_state/arm64/guest_state_arch.cc

  # guest_loader (arm64)
  guest_loader/app_process.cc
  guest_loader/guest_loader.cc
  guest_loader/linker_callbacks.cc
  guest_loader/linker_debug.cc
  guest_loader/arm64/guest_loader_arch.cc
  guest_loader/arm64/linker_callbacks_arch.cc

  # guest_os_primitives (arm64 on riscv64)
  guest_os_primitives/guest_map_shadow.cc
  guest_os_primitives/guest_signal_action.cc
  guest_os_primitives/guest_signal_action_arch.cc
  guest_os_primitives/guest_signal_handling.cc
  guest_os_primitives/guest_signal_handling_arch.cc
  guest_os_primitives/guest_thread.cc
  guest_os_primitives/guest_thread_clone.cc
  guest_os_primitives/guest_thread_key.cc
  guest_os_primitives/guest_thread_manager.cc
  guest_os_primitives/guest_thread_map.cc
  guest_os_primitives/guest_thread_pthread_create.cc
  guest_os_primitives/guest_thread_pthread_create_arch.cc
  guest_os_primitives/speculative_smc.cc
  guest_os_primitives/unmap_and_exit_riscv64.cc
  guest_os_primitives/arm64/gen_syscall_numbers_riscv64.cc
  guest_os_primitives/arm64/guest_setjmp.cc
  guest_os_primitives/arm64/guest_signal.cc

  # guest_abi (arm64)
  guest_abi/arm64/guest_call.cc

  # instrument
  instrument/instrument.cc

  # interpreter (arm64 on riscv64)
  interpreter/arm64/faulty_memory_accesses_riscv64.cc
  interpreter/arm64/interpreter-main.cc

  # intrinsics (arm64 + all_to_riscv64 VLA RVV/Zvkn hooks)
  intrinsics/arm64_to_all/intrinsics.cc
  intrinsics/all_to_riscv64/vla_rvv_hooks.cc

  # kernel_api (arm64)
  kernel_api/exec_emulation.cc
  kernel_api/fcntl_emulation.cc
  kernel_api/main_executable_real_path_emulation.cc
  kernel_api/open_emulation.cc
  kernel_api/runtime_bridge.cc
  kernel_api/sigevent_emulation.cc
  kernel_api/sys_mman_emulation.cc
  kernel_api/sys_prctl_emulation.cc
  kernel_api/sys_ptrace_emulation.cc
  kernel_api/unistd_emulation.cc
  kernel_api/arm64/epoll_emulation.cc
  kernel_api/arm64/open_emulation.cc
  kernel_api/arm64/syscall_emulation.cc
  kernel_api/arm64/syscall_emulation_arch.cc

  # code_gen_lib (all_to_riscv64)
  code_gen_lib/all_to_riscv64/code_gen_lib.cc
  code_gen_lib/all_to_riscv64/gen_wrapper.cc

  # lite_translator (arm64_to_riscv64)
  lite_translator/arm64_to_riscv64/lite_translate_region.cc
  lite_translator/arm64_to_riscv64/lite_translator.cc
  lite_translator/arm64_to_riscv64/lite_translator_scalar.cc
  lite_translator/arm64_to_riscv64/lite_translator_fp_neon.cc
  lite_translator/arm64_to_riscv64/stack_frame_fsm.cc

  # runtime_primitives
  runtime_primitives/checks_arm64.cc
  runtime_primitives/code_pool.cc
  runtime_primitives/crash_reporter.cc
  runtime_primitives/exec_region_anonymous.cc
)
if(NANDINA_BIONIC)
  list(APPEND NANDINA_CORE_SRCS runtime_primitives/exec_region_elf_backed.cc)
endif()
list(APPEND NANDINA_CORE_SRCS
  runtime_primitives/guest_code_region.cc
  runtime_primitives/guest_function_wrapper_impl.cc
  runtime_primitives/host_entries.cc
  runtime_primitives/host_function_wrapper_impl.cc
  runtime_primitives/indirect_branch_pic.cc
  runtime_primitives/interpret_helpers_arm64.cc
  runtime_primitives/known_guest_function_wrapper.cc
  runtime_primitives/memory_region_reservation.cc
  runtime_primitives/platform.cc
  runtime_primitives/profiler_interface.cc
  runtime_primitives/recovery_code.cc
  runtime_primitives/signal_queue.cc
  runtime_primitives/translation_cache.cc
  runtime_primitives/virtual_guest_call_frame.cc
  runtime_primitives/virtual_guest_call_frame_arm64.cc

  # runtime (arm64 on riscv64)
  runtime/berberis.cc
  runtime/disk_translation_cache.cc
  runtime/execute_guest.cc
  runtime/execute_guest_call.cc
  runtime/runtime_library.cc
  runtime/runtime_library_riscv64.cc
  runtime/translator.cc
  runtime/arm64/elf_signature_scanner.cc
  runtime/arm64/init_guest_arch.cc
  runtime/arm64/run_guest_call.cc
  runtime/arm64/tier2_worker.cc
  runtime/arm64/translator.cc
  runtime/arm64/translator_riscv64.cc
)

set(NANDINA_BRIDGE_SRCS
  # jni
  jni/guest_jni_trampolines.cc
  jni/jni_trampolines.cc

  # native_activity
  native_activity/native_activity_wrapper.cc

  # native_bridge (arm64)
  native_bridge/native_bridge.cc
  native_bridge/arm64/native_bridge.cc
  native_bridge/arm64/digitalis_app_support.cc

  # digitalis_extra_proxy (arm64 on x86_64/riscv64)
  android_api/digitalis_extra_proxy/digitalis_extra_libbinder_ndk_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libc_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libcamera2ndk_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libegl_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libglesv2_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libm_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libnativehelper_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libnativewindow_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libvulkan_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_extra_libwebviewchromium_plat_support_trampolines.cc
  android_api/digitalis_extra_proxy/digitalis_host_call_redirect.cc
  android_api/digitalis_extra_proxy/named_trampoline_override.cc
)

add_library(nandina_core STATIC ${NANDINA_CORE_SRCS})
add_dependencies(nandina_core nandina_gen_asm)
set_target_properties(nandina_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(nandina_core PUBLIC ${NANDINA_INCLUDE_DIRS})
target_include_directories(nandina_core PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_loader
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_os_primitives
  ${CMAKE_CURRENT_SOURCE_DIR}/guest_os_primitives/arm64
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel_api
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime/arm64
)
set(NANDINA_PLATFORM_LIBS pthread dl atomic m)
if(NANDINA_BIONIC OR CMAKE_SYSTEM_NAME STREQUAL "Android")
  set(NANDINA_PLATFORM_LIBS dl log m)
  if(NANDINA_LIBDL_ANDROID_PATH AND EXISTS "${NANDINA_LIBDL_ANDROID_PATH}")
    list(APPEND NANDINA_PLATFORM_LIBS "${NANDINA_LIBDL_ANDROID_PATH}")
  endif()
endif()

target_link_libraries(nandina_core PUBLIC ${NANDINA_PLATFORM_LIBS})

# Shared Android NativeBridge library: libnandina.so
add_library(nandina SHARED ${NANDINA_BRIDGE_SRCS})
add_dependencies(nandina nandina_gen_asm nandina_gen_jni)
set_target_properties(nandina PROPERTIES
  OUTPUT_NAME nandina
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(nandina PUBLIC ${NANDINA_INCLUDE_DIRS})
target_include_directories(nandina PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/jni
  ${CMAKE_CURRENT_SOURCE_DIR}/native_bridge
  ${CMAKE_CURRENT_SOURCE_DIR}/android_api/digitalis_extra_proxy
)
target_link_libraries(nandina
  PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,nandina_core>
  PUBLIC ${NANDINA_PLATFORM_LIBS}
)

add_executable(nandina_program_runner_arm64
  program_runner/main.cc
  program_runner/program_runner.cc
)
target_link_libraries(nandina_program_runner_arm64 PRIVATE nandina_core)

# Statically linked RV64 program runner for direct execution on Android Bionic
# (Cuttlefish RISC-V64) without requiring host glibc ld-linux-riscv64.
add_executable(nandina_program_runner_arm64_static
  program_runner/main.cc
  program_runner/program_runner.cc
)
target_link_libraries(nandina_program_runner_arm64_static PRIVATE nandina_core)
target_link_options(nandina_program_runner_arm64_static PRIVATE -static)

# Native RISC-V64 static baseline of the raymarcher benchmark (for overhead ratio).
add_executable(raymarcher_riscv64
  examples/raymarcher_arm64.cc
)
target_compile_options(raymarcher_riscv64 PRIVATE -O2)
target_link_options(raymarcher_riscv64 PRIVATE -static)

# Native RISC-V64 static baseline of the CLI hotspot suite.
add_executable(bench_hotspots_riscv64
  examples/bench_hotspots_arm64.cc
)
target_compile_options(bench_hotspots_riscv64 PRIVATE -O2)
target_link_options(bench_hotspots_riscv64 PRIVATE -static)

enable_testing()

# Phase 4A: AOSP native_bridge_support RV64 patcher & Soong/PRODUCT_PACKAGES validator.
# Never mutates refs/native_bridge_support in-place; operates on a temp copy in
# ${CMAKE_CURRENT_BINARY_DIR}/nbs_check.
set(NANDINA_NBS_PATCHER "${CMAKE_CURRENT_SOURCE_DIR}/aosp_patches/apply_aosp_riscv64_native_bridge.py")
set(NANDINA_NBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/refs/native_bridge_support")
set(NANDINA_NBS_WORK_DIR "${CMAKE_CURRENT_BINARY_DIR}/nbs_check")

if(EXISTS "${NANDINA_NBS_DIR}/Android.bp")
  set(NANDINA_AOSP_WIRING_CMD
    python3 "${NANDINA_NBS_PATCHER}"
      --nbs-dir "${NANDINA_NBS_DIR}"
      --nandina-dir "${CMAKE_CURRENT_SOURCE_DIR}"
      --work-dir "${NANDINA_NBS_WORK_DIR}"
      --dry-run
  )
else()
  set(NANDINA_AOSP_WIRING_CMD
    python3 "${NANDINA_NBS_PATCHER}"
      --nandina-dir "${CMAKE_CURRENT_SOURCE_DIR}"
      --work-dir "${NANDINA_NBS_WORK_DIR}"
      --self-test
  )
endif()

add_test(
  NAME nandina_phase4_aosp_wiring_test
  COMMAND ${NANDINA_AOSP_WIRING_CMD}
)

add_custom_target(nandina_check_aosp_wiring
  COMMAND ${NANDINA_AOSP_WIRING_CMD}
  COMMENT "Validating AOSP native_bridge_support RV64 patcher and enable_arm64_to_riscv64.mk wiring"
)

# Phase 4B: Cross-compiled ARM64 (arm64-v8a) dynamic guest JNI test library
# (libnandina_test_guest_jni.so) and official CLI raymarcher benchmark
# (raymarcher_arm64). Built automatically when an AArch64 cross-compiler is
# available on the build host.
find_program(NANDINA_AARCH64_CXX
  NAMES aarch64-linux-gnu-g++
  NO_CMAKE_FIND_ROOT_PATH
)
find_program(NANDINA_AARCH64_CC
  NAMES aarch64-linux-gnu-gcc
  NO_CMAKE_FIND_ROOT_PATH
)
find_program(NANDINA_HOST_CLANGXX
  NAMES clang++
  NO_CMAKE_FIND_ROOT_PATH
)
find_program(NANDINA_HOST_LLD
  NAMES ld.lld
  NO_CMAKE_FIND_ROOT_PATH
)

set(NANDINA_TEST_GUEST_JNI_SO "${CMAKE_CURRENT_BINARY_DIR}/libnandina_test_guest_jni.so")
set(NANDINA_BUILD_TEST_GUEST_JNI OFF)

if(NANDINA_AARCH64_CXX)
  set(NANDINA_TEST_GUEST_JNI_CMD
    ${NANDINA_AARCH64_CXX}
      -std=c++20
      -O2
      -shared
      -fPIC
      -nostdlib
      -fno-exceptions
      -fno-rtti
      -fno-builtin
      -Wall
      -Wextra
      -Wl,--hash-style=both
      -Wl,-z,noexecstack
      -Wl,--allow-shlib-undefined
      -Wl,-soname,libnandina_test_guest_jni.so
      -I${CMAKE_CURRENT_SOURCE_DIR}/cmake/android_shims
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_jni_test_lib_arm64.cc
      -o ${NANDINA_TEST_GUEST_JNI_SO}
  )
  set(NANDINA_BUILD_TEST_GUEST_JNI ON)
elseif(NANDINA_AARCH64_CC)
  set(NANDINA_TEST_GUEST_JNI_CMD
    ${NANDINA_AARCH64_CC}
      -x c++
      -std=c++20
      -O2
      -shared
      -fPIC
      -nostdlib
      -fno-exceptions
      -fno-rtti
      -fno-builtin
      -Wall
      -Wextra
      -Wl,--hash-style=both
      -Wl,-z,noexecstack
      -Wl,--allow-shlib-undefined
      -Wl,-soname,libnandina_test_guest_jni.so
      -I${CMAKE_CURRENT_SOURCE_DIR}/cmake/android_shims
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_jni_test_lib_arm64.cc
      -o ${NANDINA_TEST_GUEST_JNI_SO}
  )
  set(NANDINA_BUILD_TEST_GUEST_JNI ON)
elseif(NANDINA_HOST_CLANGXX AND NANDINA_HOST_LLD AND EXISTS "/usr/aarch64-linux-gnu/include/stdint.h")
  set(NANDINA_TEST_GUEST_JNI_CMD
    ${NANDINA_HOST_CLANGXX}
      --target=aarch64-linux-gnu
      -fuse-ld=lld
      -std=c++20
      -O2
      -shared
      -fPIC
      -nostdlib
      -fno-exceptions
      -fno-rtti
      -fno-builtin
      -Wall
      -Wextra
      -Wl,--hash-style=both
      -Wl,-z,noexecstack
      -Wl,--allow-shlib-undefined
      -Wl,-soname,libnandina_test_guest_jni.so
      -isystem /usr/aarch64-linux-gnu/include
      -I${CMAKE_CURRENT_SOURCE_DIR}/cmake/android_shims
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_jni_test_lib_arm64.cc
      -o ${NANDINA_TEST_GUEST_JNI_SO}
  )
  set(NANDINA_BUILD_TEST_GUEST_JNI ON)
endif()

if(NANDINA_BUILD_TEST_GUEST_JNI)
  add_custom_command(
    OUTPUT ${NANDINA_TEST_GUEST_JNI_SO}
    COMMAND ${NANDINA_TEST_GUEST_JNI_CMD}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_jni_test_lib_arm64.cc
      ${CMAKE_CURRENT_SOURCE_DIR}/cmake/android_shims/jni.h
    COMMENT "Cross-compiling freestanding ARM64 dynamic guest JNI library (libnandina_test_guest_jni.so)"
  )
  add_custom_target(nandina_test_guest_jni ALL DEPENDS ${NANDINA_TEST_GUEST_JNI_SO})
else()
  message(STATUS "AArch64 cross-compiler not found; skipping libnandina_test_guest_jni.so")
endif()

if(NANDINA_AARCH64_CXX)
  set(NANDINA_RAYMARCHER_ARM64 "${CMAKE_CURRENT_BINARY_DIR}/raymarcher_arm64")
  add_custom_command(
    OUTPUT ${NANDINA_RAYMARCHER_ARM64}
    COMMAND ${NANDINA_AARCH64_CXX}
      -std=c++17
      -O2
      -static
      -Wall
      -Wextra
      -fno-exceptions
      -fno-rtti
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/raymarcher_arm64.cc
      -o ${NANDINA_RAYMARCHER_ARM64}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/raymarcher_arm64.cc
    COMMENT "Cross-compiling official ARM64 CLI raymarcher benchmark (raymarcher_arm64)"
  )
  add_custom_target(raymarcher_arm64_target ALL DEPENDS ${NANDINA_RAYMARCHER_ARM64})

  set(NANDINA_BENCH_RVA23_ARM64 "${CMAKE_CURRENT_BINARY_DIR}/bench_rva23_arm64")
  add_custom_command(
    OUTPUT ${NANDINA_BENCH_RVA23_ARM64}
    COMMAND ${NANDINA_AARCH64_CXX}
      -std=c++17
      -O2
      -static
      -Wall
      -Wextra
      -fno-exceptions
      -fno-rtti
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/bench_rva23_arm64.cc
      -o ${NANDINA_BENCH_RVA23_ARM64}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/bench_rva23_arm64.cc
    COMMENT "Cross-compiling ARM64 RVA23 microbenchmark (bench_rva23_arm64)"
  )
  add_custom_target(bench_rva23_arm64_target ALL DEPENDS ${NANDINA_BENCH_RVA23_ARM64})

  set(NANDINA_BENCH_HOTSPOTS_ARM64 "${CMAKE_CURRENT_BINARY_DIR}/bench_hotspots_arm64")
  add_custom_command(
    OUTPUT ${NANDINA_BENCH_HOTSPOTS_ARM64}
    COMMAND ${NANDINA_AARCH64_CXX}
      -std=c++17
      -O2
      -static
      -Wall
      -Wextra
      -fno-exceptions
      -fno-rtti
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/bench_hotspots_arm64.cc
      -o ${NANDINA_BENCH_HOTSPOTS_ARM64}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/examples/bench_hotspots_arm64.cc
    COMMENT "Cross-compiling ARM64 CLI hotspot test suite (bench_hotspots_arm64)"
  )
  add_custom_target(bench_hotspots_arm64_target ALL DEPENDS ${NANDINA_BENCH_HOTSPOTS_ARM64})

  set(NANDINA_MINIJIT_SMC_TEST_ARM64 "${CMAKE_CURRENT_BINARY_DIR}/guest_minijit_smc_test_arm64")
  add_custom_command(
    OUTPUT ${NANDINA_MINIJIT_SMC_TEST_ARM64}
    COMMAND ${NANDINA_AARCH64_CXX}
      -std=c++17
      -O2
      -static
      -Wall
      -Wextra
      -fno-exceptions
      -fno-rtti
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_minijit_smc_test_arm64.cc
      -o ${NANDINA_MINIJIT_SMC_TEST_ARM64}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_minijit_smc_test_arm64.cc
    COMMENT "Cross-compiling ARM64 mini-JIT SMC & guard-page trap test (guest_minijit_smc_test_arm64)"
  )
  add_custom_target(guest_minijit_smc_test_arm64_target ALL
    DEPENDS ${NANDINA_MINIJIT_SMC_TEST_ARM64}
  )

  add_test(
    NAME nandina_phase5_minijit_smc_test_interpreter
    COMMAND nandina_program_runner_arm64 "${NANDINA_MINIJIT_SMC_TEST_ARM64}"
  )
  set_tests_properties(nandina_phase5_minijit_smc_test_interpreter PROPERTIES
    ENVIRONMENT "NANDINA_MODE=interpreter"
  )

  add_test(
    NAME nandina_phase5_minijit_smc_test_lite
    COMMAND nandina_program_runner_arm64 "${NANDINA_MINIJIT_SMC_TEST_ARM64}"
  )
  set_tests_properties(nandina_phase5_minijit_smc_test_lite PROPERTIES
    ENVIRONMENT "NANDINA_MODE=lite"
  )

  # Phase 6: Dynamically linked (non-static, ET_DYN PIE with PT_INTERP)
  # AArch64 Linux C++17 guest test binary executed under NANDINA_SYSROOT.
  set(NANDINA_DYNAMIC_LINUX_TEST_ARM64 "${CMAKE_CURRENT_BINARY_DIR}/guest_dynamic_linux_test_arm64")
  add_custom_command(
    OUTPUT ${NANDINA_DYNAMIC_LINUX_TEST_ARM64}
    COMMAND ${NANDINA_AARCH64_CXX}
      -std=c++17
      -O2
      -fPIE
      -pie
      -Wall
      -Wextra
      -fno-exceptions
      -fno-rtti
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_dynamic_linux_test_arm64.cc
      -lm
      -o ${NANDINA_DYNAMIC_LINUX_TEST_ARM64}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/guest_dynamic_linux_test_arm64.cc
    COMMENT "Cross-compiling dynamic Linux AArch64 C++17 guest test (guest_dynamic_linux_test_arm64)"
  )
  add_custom_target(guest_dynamic_linux_test_arm64_target ALL
    DEPENDS ${NANDINA_DYNAMIC_LINUX_TEST_ARM64}
  )

  if(EXISTS "/usr/aarch64-linux-gnu/lib/ld-linux-aarch64.so.1")
    add_test(
      NAME nandina_phase6_dynamic_linux_test
      COMMAND nandina_program_runner_arm64 "${NANDINA_DYNAMIC_LINUX_TEST_ARM64}" ctest
    )
    set_tests_properties(nandina_phase6_dynamic_linux_test PROPERTIES
      ENVIRONMENT "NANDINA_MODE=lite;NANDINA_SYSROOT=/usr/aarch64-linux-gnu"
    )
  endif()
else()
  message(STATUS "aarch64-linux-gnu-g++ not found; skipping raymarcher_arm64, guest_minijit_smc_test_arm64, and guest_dynamic_linux_test_arm64 targets")
endif()

set(NANDINA_GTEST_DIR "/usr/src/googletest" CACHE PATH "Path to googletest sources")
if(EXISTS "${NANDINA_GTEST_DIR}/CMakeLists.txt")
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  add_subdirectory("${NANDINA_GTEST_DIR}" googletest_build EXCLUDE_FROM_ALL)

  set(NANDINA_HOST_TEST_SRCS
    device_arch_info/riscv64/capabilities_test.cc
    tests/nandina_phase1_host_test.cc
    tests/nandina_phase3_native_bridge_test.cc
    tests/nandina_phase5_rva23_asm_test.cc
    tests/nandina_phase5_rva23_lockstep_test.cc
    tests/nandina_phase6_crypto_test.cc
    tests/nandina_phase6_disk_cache_test.cc
    tests/nandina_pr3_tso_tier2_pgo_test.cc
    tests/nandina_pr4_smc_deopt_vla_hooks_test.cc
    tests/nandina_boot_optimizations_test.cc
    assembler/rv64_assembler_test.cc
    lite_translator/arm64_to_riscv64/lite_translator_arm64_to_riscv64_lockstep_test.cc
    guest_state/arm64/get_cpu_state_test.cc
    calling_conventions/calling_conventions_riscv64_test.cc
    calling_conventions/calling_conventions_arm64_test.cc
    guest_abi/arm64/guest_arguments_test.cc
    guest_abi/arm64/guest_params_test.cc
    guest_abi/guest_function_wrapper_signature_test.cc
    runtime_primitives/translation_cache_test.cc
    runtime_primitives/signal_queue_test.cc
    base/bit_util_test.cc
    base/format_buffer_test.cc
  )
  if(NANDINA_BUILD_TEST_GUEST_JNI)
    list(APPEND NANDINA_HOST_TEST_SRCS
      tests/nandina_phase4_dynamic_apk_sim_test.cc
    )
  endif()

  add_executable(nandina_host_tests ${NANDINA_HOST_TEST_SRCS})
  add_dependencies(nandina_host_tests nandina)
  if(NANDINA_BUILD_TEST_GUEST_JNI)
    add_dependencies(nandina_host_tests nandina_test_guest_jni)
    target_compile_definitions(nandina_host_tests PRIVATE
      NANDINA_TEST_GUEST_JNI_SO_PATH="${NANDINA_TEST_GUEST_JNI_SO}"
    )
  endif()
  set_target_properties(nandina_host_tests PROPERTIES
    BUILD_RPATH "$<TARGET_FILE_DIR:nandina>"
  )
  target_include_directories(nandina_host_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/native_bridge
  )
  target_compile_definitions(nandina_host_tests PRIVATE
    NANDINA_SHARED_LIB_PATH="$<TARGET_FILE:nandina>"
  )
  target_link_libraries(nandina_host_tests PRIVATE nandina GTest::gtest_main)
  add_test(NAME nandina_host_tests COMMAND nandina_host_tests)
endif()
