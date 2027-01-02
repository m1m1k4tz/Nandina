# CMake toolchain file for cross-compiling Project Nandina (libnandina.so)
# against Android NDK r27c Bionic (riscv64-linux-android35) using host clang + lld.
#
# Usage inside nandina-rv64-dev:
#   cmake -S . -B build-riscv64-android -G Ninja \
#     -DCMAKE_TOOLCHAIN_FILE=cmake/android_riscv64_bionic.cmake \
#     -DCMAKE_BUILD_TYPE=Release \
#     -DNANDINA_ANDROID_NDK=/opt/android-ndk-r27c \
#     -DNANDINA_LIBDL_ANDROID_PATH=/opt/cuttlefish_rv64_libs/libdl_android.so

# Use Linux as CMake's host platform ID so CMake 3.28 skips Android-Determine.cmake
# (which rejects riscv64), while compiling/linking strictly against the NDK r27c
# riscv64-linux-android35 Bionic triple and sysroot.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(NANDINA_BIONIC ON CACHE BOOL "Link against Android Bionic (NDK)" FORCE)
set(NANDINA_ANDROID_API_LEVEL 35 CACHE STRING "Android API level" FORCE)

if(NOT DEFINED NANDINA_ANDROID_NDK)
  if(DEFINED ENV{ANDROID_NDK_HOME})
    set(NANDINA_ANDROID_NDK "$ENV{ANDROID_NDK_HOME}")
  else()
    set(NANDINA_ANDROID_NDK "/opt/android-ndk-r27c")
  endif()
endif()

set(_NDK_PREBUILT "${NANDINA_ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64")
set(CMAKE_SYSROOT "${_NDK_PREBUILT}/sysroot")
set(_TARGET_TRIPLE "riscv64-linux-android${NANDINA_ANDROID_API_LEVEL}")

set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_ASM_COMPILER clang)
set(CMAKE_C_COMPILER_TARGET "${_TARGET_TRIPLE}")
set(CMAKE_CXX_COMPILER_TARGET "${_TARGET_TRIPLE}")
set(CMAKE_ASM_COMPILER_TARGET "${_TARGET_TRIPLE}")

# Locate NDK clang resource dir for libclang_rt.builtins-riscv64-android.a.
file(GLOB _NDK_CLANG_RT_DIRS "${_NDK_PREBUILT}/lib/clang/*/lib/linux")
list(GET _NDK_CLANG_RT_DIRS 0 _NDK_CLANG_RT_DIR)
get_filename_component(_NDK_CLANG_RES_DIR "${_NDK_CLANG_RT_DIR}/../.." ABSOLUTE)

set(_NDK_LIBCXX_INCLUDE "${CMAKE_SYSROOT}/usr/include/c++/v1")
set(_NDK_ARCH_LIB_DIR "${CMAKE_SYSROOT}/usr/lib/riscv64-linux-android")
set(_NDK_API_LIB_DIR "${_NDK_ARCH_LIB_DIR}/${NANDINA_ANDROID_API_LEVEL}")

set(_COMMON_FLAGS "-march=rv64gcv_zba_zbb --sysroot=${CMAKE_SYSROOT}")
set(CMAKE_C_FLAGS_INIT "${_COMMON_FLAGS}")
set(CMAKE_ASM_FLAGS_INIT "${_COMMON_FLAGS}")
set(CMAKE_CXX_FLAGS_INIT "${_COMMON_FLAGS} -nostdinc++ -isystem ${_NDK_LIBCXX_INCLUDE}")

# Link against NDK libc++_static + libc++abi + builtins so libnandina.so has
# zero dependency on host libc++_shared.so when loaded by Zygote / linker64.
set(_COMMON_LINK_FLAGS
  "-fuse-ld=lld -nostdlib++ -rtlib=compiler-rt -unwindlib=none -resource-dir=${_NDK_CLANG_RES_DIR} --sysroot=${CMAKE_SYSROOT} -L${_NDK_API_LIB_DIR} -L${_NDK_ARCH_LIB_DIR}"
)
set(CMAKE_SHARED_LINKER_FLAGS_INIT
  "${_COMMON_LINK_FLAGS} ${_NDK_ARCH_LIB_DIR}/libc++_static.a ${_NDK_ARCH_LIB_DIR}/libc++abi.a ${_NDK_CLANG_RT_DIR}/libclang_rt.builtins-riscv64-android.a"
)
set(CMAKE_EXE_LINKER_FLAGS_INIT
  "${_COMMON_LINK_FLAGS} ${_NDK_ARCH_LIB_DIR}/libc++_static.a ${_NDK_ARCH_LIB_DIR}/libc++abi.a ${_NDK_CLANG_RT_DIR}/libclang_rt.builtins-riscv64-android.a"
)

set(CMAKE_FIND_ROOT_PATH "${CMAKE_SYSROOT}")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
