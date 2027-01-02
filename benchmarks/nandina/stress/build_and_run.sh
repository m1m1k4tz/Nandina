#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_ROOT="${SCRIPT_DIR}/build"
ANDROID_PLATFORM="${ANDROID_PLATFORM:-android-26}"
REMOTE_ARM64="/data/local/tmp/nandina_stress_arm64"
REMOTE_RV64="/data/local/tmp/nandina_stress_riscv64"
BUILD_ONLY=0
ABIS="${ABIS:-arm64-v8a riscv64}"

usage() {
  cat <<'EOF'
Usage: build_and_run.sh [--build-only] [--abis "arm64-v8a riscv64"] [--help]

Builds the standalone C++17 Nandina stress-test harness for arm64-v8a (translated
via Nandina) and native riscv64 (baseline), pushes available binaries to
/data/local/tmp/nandina_stress_{arm64,riscv64} over ADB, and executes them.

Environment overrides:
  ANDROID_NDK_HOME / ANDROID_NDK_ROOT / NDK_HOME  Path to Android NDK (r26+)
  ANDROID_PLATFORM                                Default: android-26
  ANDROID_SERIAL                                  Target ADB device serial
  RV64_CMAKE_TOOLCHAIN                            Optional CMake toolchain for native riscv64
  ABIS                                            Space-separated ABIs (default: "arm64-v8a riscv64")
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --build-only)
      BUILD_ONLY=1
      shift
      ;;
    --abis)
      ABIS="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

find_ndk() {
  local candidate=""
  for var in ANDROID_NDK_HOME ANDROID_NDK_ROOT NDK_HOME; do
    eval "candidate=\${${var}:-}"
    if [ -n "${candidate}" ] && [ -f "${candidate}/build/cmake/android.toolchain.cmake" ]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  local sdk_ndk_root="${HOME}/Library/Android/sdk/ndk"
  if [ -d "${sdk_ndk_root}" ]; then
    candidate="$(ls -1 "${sdk_ndk_root}" 2>/dev/null | sort -V | tail -n 1 || true)"
    if [ -n "${candidate}" ] && [ -f "${sdk_ndk_root}/${candidate}/build/cmake/android.toolchain.cmake" ]; then
      printf '%s\n' "${sdk_ndk_root}/${candidate}"
      return 0
    fi
  fi

  return 1
}

if ! command -v cmake >/dev/null 2>&1; then
  echo "Error: 'cmake' not found in PATH. Install with: brew install cmake" >&2
  exit 1
fi

NDK_DIR="$(find_ndk || true)"
if [ -z "${NDK_DIR}" ]; then
  cat >&2 <<'EOF'
Error: Android NDK (r26+) not found.
Set ANDROID_NDK_HOME (or install via Android Studio SDK Manager / sdkmanager "ndk;26.3.11579264").
EOF
  exit 1
fi

NDK_TOOLCHAIN="${NDK_DIR}/build/cmake/android.toolchain.cmake"
echo "Using Android NDK: ${NDK_DIR}"

GENERATOR_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GENERATOR_ARGS=(-G Ninja)
fi

BUILT_ARM64=""
BUILT_RV64=""

build_abi() {
  local abi="$1"
  local build_dir="${BUILD_ROOT}-${abi}"
  local toolchain="${NDK_TOOLCHAIN}"
  local extra_args=(-DANDROID_ABI="${abi}" -DANDROID_PLATFORM="${ANDROID_PLATFORM}")

  if [ "${abi}" = "riscv64" ] && [ -n "${RV64_CMAKE_TOOLCHAIN:-}" ]; then
    toolchain="${RV64_CMAKE_TOOLCHAIN}"
    extra_args=()
  fi

  echo "Building ${abi} -> ${build_dir}"
  if ! cmake -S "${SCRIPT_DIR}" -B "${build_dir}" \
      "${GENERATOR_ARGS[@]}" \
      -DCMAKE_TOOLCHAIN_FILE="${toolchain}" \
      "${extra_args[@]}" \
      -DCMAKE_BUILD_TYPE=Release; then
    if [ "${abi}" = "riscv64" ]; then
      echo "[WARN] Native riscv64 configure failed (NDK may lack riscv64 sysroot); skipping riscv64 baseline." >&2
      return 0
    fi
    return 1
  fi

  cmake --build "${build_dir}"
  local bin_path="${build_dir}/nandina_stress"
  if [ ! -f "${bin_path}" ]; then
    echo "Error: expected binary not found at ${bin_path}" >&2
    return 1
  fi
  echo "Built: ${bin_path}"

  if [ "${abi}" = "arm64-v8a" ]; then
    BUILT_ARM64="${bin_path}"
  elif [ "${abi}" = "riscv64" ]; then
    BUILT_RV64="${bin_path}"
  fi
}

for abi in ${ABIS}; do
  build_abi "${abi}"
done

if [ -z "${BUILT_ARM64}" ] && [ -z "${BUILT_RV64}" ]; then
  echo "Error: no stress binaries were built." >&2
  exit 1
fi

if [ "${BUILD_ONLY}" -eq 1 ]; then
  exit 0
fi

if ! command -v adb >/dev/null 2>&1; then
  echo "Error: 'adb' not found in PATH. Install Android platform-tools." >&2
  exit 1
fi

ADB_CMD=(adb)
if [ -n "${ANDROID_SERIAL:-}" ]; then
  ADB_CMD=(adb -s "${ANDROID_SERIAL}")
fi

if ! "${ADB_CMD[@]}" get-state >/dev/null 2>&1; then
  echo "Error: no active ADB device detected. Check 'adb devices'." >&2
  "${ADB_CMD[@]}" devices >&2 || true
  exit 1
fi

if [ -n "${BUILT_ARM64}" ]; then
  echo "Pushing arm64-v8a -> ${REMOTE_ARM64}"
  "${ADB_CMD[@]}" push "${BUILT_ARM64}" "${REMOTE_ARM64}"
  "${ADB_CMD[@]}" shell "chmod 755 ${REMOTE_ARM64}"
  echo ""
  echo "=== Running arm64-v8a (translated via Nandina) ==="
  "${ADB_CMD[@]}" shell "${REMOTE_ARM64}"
fi

if [ -n "${BUILT_RV64}" ]; then
  echo "Pushing riscv64 -> ${REMOTE_RV64}"
  "${ADB_CMD[@]}" push "${BUILT_RV64}" "${REMOTE_RV64}"
  "${ADB_CMD[@]}" shell "chmod 755 ${REMOTE_RV64}"
  echo ""
  echo "=== Running riscv64 (native baseline) ==="
  "${ADB_CMD[@]}" shell "${REMOTE_RV64}"
fi
