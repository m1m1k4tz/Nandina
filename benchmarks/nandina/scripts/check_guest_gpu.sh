#!/bin/bash
set -euo pipefail

REQUIRE_VIRGL=0
TARGET_PKG=""

usage() {
  cat <<'EOF'
Usage: check_guest_gpu.sh [--require-virgl] [--pkg <package>] [--help]

Inspects Android guest GPU/compositor configuration over ADB:
  - Graphics properties (ro.hardware.egl, ro.hardware.vulkan, debug.hwui.renderer)
  - SurfaceFlinger GLES renderer line (detects hardware virgl vs. llvmpipe/swrast)
  - Optional dumpsys gfxinfo summary for --pkg <package>
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --require-virgl)
      REQUIRE_VIRGL=1
      shift
      ;;
    --pkg)
      TARGET_PKG="${2:-}"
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

if ! command -v adb >/dev/null 2>&1; then
  echo "Error: 'adb' not found on PATH." >&2
  exit 1
fi

ADB_CMD=(adb)
if [ -n "${ANDROID_SERIAL:-}" ]; then
  ADB_CMD=(adb -s "${ANDROID_SERIAL}")
fi

if ! "${ADB_CMD[@]}" get-state >/dev/null 2>&1; then
  echo "Error: no active ADB device detected. Check 'adb devices'." >&2
  exit 1
fi

echo "=== Guest GPU & SurfaceFlinger Diagnostics ==="
for prop in ro.hardware.egl ro.hardware.vulkan ro.gfx.driver.0 debug.hwui.renderer ro.product.cpu.abilist; do
  val="$("${ADB_CMD[@]}" shell getprop "${prop}" < /dev/null 2>/dev/null | tr -d '\r' || true)"
  printf "  %-24s %s\n" "${prop}:" "${val:-<unset>}"
done

SF_GLES="$("${ADB_CMD[@]}" shell dumpsys SurfaceFlinger < /dev/null 2>/dev/null | tr -d '\r' | awk '/^GLES:/ { if (!seen) { print; seen=1 } }' || true)"
if [ -z "${SF_GLES}" ]; then
  echo "  SurfaceFlinger GLES:     <unavailable>"
else
  echo "  SurfaceFlinger ${SF_GLES}"
fi

LOWER_GLES="$(printf '%s' "${SF_GLES}" | tr '[:upper:]' '[:lower:]')"
IS_SW=0
IS_HW=0
case "${LOWER_GLES}" in
  *llvmpipe*|*swrast*|*softpipe*|*lavapipe*|*swiftshader*)
    IS_SW=1
    ;;
  *virgl*|*venus*|*gfxstream*|*angle*|*metal*|*apple*)
    IS_HW=1
    ;;
esac

if [ -n "${TARGET_PKG}" ]; then
  echo ""
  echo "=== dumpsys gfxinfo ${TARGET_PKG} ==="
  "${ADB_CMD[@]}" shell dumpsys gfxinfo "${TARGET_PKG}" < /dev/null 2>/dev/null | tr -d '\r' | head -n 35 || true
fi

if [ "${IS_SW}" -eq 1 ]; then
  echo "[WARN] Software rendering detected in SurfaceFlinger (${SF_GLES})." >&2
  if [ "${REQUIRE_VIRGL}" -eq 1 ]; then
    echo "[FAIL] --require-virgl failed: hardware-backed virgl is required." >&2
    exit 1
  fi
elif [ "${REQUIRE_VIRGL}" -eq 1 ] && [ "${IS_HW}" -eq 0 ]; then
  echo "[FAIL] --require-virgl failed: hardware GPU renderer not confirmed." >&2
  exit 1
else
  echo "[OK] GPU renderer check passed."
fi
