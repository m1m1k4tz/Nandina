#!/usr/bin/env bash
# prepare_showcase_apks.sh
#
# Downloads and prepares standalone arm64-v8a-only APKs plus a legal open-source
# PSP VFPU benchmark/test binary for testing an arm64-to-riscv64 NativeBridge
# layer over ADB (macOS-compatible, bash 3.2+).
#
# Usage:
#   ./prepare_showcase_apks.sh [--install] [--help]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARTIFACTS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/artifacts"
APKS_DIR="${ARTIFACTS_DIR}/apks"
PSP_TEST_DIR="${ARTIFACTS_DIR}/psp_test"
KEYSTORE_PATH="${ARTIFACTS_DIR}/debug.keystore"
KEYSTORE_PASS="android"
KEY_ALIAS="androiddebugkey"
REMOTE_PSP_DIR="/sdcard/Download/psp_test"

DO_INSTALL=0
DOWNLOAD_ONLY=0
TARGET_SERIAL="${ANDROID_SERIAL:-}"

# Package metadata (parallel indexed arrays for macOS bash 3.2 compatibility)
PKG_NAMES=(
  "io.anuke.mindustry"
  "com.shatteredpixel.shatteredpixeldungeon"
  "org.ppsspp.ppsspp"
)
PKG_LABELS=(
  "Mindustry"
  "Shattered Pixel Dungeon"
  "PPSSPP"
)

# Legal open-source PSP test binary (hrydgard/pspautotests, MIT/BSD-style open source)
PSP_RAW_BASE="https://raw.githubusercontent.com/hrydgard/pspautotests/master/tests/cpu/vfpu"
PSP_TEST_BIN="matrix.prx"
PSP_TEST_EXPECTED="matrix.expected"

log()  { printf '[INFO] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*" >&2; }
die()  { printf '[ERROR] %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Downloads the latest official release APKs for Mindustry, Shattered Pixel Dungeon,
and PPSSPP, strips non-arm64-v8a native libraries, re-aligns and re-signs them,
and downloads an open-source PSP VFPU test binary into ./artifacts/.

Options:
  --download-only  Download official release APKs and PSP test binary only
                   (skips zipalign/apksigner repackaging and ADB install).
  --install        Verify active ADB target, install APKs with --abi arm64-v8a,
                   check primaryCpuAbi, push PSP test binary, and grant PPSSPP
                   storage permissions.
  -h, --help       Show this help message and exit.

Environment overrides:
  ANDROID_HOME / ANDROID_SDK_ROOT   Android SDK path for build-tools/platform-tools
  ANDROID_SERIAL                    Target ADB device serial (when multiple attached)
EOF
}

parse_args() {
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --download-only)
        DOWNLOAD_ONLY=1
        shift
        ;;
      --install)
        DO_INSTALL=1
        shift
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        die "Unknown option: $1 (try --help)"
        ;;
    esac
  done
}

# Locate Android SDK tools if they are not already on PATH.
discover_android_tools() {
  local sdk_roots=()
  if [[ -n "${ANDROID_HOME:-}" ]]; then
    sdk_roots+=("${ANDROID_HOME}")
  fi
  if [[ -n "${ANDROID_SDK_ROOT:-}" && "${ANDROID_SDK_ROOT:-}" != "${ANDROID_HOME:-}" ]]; then
    sdk_roots+=("${ANDROID_SDK_ROOT}")
  fi
  if [[ -d "${HOME}/Library/Android/sdk" ]]; then
    sdk_roots+=("${HOME}/Library/Android/sdk")
  fi

  local root latest_bt
  for root in "${sdk_roots[@]+"${sdk_roots[@]}"}"; do
    if [[ -d "${root}/platform-tools" ]] && ! command -v adb >/dev/null 2>&1; then
      PATH="${root}/platform-tools:${PATH}"
    fi
    if [[ -d "${root}/build-tools" ]]; then
      # Pick the highest versioned build-tools directory available.
      latest_bt="$(find "${root}/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n 1 || true)"
      if [[ -n "${latest_bt}" ]]; then
        if ! command -v zipalign >/dev/null 2>&1 || ! command -v apksigner >/dev/null 2>&1; then
          PATH="${latest_bt}:${PATH}"
        fi
      fi
    fi
  done
  export PATH
}

check_requirements() {
  discover_android_tools

  local missing=0
  local tool
  local required_tools=(curl unzip zip python3)
  if [[ "${DOWNLOAD_ONLY}" -eq 0 ]]; then
    required_tools+=(keytool)
  fi
  for tool in "${required_tools[@]}"; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
      warn "Missing required tool: ${tool}"
      missing=1
    fi
  done

  if [[ "${DOWNLOAD_ONLY}" -eq 0 ]]; then
    if ! command -v zipalign >/dev/null 2>&1; then
      warn "Missing Android SDK build-tool: zipalign"
      warn "  Install via Android Studio SDK Manager or:"
      warn "    brew install --cask android-commandlinetools && sdkmanager \"build-tools;35.0.0\""
      warn "  Then export ANDROID_HOME=\"\$HOME/Library/Android/sdk\" (or add build-tools/<ver> to PATH)."
      missing=1
    fi

    if ! command -v apksigner >/dev/null 2>&1; then
      warn "Missing Android SDK build-tool: apksigner"
      warn "  Install via Android Studio SDK Manager or:"
      warn "    brew install --cask android-commandlinetools && sdkmanager \"build-tools;35.0.0\""
      warn "  Then export ANDROID_HOME=\"\$HOME/Library/Android/sdk\" (or add build-tools/<ver> to PATH)."
      missing=1
    fi
  fi

  if [[ "${DO_INSTALL}" -eq 1 ]] && ! command -v adb >/dev/null 2>&1; then
    warn "Missing Android platform-tool: adb (required for --install)"
    warn "  Install via Homebrew or SDK Manager:"
    warn "    brew install --cask android-platform-tools"
    warn "    sdkmanager \"platform-tools\""
    missing=1
  fi

  if [[ "${missing}" -ne 0 ]]; then
    die "Aborting due to missing prerequisites above."
  fi
}

ensure_debug_keystore() {
  if [[ -f "${HOME}/.android/debug.keystore" ]]; then
    KEYSTORE_PATH="${HOME}/.android/debug.keystore"
    log "Using existing debug keystore: ${KEYSTORE_PATH}"
    return
  fi

  if [[ -f "${KEYSTORE_PATH}" ]]; then
    log "Using existing temporary debug keystore: ${KEYSTORE_PATH}"
    return
  fi

  log "Generating temporary debug keystore: ${KEYSTORE_PATH}"
  keytool -genkeypair \
    -v \
    -keystore "${KEYSTORE_PATH}" \
    -storepass "${KEYSTORE_PASS}" \
    -alias "${KEY_ALIAS}" \
    -keypass "${KEYSTORE_PASS}" \
    -keyalg RSA \
    -keysize 2048 \
    -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null
}

# Resolves latest official F-Droid APK download URL via F-Droid's v1 API.
resolve_fdroid_apk_url() {
  local pkg="$1"
  local api_url="https://f-droid.org/api/v1/packages/${pkg}"
  local json
  json="$(curl -fsSL "${api_url}")" || die "Failed to query F-Droid API for ${pkg}: ${api_url}"

  python3 -c '
import json, sys
pkg = sys.argv[1]
data = json.load(sys.stdin)
ver_code = data.get("suggestedVersionCode")
if not ver_code:
    pkgs = data.get("packages") or []
    if not pkgs:
        sys.exit(f"No packages found for {pkg} in F-Droid API response")
    ver_code = max(p["versionCode"] for p in pkgs)
print(f"https://f-droid.org/repo/{pkg}_{ver_code}.apk")
' "${pkg}" <<<"${json}"
}

# Resolves latest Shattered Pixel Dungeon Android APK from official GitHub Releases,
# falling back to F-Droid if GitHub API is rate-limited or unavailable.
resolve_shattered_pd_url() {
  local gh_api="https://api.github.com/repos/00-Evan/shattered-pixel-dungeon/releases/latest"
  local json url
  if json="$(curl -fsSL "${gh_api}" 2>/dev/null)"; then
    url="$(python3 -c '
import json, sys
data = json.load(sys.stdin)
assets = data.get("assets") or []
# Prefer the open-source Android APK over the GPlay variant.
for a in assets:
    name = a.get("name", "")
    if name.endswith("-Android.apk"):
        print(a["browser_download_url"])
        sys.exit(0)
for a in assets:
    name = a.get("name", "")
    if name.endswith(".apk") and "GPlay" not in name:
        print(a["browser_download_url"])
        sys.exit(0)
' <<<"${json}" || true)"
    if [[ -n "${url}" ]]; then
      printf '%s\n' "${url}"
      return
    fi
  fi

  warn "GitHub Releases lookup failed for Shattered Pixel Dungeon; falling back to F-Droid API."
  resolve_fdroid_apk_url "com.shatteredpixel.shatteredpixeldungeon"
}

download_file() {
  local url="$1"
  local dest="$2"
  local tmp="${dest}.part"

  log "Downloading ${url}"
  curl -fL --retry 3 --retry-delay 2 --progress-bar -o "${tmp}" "${url}" \
    || { rm -f "${tmp}"; die "Download failed: ${url}"; }
  mv -f "${tmp}" "${dest}"
}

download_apks() {
  mkdir -p "${APKS_DIR}"

  local i pkg label url dest
  for i in "${!PKG_NAMES[@]}"; do
    pkg="${PKG_NAMES[$i]}"
    label="${PKG_LABELS[$i]}"
    dest="${APKS_DIR}/${pkg}-raw.apk"

    log "Resolving latest release for ${label} (${pkg})..."
    case "${pkg}" in
      com.shatteredpixel.shatteredpixeldungeon)
        url="$(resolve_shattered_pd_url)"
        ;;
      *)
        url="$(resolve_fdroid_apk_url "${pkg}")"
        ;;
    esac

    download_file "${url}" "${dest}"
  done
}

download_psp_test() {
  mkdir -p "${PSP_TEST_DIR}"

  local bin_dest="${PSP_TEST_DIR}/${PSP_TEST_BIN}"
  local exp_dest="${PSP_TEST_DIR}/${PSP_TEST_EXPECTED}"

  download_file "${PSP_RAW_BASE}/${PSP_TEST_BIN}" "${bin_dest}"
  download_file "${PSP_RAW_BASE}/${PSP_TEST_EXPECTED}" "${exp_dest}"

  # Verify ELF/PRX magic bytes (\x7fELF).
  python3 -c '
import sys
path = sys.argv[1]
with open(path, "rb") as f:
    magic = f.read(4)
if magic != b"\x7fELF":
    sys.exit(f"Downloaded PSP binary {path} is not a valid ELF/PRX (magic={magic!r})")
' "${bin_dest}" || die "Invalid PSP test binary: ${bin_dest}"

  log "Verified PSP test binary: ${bin_dest}"
}

# Strips non-arm64-v8a ABIs from lib/, re-aligns with zipalign, and re-signs with apksigner.
prepare_arm64_only_apk() {
  local pkg="$1"
  local raw_apk="${APKS_DIR}/${pkg}-raw.apk"
  local work_apk="${APKS_DIR}/${pkg}-stripped.apk"
  local aligned_apk="${APKS_DIR}/${pkg}-aligned.apk"
  local final_apk="${APKS_DIR}/${pkg}-arm64-v8a.apk"

  [[ -f "${raw_apk}" ]] || die "Missing downloaded APK: ${raw_apk}"

  log "Inspecting native ABIs in ${pkg}..."
  local abis
  abis="$(unzip -l "${raw_apk}" | awk '$4 ~ /^lib\/[^\/]+\// { split($4, a, "/"); print a[2] }' | sort -u)"

  if [[ -z "${abis}" ]]; then
    warn "${pkg}: no native libraries found under lib/; copying as-is."
    cp -f "${raw_apk}" "${final_apk}"
    return
  fi

  log "${pkg}: found ABIs: $(echo "${abis}" | tr '\n' ' ')"

  if ! printf '%s\n' "${abis}" | grep -qx "arm64-v8a"; then
    die "${pkg}: APK does not contain lib/arm64-v8a/! Found: $(echo "${abis}" | tr '\n' ' ')"
  fi

  local non_arm64_abis=()
  local abi
  while IFS= read -r abi; do
    if [[ -n "${abi}" && "${abi}" != "arm64-v8a" ]]; then
      non_arm64_abis+=("${abi}")
    fi
  done <<<"${abis}"

  if [[ ${#non_arm64_abis[@]} -eq 0 ]]; then
    log "${pkg}: already strictly arm64-v8a-only."
    cp -f "${raw_apk}" "${final_apk}"
    return
  fi

  log "${pkg}: stripping non-arm64-v8a ABIs: ${non_arm64_abis[*]}"
  cp -f "${raw_apk}" "${work_apk}"

  # zip -d exits 12 if a pattern matches nothing, so strip ABIs strictly and ignore absent META-INF patterns.
  local abi_patterns=()
  for abi in "${non_arm64_abis[@]}"; do
    abi_patterns+=("lib/${abi}/*")
  done
  zip -q -d "${work_apk}" "${abi_patterns[@]}"

  # Best-effort removal of old v1 signature files (not all APKs contain every extension).
  local sig_pat
  for sig_pat in "META-INF/*.SF" "META-INF/*.RSA" "META-INF/*.DSA" "META-INF/*.EC" "META-INF/MANIFEST.MF"; do
    zip -q -d "${work_apk}" "${sig_pat}" >/dev/null 2>&1 || true
  done

  log "${pkg}: aligning APK with zipalign -p -f 4..."
  zipalign -p -f 4 "${work_apk}" "${aligned_apk}"

  ensure_debug_keystore

  log "${pkg}: signing APK with apksigner..."
  apksigner sign \
    --ks "${KEYSTORE_PATH}" \
    --ks-pass "pass:${KEYSTORE_PASS}" \
    --key-pass "pass:${KEYSTORE_PASS}" \
    --ks-key-alias "${KEY_ALIAS}" \
    --out "${final_apk}" \
    "${aligned_apk}"

  log "${pkg}: verifying signature and ABI contents..."
  apksigner verify "${final_apk}"

  local remaining_abis
  remaining_abis="$(unzip -l "${final_apk}" | awk '$4 ~ /^lib\/[^\/]+\// { split($4, a, "/"); print a[2] }' | sort -u)"
  if [[ "${remaining_abis}" != "arm64-v8a" ]]; then
    die "${pkg}: unexpected remaining ABIs in ${final_apk}: ${remaining_abis}"
  fi

  rm -f "${work_apk}" "${aligned_apk}"
  log "${pkg}: prepared ${final_apk} (strictly arm64-v8a)"
}

prepare_all_apks() {
  local pkg
  for pkg in "${PKG_NAMES[@]}"; do
    prepare_arm64_only_apk "${pkg}"
  done
}

adb_cmd() {
  if [[ -n "${TARGET_SERIAL}" ]]; then
    adb -s "${TARGET_SERIAL}" "$@"
  else
    adb "$@"
  fi
}

install_over_adb() {
  log "Checking ADB device connectivity..."
  local devices_out
  devices_out="$(adb devices | awk 'NR>1 && $2=="device" { print $1 }')"

  if [[ -z "${devices_out}" ]]; then
    die "No active ADB device found in 'device' state. Check 'adb devices'."
  fi

  if [[ -n "${TARGET_SERIAL}" ]]; then
    if ! printf '%s\n' "${devices_out}" | grep -qx "${TARGET_SERIAL}"; then
      die "Specified ANDROID_SERIAL='${TARGET_SERIAL}' is not in 'device' state. Active devices: ${devices_out}"
    fi
  else
    local count
    count="$(printf '%s\n' "${devices_out}" | wc -l | tr -d ' ')"
    if [[ "${count}" -gt 1 ]]; then
      die "Multiple ADB devices found. Set ANDROID_SERIAL to one of:\n${devices_out}"
    fi
    TARGET_SERIAL="$(printf '%s\n' "${devices_out}" | head -n 1)"
  fi

  log "Using ADB target: ${TARGET_SERIAL}"

  local pkg apk_path abi_line
  for pkg in "${PKG_NAMES[@]}"; do
    apk_path="${APKS_DIR}/${pkg}-arm64-v8a.apk"
    [[ -f "${apk_path}" ]] || die "Prepared APK missing: ${apk_path}"

    log "Installing ${pkg} with --abi arm64-v8a..."
    adb_cmd install -r --abi arm64-v8a "${apk_path}"

    abi_line="$(adb_cmd shell dumpsys package "${pkg}" | grep -m 1 "primaryCpuAbi" | tr -d '\r' || true)"
    log "  ${pkg}: ${abi_line}"
    if ! printf '%s\n' "${abi_line}" | grep -q "arm64-v8a"; then
      die "${pkg}: expected primaryCpuAbi=arm64-v8a, got '${abi_line}'"
    fi
  done

  log "Pushing PSP test binary to ${REMOTE_PSP_DIR}/..."
  adb_cmd shell mkdir -p "${REMOTE_PSP_DIR}"
  adb_cmd push "${PSP_TEST_DIR}/${PSP_TEST_BIN}" "${REMOTE_PSP_DIR}/"
  adb_cmd push "${PSP_TEST_DIR}/${PSP_TEST_EXPECTED}" "${REMOTE_PSP_DIR}/"

  log "Granting PPSSPP storage permissions..."
  adb_cmd shell appops set org.ppsspp.ppsspp MANAGE_EXTERNAL_STORAGE allow
  adb_cmd shell pm grant org.ppsspp.ppsspp android.permission.READ_EXTERNAL_STORAGE \
    || warn "pm grant READ_EXTERNAL_STORAGE returned non-zero (expected on Android 13+ where MANAGE_EXTERNAL_STORAGE governs access)."

  log "Installation and permission setup complete."
}

main() {
  parse_args "$@"
  check_requirements
  download_apks
  download_psp_test

  if [[ "${DOWNLOAD_ONLY}" -eq 1 ]]; then
    log "Downloaded raw artifacts (--download-only):"
    log "  APKs:     ${APKS_DIR}/*.apk"
    log "  PSP test: ${PSP_TEST_DIR}/${PSP_TEST_BIN}"
    log "Install Android build-tools (zipalign, apksigner) and re-run without --download-only to strip/re-sign."
    return 0
  fi

  prepare_all_apks

  log "Prepared artifacts:"
  log "  APKs:     ${APKS_DIR}/*-arm64-v8a.apk"
  log "  PSP test: ${PSP_TEST_DIR}/${PSP_TEST_BIN}"

  if [[ "${DO_INSTALL}" -eq 1 ]]; then
    install_over_adb
  else
    log "Re-run with --install to deploy APKs and PSP test binary over ADB."
  fi
}

main "$@"
