#!/usr/bin/env bash
# Copyright (C) 2026 Project Nandina
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Registers or unregisters Linux binfmt_misc for ARM64 (aarch64) ELF
# executables (both ET_EXEC and ET_DYN PIE) using nandina_program_runner_arm64.

set -euo pipefail

BINFMT_DIR="/proc/sys/fs/binfmt_misc"
ENTRY_NAME="nandina-arm64"
RUNNER_PATH="/usr/local/bin/nandina_program_runner_arm64"
SYSROOT_PATH="${NANDINA_SYSROOT:-/usr/aarch64-linux-gnu}"
WRAPPER_PATH="/usr/local/bin/nandina-arm64-binfmt-wrapper"
BINFMT_FLAGS="OC"
USE_WRAPPER=1
ACTION=""

usage() {
  cat <<EOF
Usage: $0 <register|unregister|status> [options]

Options:
  --runner <path>    Path to nandina_program_runner_arm64 (default: ${RUNNER_PATH})
  --sysroot <path>   Guest ARM64 sysroot exported via NANDINA_SYSROOT (default: ${SYSROOT_PATH})
  --wrapper <path>   Generated wrapper path when --sysroot is used (default: ${WRAPPER_PATH})
  --no-wrapper       Register --runner directly without generating a sysroot wrapper
  --name <name>      binfmt_misc entry name (default: ${ENTRY_NAME})
  --flags <flags>    binfmt_misc flags (default: ${BINFMT_FLAGS})
  -h, --help         Show this help message

Examples:
  sudo $0 register --runner ./build-riscv64/nandina_program_runner_arm64 --sysroot /usr/aarch64-linux-gnu
  $0 status
  sudo $0 unregister
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 1
fi

case "$1" in
  register|unregister|status)
    ACTION="$1"
    shift
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    echo "error: unknown action '$1'" >&2
    usage >&2
    exit 1
    ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runner)
      RUNNER_PATH="$2"
      shift 2
      ;;
    --sysroot)
      SYSROOT_PATH="$2"
      shift 2
      ;;
    --wrapper)
      WRAPPER_PATH="$2"
      shift 2
      ;;
    --no-wrapper)
      USE_WRAPPER=0
      shift
      ;;
    --name)
      ENTRY_NAME="$2"
      shift 2
      ;;
    --flags)
      BINFMT_FLAGS="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

ensure_binfmt_mounted() {
  if [[ ! -d "${BINFMT_DIR}" ]] || [[ ! -e "${BINFMT_DIR}/register" ]]; then
    if [[ -d "${BINFMT_DIR}" ]]; then
      mount -t binfmt_misc binfmt_misc "${BINFMT_DIR}"
    else
      echo "error: ${BINFMT_DIR} not found (is CONFIG_BINFMT_MISC enabled?)" >&2
      exit 1
    fi
  fi
}

case "${ACTION}" in
  status)
    if [[ -f "${BINFMT_DIR}/${ENTRY_NAME}" ]]; then
      echo "binfmt_misc entry '${ENTRY_NAME}' is registered:"
      cat "${BINFMT_DIR}/${ENTRY_NAME}"
    else
      echo "binfmt_misc entry '${ENTRY_NAME}' is not registered."
      exit 1
    fi
    ;;

  unregister)
    if [[ "${EUID}" -ne 0 ]]; then
      echo "error: unregister requires root privileges (use sudo)" >&2
      exit 1
    fi
    if [[ -f "${BINFMT_DIR}/${ENTRY_NAME}" ]]; then
      echo -1 > "${BINFMT_DIR}/${ENTRY_NAME}"
      echo "Unregistered binfmt_misc entry '${ENTRY_NAME}'."
    else
      echo "binfmt_misc entry '${ENTRY_NAME}' was not registered."
    fi
    ;;

  register)
    if [[ "${EUID}" -ne 0 ]]; then
      echo "error: register requires root privileges (use sudo)" >&2
      exit 1
    fi
    if [[ ! -x "${RUNNER_PATH}" ]]; then
      echo "error: runner '${RUNNER_PATH}' does not exist or is not executable" >&2
      exit 1
    fi
    RUNNER_ABS="$(readlink -f "${RUNNER_PATH}")"
    INTERPRETER="${RUNNER_ABS}"

    if [[ "${USE_WRAPPER}" -eq 1 && -n "${SYSROOT_PATH}" ]]; then
      mkdir -p "$(dirname "${WRAPPER_PATH}")"
      cat > "${WRAPPER_PATH}" <<EOF
#!/bin/sh
export NANDINA_SYSROOT="\${NANDINA_SYSROOT:-${SYSROOT_PATH}}"
exec "${RUNNER_ABS}" "\$@"
EOF
      chmod 0755 "${WRAPPER_PATH}"
      INTERPRETER="$(readlink -f "${WRAPPER_PATH}")"
    fi

    ensure_binfmt_mounted

    # Remove any stale entry with the same name before re-registering.
    if [[ -f "${BINFMT_DIR}/${ENTRY_NAME}" ]]; then
      echo -1 > "${BINFMT_DIR}/${ENTRY_NAME}"
    fi

    # Match 64-bit little-endian ELF (e_ident[4]=2, e_ident[5]=1), both ET_EXEC (2)
    # and ET_DYN (3) via byte-16 mask 0xfe, with e_machine == EM_AARCH64 (0x00b7).
    MAGIC='\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\xb7\x00'
    MASK='\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff\xff\xff\xfe\xff\xff\xff'

    printf ':%s:M::%s:%s:%s:%s\n' \
      "${ENTRY_NAME}" "${MAGIC}" "${MASK}" "${INTERPRETER}" "${BINFMT_FLAGS}" \
      > "${BINFMT_DIR}/register"

    echo "Registered binfmt_misc '${ENTRY_NAME}' -> ${INTERPRETER} (flags=${BINFMT_FLAGS})"
    cat "${BINFMT_DIR}/${ENTRY_NAME}"
    ;;
esac
