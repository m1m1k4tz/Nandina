#!/usr/bin/env bash
# Copyright (C) 2026 Project Nandina
#
# End-to-end RISC-V64 Cuttlefish Android boot, BPF runtime verification, and
# Nandina guest verification harness.
#
# Usage:
#   ./tools/e2e_cuttlefish_riscv64.sh [--resume] [--skip-boot] [--boot-only]
#                                     [--perf] [--runs 3] [--width 80] [--height 50]
#                                     [--iters 20000] [--report FILE]
#                                     [--compare BASELINE.json] [--max-regression 15]
#                                     [--vm-pause] [--vm-cont] [--stop-ui]
#                                     [--timeout 1800] [--container cuttlefish]
#                                     [--build-dir build-riscv64]

set -euo pipefail

CONTAINER="cuttlefish"
BUILD_DIR="build-riscv64"
RESUME=0
SKIP_BOOT=0
BOOT_ONLY=0
RUN_PERF=0
VM_ACTION=""
STOP_UI=0
PERF_RUNS=3
RAY_WIDTH=80
RAY_HEIGHT=50
BENCH_ITERS=20000
PERF_REPORT=""
PERF_COMPARE=""
MAX_REGRESSION=15
BOOT_TIMEOUT=1800

while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) RESUME=1; shift ;;
    --skip-boot) SKIP_BOOT=1; shift ;;
    --boot-only) BOOT_ONLY=1; shift ;;
    --perf) RUN_PERF=1; shift ;;
    --vm-pause) VM_ACTION="stop"; shift ;;
    --vm-cont) VM_ACTION="cont"; shift ;;
    --stop-ui) STOP_UI=1; shift ;;
    --runs) PERF_RUNS="$2"; shift 2 ;;
    --width) RAY_WIDTH="$2"; shift 2 ;;
    --height) RAY_HEIGHT="$2"; shift 2 ;;
    --iters) BENCH_ITERS="$2"; shift 2 ;;
    --report) PERF_REPORT="$2"; shift 2 ;;
    --compare) PERF_COMPARE="$2"; shift 2 ;;
    --max-regression) MAX_REGRESSION="$2"; shift 2 ;;
    --timeout) BOOT_TIMEOUT="$2"; shift 2 ;;
    --container) CONTAINER="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${PERF_REPORT}" ]]; then
  PERF_REPORT="${BUILD_DIR}/perf_report.json"
fi

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
fail() { printf '[%s] FAIL: %s\n' "$(date '+%H:%M:%S')" "$*" >&2; exit 1; }

# Fast QMP VM pause/resume (--vm-pause / --vm-cont) to freeze/unfreeze CPU in <0.1s
if [[ -n "${VM_ACTION}" ]]; then
  docker exec -i "${CONTAINER}" python3 - "${VM_ACTION}" << 'PY'
import json, socket, sys
action = sys.argv[1]
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.settimeout(5)
s.connect("/tmp/cf_avd_0/cvd-1/internal/qemu_monitor.sock")
s.recv(4096)
s.sendall(b'{"execute":"qmp_capabilities"}\n')
s.recv(4096)
s.sendall((json.dumps({"execute": action}) + "\n").encode())
print(f"QMP {action}:", s.recv(4096).decode(errors="replace").strip())
s.sendall(b'{"execute":"query-status"}\n')
print("QMP status:", s.recv(4096).decode(errors="replace").strip())
s.close()
PY
  exit 0
fi

# Hash-cached push: skips docker cp + adb push when sha256 already matches on guest.
push_if_changed() {
  local local_path="$1"
  local remote_name="$2"
  local local_sha remote_sha
  if command -v shasum >/dev/null 2>&1; then
    local_sha=$(shasum -a 256 "${local_path}" | awk '{print $1}')
  else
    local_sha=$(sha256sum "${local_path}" | awk '{print $1}')
  fi
  remote_sha=$(docker exec "${CONTAINER}" adb -s 127.0.0.1:6520 shell "sha256sum /data/local/tmp/nandina/${remote_name} 2>/dev/null | cut -d' ' -f1" | tr -d '\r\n' || true)
  if [[ "${local_sha}" == "${remote_sha}" ]]; then
    log "  [cache-hit] /data/local/tmp/nandina/${remote_name} unchanged (${local_sha:0:12})"
    return 0
  fi
  log "  [push] ${local_path} -> /data/local/tmp/nandina/${remote_name}"
  docker cp "${local_path}" "${CONTAINER}:/tmp/${remote_name}"
  docker exec "${CONTAINER}" bash -lc "adb -s 127.0.0.1:6520 push /tmp/${remote_name} /data/local/tmp/nandina/${remote_name} >/dev/null && adb -s 127.0.0.1:6520 shell 'chmod +x /data/local/tmp/nandina/${remote_name}'"
}

# ---------------------------------------------------------------------------
# Stage 0: Pre-flight checks (container running + BTF enabled in boot.img)
# ---------------------------------------------------------------------------
log "Stage 0: Pre-flight checks on container '${CONTAINER}'..."
docker inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null | grep -qx true \
  || fail "Docker container '${CONTAINER}' is not running."

docker exec -i "${CONTAINER}" python3 - << 'PY'
import gzip, sys
data = open("/cvd/instance/boot.img", "rb").read()
idx = data.find(b"IKCFG_ST")
if idx == -1:
    print("FAIL: IKCFG_ST not found in /cvd/instance/boot.img", file=sys.stderr)
    sys.exit(1)
end = data.find(b"IKCFG_ED", idx)
cfg = gzip.decompress(data[idx + 8 : end]).decode("utf-8", errors="replace")
btf = [l for l in cfg.splitlines() if l.startswith("CONFIG_DEBUG_INFO_BTF=")]
if "CONFIG_DEBUG_INFO_BTF=y" not in btf:
    print("FAIL: /cvd/instance/boot.img does NOT have CONFIG_DEBUG_INFO_BTF=y!", file=sys.stderr)
    for l in cfg.splitlines():
        if "DEBUG_INFO_BTF" in l:
            print("  found:", l, file=sys.stderr)
    sys.exit(1)
print("OK: /cvd/instance/boot.img has CONFIG_DEBUG_INFO_BTF=y")
PY

# ---------------------------------------------------------------------------
# Stage 1: Clean reset & boot Cuttlefish RISC-V64
# ---------------------------------------------------------------------------
if [[ "${SKIP_BOOT}" -eq 0 ]]; then
  # Separate teardown step using Python /proc filtering (never pkill -f in same exec as launch)
  docker exec -i "${CONTAINER}" python3 - << 'PY'
import os, signal
my_pid = os.getpid()
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in (1, my_pid):
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode("utf-8", errors="ignore")
    except OSError:
        continue
    if any(k in cmd for k in ("/cvd/instance/bin/", "qemu-system-riscv64", "run_cvd", "dnsmasq")):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
PY
  sleep 2
  if [[ "${RESUME}" -eq 1 ]]; then
    log "Stage 1: Resuming Cuttlefish via /cvd/resume_riscv.sh..."
    docker exec "${CONTAINER}" bash -lc '/cvd/resume_riscv.sh && sleep 8'
  else
    log "Stage 1: Resetting Cuttlefish and cold-booting via /cvd/start_riscv.sh..."
    docker exec "${CONTAINER}" bash -lc 'USER=root HOME=/cvd/instance cvd reset -y 2>/dev/null || true; /cvd/start_riscv.sh'
  fi
else
  log "Stage 1: Skipping boot (--skip-boot)."
fi

# ---------------------------------------------------------------------------
# Stage 2: Fail-fast kernel.log watchdog (BPF load + no bootloop)
# ---------------------------------------------------------------------------
log "Stage 2: Monitoring kernel.log for BPF load & boot completion (timeout=${BOOT_TIMEOUT}s)..."
START_TS=$(date +%s)
BPF_OK=0
ADB_READY=0

while true; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_TS))
  if (( ELAPSED > BOOT_TIMEOUT )); then
    fail "Timed out after ${BOOT_TIMEOUT}s waiting for Android RISC-V64 boot."
  fi

  # Check QEMU is still alive (note: /proc/<pid>/comm is truncated to 15 chars, so use -f)
  if ! docker exec "${CONTAINER}" pgrep -f "[q]emu-system-riscv64" >/dev/null 2>&1; then
    fail "qemu-system-riscv64 exited unexpectedly! Check /cvd/boot.log and launcher.log."
  fi

  # Check kernel.log for fatal BPF / panic / reboot-on-failure triggers
  STATUS=$(docker exec "${CONTAINER}" bash -lc '
    KLOG=/cvd/instance/cuttlefish/instances/cvd-1/logs/kernel.log
    if [ ! -f "$KLOG" ]; then
      echo "WAIT_KLOG"
      exit 0
    fi
    if grep -a -qE "btf_vmlinux is malformed|CRITICAL FAILURE LOADING BPF PROGRAMS|reboot,bpfloader-failed|Kernel panic" "$KLOG"; then
      echo "FATAL_BPF"
      grep -a -E "btf_vmlinux is malformed|CRITICAL FAILURE LOADING BPF PROGRAMS|reboot,bpfloader-failed|failed to load:|Kernel panic" "$KLOG" | tail -n 10
      exit 0
    fi
    if grep -a -q "Loaded object: /apex/com.android.tethering/etc/bpf/mainline/netd@funcs.o" "$KLOG" && \
       grep -a -qE "Service '\''bpfloader'\''.*exited with status 0" "$KLOG"; then
      echo "BPF_PASSED"
    else
      echo "BOOTING"
    fi
    tail -n 1 "$KLOG" | tr -d "\r" | cut -c1-120
  ')

  FIRST_LINE=$(printf '%s\n' "${STATUS}" | head -n1)
  if [[ "${FIRST_LINE}" == "FATAL_BPF" ]]; then
    printf '%s\n' "${STATUS}" >&2
    fail "Detected fatal BPF/kernel error in kernel.log (fail-fast)."
  fi

  if [[ "${FIRST_LINE}" == "BPF_PASSED" && "${BPF_OK}" -eq 0 ]]; then
    BPF_OK=1
    log "GATE 1 PASSED: NetBpfLoad loaded netd@funcs.o and bpfloader exited with status 0!"
  fi

  # Check ADB + sys.boot_completed
  BOOT_PROP=$(docker exec "${CONTAINER}" bash -lc '
    adb connect 127.0.0.1:6520 >/dev/null 2>&1 || true
    adb -s 127.0.0.1:6520 shell getprop sys.boot_completed 2>/dev/null | tr -d "\r\n" || true
  ')
  if [[ "${BOOT_PROP}" == "1" ]]; then
    ADB_READY=1
    log "GATE 2 PASSED: Android sys.boot_completed=1 after ${ELAPSED}s!"
    break
  fi

  LAST_LINE=$(printf '%s\n' "${STATUS}" | tail -n1)
  log "  [${ELAPSED}s] state=${FIRST_LINE} | ${LAST_LINE}"
  sleep 15
done

# ---------------------------------------------------------------------------
# Stage 3: Live Android RISC-V64 BPF & System Runtime Verification
# ---------------------------------------------------------------------------
log "Stage 3: Running live ADB runtime verification (via su 0, avoiding adb root)..."
docker exec "${CONTAINER}" bash -lc '
  set -euo pipefail
  ADB="adb -s 127.0.0.1:6520"
  adb connect 127.0.0.1:6520 >/dev/null 2>&1 || true
  $ADB wait-for-device

  ARCH=$($ADB shell "uname -m" | tr -d "\r\n")
  KVER=$($ADB shell "uname -r" | tr -d "\r\n")
  BPF_LOADED=$($ADB shell "su 0 getprop bpf.progs_loaded" | tr -d "\r\n")
  echo "  uname -m         : $ARCH"
  echo "  uname -r         : $KVER"
  echo "  bpf.progs_loaded : $BPF_LOADED"

  [ "$ARCH" = "riscv64" ] || { echo "FAIL: expected riscv64, got $ARCH" >&2; exit 1; }
  [ "$BPF_LOADED" = "1" ] || { echo "FAIL: bpf.progs_loaded != 1" >&2; exit 1; }

  BTF_SIZE=$($ADB shell "su 0 stat -c %s /sys/kernel/btf/vmlinux" | tr -d "\r\n")
  echo "  vmlinux BTF size : ${BTF_SIZE} bytes"
  [ "${BTF_SIZE:-0}" -gt 0 ] || { echo "FAIL: /sys/kernel/btf/vmlinux missing or empty" >&2; exit 1; }

  NET_PROGS=$($ADB shell "su 0 ls /sys/fs/bpf/net_shared 2>/dev/null | grep -c prog_ || true" | tr -d "\r\n")
  TETHER_PROGS=$($ADB shell "su 0 ls /sys/fs/bpf/tethering 2>/dev/null | grep -c prog_ || true" | tr -d "\r\n")
  echo "  pinned net progs : $NET_PROGS"
  echo "  pinned teth progs: $TETHER_PROGS"
  [ "${NET_PROGS:-0}" -gt 0 ] || { echo "FAIL: no pinned BPF programs in /sys/fs/bpf/net_shared" >&2; exit 1; }
  [ "${TETHER_PROGS:-0}" -gt 0 ] || { echo "FAIL: no pinned tethering BPF programs in /sys/fs/bpf/tethering" >&2; exit 1; }
'
log "GATE 3 PASSED: Live RISC-V64 Android kernel BTF + BPF programs verified!"

if [[ "${BOOT_ONLY}" -eq 1 ]]; then
  log "Done (--boot-only)."
  exit 0
fi

# ---------------------------------------------------------------------------
# Stage 4: Nandina E2E Verification inside Android RISC-V64
# ---------------------------------------------------------------------------
log "Stage 4: Checking Nandina artifacts in '${BUILD_DIR}'..."
RUNNER_BIN=""
if [[ -f "${BUILD_DIR}/nandina_program_runner_arm64_static" ]]; then
  RUNNER_BIN="${BUILD_DIR}/nandina_program_runner_arm64_static"
elif [[ -f "${BUILD_DIR}/nandina_program_runner_arm64" ]]; then
  RUNNER_BIN="${BUILD_DIR}/nandina_program_runner_arm64"
fi

if [[ -z "${RUNNER_BIN}" || ! -f "${BUILD_DIR}/raymarcher_arm64" ]]; then
  log "  Skipping Nandina E2E push: build artifacts not found in '${BUILD_DIR}'."
  exit 0
fi

INTERP=$(python3 - "${RUNNER_BIN}" << 'PY'
import struct, sys
b = open(sys.argv[1], "rb").read()
e_phoff = struct.unpack_from("<Q", b, 32)[0]
e_phentsize, e_phnum = struct.unpack_from("<HH", b, 54)
for i in range(e_phnum):
    p_type, _, p_offset, _, _, p_filesz, _, _ = struct.unpack_from("<IIQQQQQQ", b, e_phoff + i * e_phentsize)
    if p_type == 3:  # PT_INTERP
        print(b[p_offset : p_offset + p_filesz].split(b"\x00", 1)[0].decode("utf-8", errors="replace"))
        break
PY
)
if [[ -n "${INTERP}" && "${INTERP}" != "/system/bin/linker64" ]]; then
  log "  NOTE: ${RUNNER_BIN} uses ELF PT_INTERP='${INTERP}' (glibc);"
  log "        Build target 'nandina_program_runner_arm64_static' for direct Android execution."
  exit 0
fi

docker exec "${CONTAINER}" adb -s 127.0.0.1:6520 shell "mkdir -p /data/local/tmp/nandina"
if [[ "${STOP_UI}" -eq 1 ]]; then
  log "  Stopping Android UI daemons (--stop-ui) to free emulated CPU..."
  docker exec "${CONTAINER}" adb -s 127.0.0.1:6520 shell "su 0 stop surfaceflinger; su 0 setprop ctl.stop bootanim" >/dev/null 2>&1 || true
fi
push_if_changed "${RUNNER_BIN}" "nandina_runner"
push_if_changed "${BUILD_DIR}/raymarcher_arm64" "raymarcher_arm64"
docker exec "${CONTAINER}" bash -lc '
  set -euo pipefail
  ADB="adb -s 127.0.0.1:6520"
  OUT=$($ADB shell "NANDINA_MODE=lite /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/raymarcher_arm64 --checksum --width 40 --height 24" | tr -d "\r")
  echo "$OUT" | sed "s/^/  /"
  echo "$OUT" | grep -q "^CHECKSUM=" || { echo "FAIL: missing CHECKSUM in raymarcher output" >&2; exit 1; }
'
log "GATE 4 PASSED: Nandina ARM64->RV64 E2E verified on live Android 17 RISC-V64!"

# ---------------------------------------------------------------------------
# Stage 5 (--perf): Performance Matrix, Checksum Parity & JSON Regression Gate
# ---------------------------------------------------------------------------
if [[ "${RUN_PERF}" -eq 0 ]]; then
  exit 0
fi

log "Stage 5: Running live performance benchmark matrix (runs=${PERF_RUNS}, ray=${RAY_WIDTH}x${RAY_HEIGHT}, iters=${BENCH_ITERS})..."
if [[ -f "${BUILD_DIR}/raymarcher_riscv64" ]]; then
  push_if_changed "${BUILD_DIR}/raymarcher_riscv64" "raymarcher_riscv64"
fi
if [[ -f "${BUILD_DIR}/bench_rva23_arm64" ]]; then
  push_if_changed "${BUILD_DIR}/bench_rva23_arm64" "bench_rva23_arm64"
fi

GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

python3 - "${CONTAINER}" "${PERF_RUNS}" "${RAY_WIDTH}" "${RAY_HEIGHT}" "${BENCH_ITERS}" "${PERF_REPORT}" "${PERF_COMPARE}" "${MAX_REGRESSION}" "${GIT_SHA}" << 'PY'
import json, re, statistics, subprocess, sys, time

container, runs_s, ray_w, ray_h, iters_s, report_path, compare_path, max_reg_s, git_sha = sys.argv[1:]
runs = int(runs_s)
iters = int(iters_s)
max_reg = float(max_reg_s)

def adb_shell(cmd):
    p = subprocess.run(
        ["docker", "exec", container, "adb", "-s", "127.0.0.1:6520", "shell", cmd],
        capture_output=True, text=True, check=True
    )
    return p.stdout.replace("\r", "")

def parse_metrics(out):
    m_chk = re.search(r"^CHECKSUM=([0-9a-fA-F]+)$", out, re.M)
    m_ms = re.search(r"^ELAPSED_MS=([0-9.]+)$", out, re.M)
    if not m_chk or not m_ms:
        raise RuntimeError(f"Failed to parse benchmark output:\n{out}")
    kernels = {}
    for km in re.finditer(r"^KERNEL=(\S+)\s+CHECKSUM=([0-9a-fA-F]+)\s+ELAPSED_MS=([0-9.]+)$", out, re.M):
        kernels[km.group(1)] = {"checksum": km.group(2), "ms": float(km.group(3))}
    return m_chk.group(1), float(m_ms.group(1)), kernels

def bench_mode(label, cmd, n_runs):
    samples = []
    kernel_samples = {}
    checksum = None
    for i in range(n_runs):
        out = adb_shell(cmd)
        chk, ms, kernels = parse_metrics(out)
        if checksum is None:
            checksum = chk
        elif chk != checksum:
            raise RuntimeError(f"Non-deterministic checksum in {label}: {chk} != {checksum}")
        samples.append(ms)
        for k, v in kernels.items():
            kernel_samples.setdefault(k, []).append(v["ms"])
    med = round(statistics.median(samples), 2)
    res = {
        "checksum": checksum,
        "median_ms": med,
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
        "samples_ms": [round(s, 2) for s in samples],
    }
    if kernel_samples:
        res["kernels_median_ms"] = {k: round(statistics.median(v), 2) for k, v in kernel_samples.items()}
    return res

kver = adb_shell("uname -r").strip()
has_native = adb_shell("test -x /data/local/tmp/nandina/raymarcher_riscv64 && echo yes || echo no").strip() == "yes"
has_rva23_bench = adb_shell("test -x /data/local/tmp/nandina/bench_rva23_arm64 && echo yes || echo no").strip() == "yes"

report = {
    "git_sha": git_sha,
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "kernel": kver,
    "runs": runs,
    "raymarcher": {"width": int(ray_w), "height": int(ray_h), "modes": {}},
    "bench_rva23": {"iters": iters, "modes": {}},
}

ray_modes = []
if has_native:
    ray_modes.append(("native_riscv64", f"/data/local/tmp/nandina/raymarcher_riscv64 --checksum --width {ray_w} --height {ray_h}"))
ray_modes.extend([
    ("interpreter", f"NANDINA_MODE=interpreter /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/raymarcher_arm64 --checksum --width {ray_w} --height {ray_h}"),
    ("rva22_scalar", f"NANDINA_MODE=lite NANDINA_RVV=0 NANDINA_RVA23=0 /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/raymarcher_arm64 --checksum --width {ray_w} --height {ray_h}"),
    ("rva22_rvv", f"NANDINA_MODE=lite NANDINA_RVV=1 NANDINA_RVA23=0 /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/raymarcher_arm64 --checksum --width {ray_w} --height {ray_h}"),
    ("rva23_rvv", f"NANDINA_MODE=lite NANDINA_RVV=1 /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/raymarcher_arm64 --checksum --width {ray_w} --height {ray_h}"),
])

print(f"\n=== Raymarcher {ray_w}x{ray_h} (median of {runs} runs on live Android 17 RISC-V64) ===")
ref_chk = None
for name, cmd in ray_modes:
    r = bench_mode(f"raymarcher/{name}", cmd, runs)
    report["raymarcher"]["modes"][name] = r
    if ref_chk is None:
        ref_chk = r["checksum"]
    elif r["checksum"] != ref_chk:
        raise RuntimeError(f"CHECKSUM MISMATCH in raymarcher/{name}: {r['checksum']} != {ref_chk}")
    print(f"  {name:15s} | median={r['median_ms']:8.2f} ms | min={r['min_ms']:8.2f} ms | checksum={r['checksum']} (OK)")

interp_ms = report["raymarcher"]["modes"]["interpreter"]["median_ms"]
native_ms = report["raymarcher"]["modes"].get("native_riscv64", {}).get("median_ms")
rva23_ms = report["raymarcher"]["modes"]["rva23_rvv"]["median_ms"]
print(f"  -> DynaRec (rva23_rvv) speedup vs interpreter: {interp_ms / rva23_ms:.2f}x")
if native_ms:
    print(f"  -> Translation overhead vs native RV64       : {rva23_ms / native_ms:.2f}x")

if has_rva23_bench:
    rva23_modes = [
        ("interpreter", f"NANDINA_MODE=interpreter /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/bench_rva23_arm64 --iters {iters}"),
        ("rva22_rvv", f"NANDINA_MODE=lite NANDINA_RVV=1 NANDINA_RVA23=0 /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/bench_rva23_arm64 --iters {iters}"),
        ("rva23_rvv", f"NANDINA_MODE=lite NANDINA_RVV=1 /data/local/tmp/nandina/nandina_runner /data/local/tmp/nandina/bench_rva23_arm64 --iters {iters}"),
    ]
    print(f"\n=== RVA23 Microbenchmark (iters={iters}, median of {runs} runs) ===")
    b_chk = None
    for name, cmd in rva23_modes:
        r = bench_mode(f"bench_rva23/{name}", cmd, runs)
        report["bench_rva23"]["modes"][name] = r
        if b_chk is None:
            b_chk = r["checksum"]
        elif r["checksum"] != b_chk:
            raise RuntimeError(f"CHECKSUM MISMATCH in bench_rva23/{name}: {r['checksum']} != {b_chk}")
        k_str = " ".join(f"{k}={v:.2f}ms" for k, v in r.get("kernels_median_ms", {}).items())
        print(f"  {name:15s} | total={r['median_ms']:8.2f} ms | {k_str} | checksum={r['checksum']} (OK)")
    m22 = report["bench_rva23"]["modes"]["rva22_rvv"]["kernels_median_ms"]
    m23 = report["bench_rva23"]["modes"]["rva23_rvv"]["kernels_median_ms"]
    print("  -> RVA23 vs RVA22 per-kernel speedup:")
    for k in m22:
        if m23.get(k, 0) > 0:
            print(f"     {k:20s}: {m22[k] / m23[k]:.2f}x ({m22[k]:.2f}ms -> {m23[k]:.2f}ms)")

with open(report_path, "w") as f:
    json.dump(report, f, indent=2)
print(f"\nWrote JSON performance report to {report_path}")

if compare_path:
    base = json.load(open(compare_path))
    regressions = []
    for suite in ("raymarcher", "bench_rva23"):
        for mode, cur in report[suite]["modes"].items():
            prev = base.get(suite, {}).get("modes", {}).get(mode)
            if not prev:
                continue
            pct = ((cur["median_ms"] - prev["median_ms"]) / prev["median_ms"]) * 100.0
            if pct > max_reg:
                regressions.append(f"{suite}/{mode}: +{pct:.1f}% ({prev['median_ms']}ms -> {cur['median_ms']}ms)")
    if regressions:
        print("FAIL: Performance regressions exceeded threshold:", file=sys.stderr)
        for r in regressions:
            print("  -", r, file=sys.stderr)
        sys.exit(1)
    print(f"OK: No regressions > {max_reg}% vs {compare_path}")
PY
log "GATE 5 PASSED: Performance matrix + bit-exact checksum parity verified!"
