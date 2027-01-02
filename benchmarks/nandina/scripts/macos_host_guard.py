#!/usr/bin/env python3
"""macOS Apple Silicon host-tuning and pre-flight validation guard for Nandina.

Inspects host CPU topology, QEMU/Cuttlefish hypervisor flags, SurfaceFlinger GLES
renderer, memory preallocation, P-core scheduling/priority policy, and host/guest
clock-drift jitter before benchmark trials begin.

Uses only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Optional

HYPERVISOR_COMM_RE = re.compile(
    r"(?:^|/)(qemu-system-riscv64|crosvm|launch_cvd|run_cvd)(?:\s|$)",
    re.IGNORECASE,
)

QEMU_SMP_RE = re.compile(r"(?:^|\s)-smp\s+(?:cpus=)?(\d+)\b")
CROSVM_CPUS_RE = re.compile(r"(?:^|\s)--cpus(?:=|\s+)(\d+)\b")

GPU_ACCEL_FLAGS = ("virtio-gpu-gl", "virgl", "venus", "gfxstream")
MEM_PREALLOC_RE = re.compile(
    r"(?:^|\s)-mem-prealloc(?:\s|$)|prealloc=(?:on|true|1)\b|--mem-prealloc\b|\bmlock\b",
    re.IGNORECASE,
)

SURFACEFLINGER_GLES_RE = re.compile(r"^\s*GLES:\s*(.+?)\s*$", re.MULTILINE)

NOISY_HOST_PROCS = (
    "mds_stores",
    "mds",
    "backupd",
    "WindowServer",
    "photoanalysisd",
    "photolibraryd",
    "bird",
    "fileproviderd",
    "cloudd",
    "mediaanalysisd",
    "softwareupdated",
)

COLD_BOOT_WRAPPER_HINT = (
    "caffeinate -dimsu taskpolicy -c user-interactive "
    "<qemu-system-riscv64 or launch_cvd command>"
)


@dataclasses.dataclass
class HostHardwareInfo:
    platform: str
    chip_model: str
    perf_cores: Optional[int]
    eff_cores: Optional[int]
    total_logical_cpus: Optional[int]


@dataclasses.dataclass
class HypervisorProcess:
    pid: int
    nice: int
    comm: str
    args: str
    vcpu_count: Optional[int]
    gpu_flags_found: list[str]
    mem_prealloc: bool


@dataclasses.dataclass
class PinActionResult:
    pid: int
    comm: str
    taskpolicy_ok: bool
    taskpolicy_msg: str
    renice_ok: bool
    renice_msg: str


@dataclasses.dataclass
class NoisyProcess:
    pid: int
    cpu_pct: float
    comm: str


@dataclasses.dataclass
class JitterCalibrationResult:
    samples: int
    duration_s: float
    host_intervals_ms: list[float]
    guest_intervals_ms: list[float]
    drift_ms: list[float]
    host_cv_pct: float
    guest_cv_pct: float
    effective_cv_pct: float
    exceeded_threshold: bool
    max_jitter_pct: float
    noisy_processes: list[NoisyProcess]
    note: str = ""


@dataclasses.dataclass
class HostGuardReport:
    hardware: HostHardwareInfo
    hypervisors: list[HypervisorProcess]
    gles_renderer: str
    is_virgl_hardware: bool
    is_llvmpipe: bool
    pin_results: list[PinActionResult]
    jitter: Optional[JitterCalibrationResult]
    wrapper_command: str
    warnings: list[str]
    errors: list[str]
    passed: bool


# ---------------------------------------------------------------------------
# Shell Helpers
# ---------------------------------------------------------------------------


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr=str(exc),
        )


def _adb_base_cmd() -> list[str]:
    cmd = ["adb"]
    serial = os.environ.get("ANDROID_SERIAL", "").strip()
    if serial:
        cmd.extend(["-s", serial])
    return cmd


def _run_adb_shell(shell_cmd: str, timeout: float = 10.0) -> subprocess.CompletedProcess[str]:
    return _run_cmd(_adb_base_cmd() + ["shell", shell_cmd], timeout=timeout)


# ---------------------------------------------------------------------------
# Hardware & Process Inspection
# ---------------------------------------------------------------------------


def _parse_int(value: str) -> Optional[int]:
    tok = value.strip()
    if tok.isdigit():
        return int(tok)
    return None


def detect_host_hardware() -> HostHardwareInfo:
    """Query macOS Apple Silicon chip model, P-core count, and E-core count via sysctl."""
    plat = sys.platform
    chip = "unknown"
    perf_cores: Optional[int] = None
    eff_cores: Optional[int] = None
    total_cpus: Optional[int] = os.cpu_count()

    if plat == "darwin" and shutil.which("sysctl"):
        def _sysctl(key: str) -> str:
            res = _run_cmd(["sysctl", "-n", key], timeout=5.0)
            return res.stdout.strip() if res.returncode == 0 else ""

        brand = _sysctl("machdep.cpu.brand_string")
        if brand:
            chip = brand
        perf_cores = _parse_int(_sysctl("hw.perflevel0.physicalcpu"))
        eff_cores = _parse_int(_sysctl("hw.perflevel1.physicalcpu"))
        logical = _parse_int(_sysctl("hw.logicalcpu"))
        if logical is not None:
            total_cpus = logical
    else:
        chip = f"non-darwin ({plat})"

    return HostHardwareInfo(
        platform=plat,
        chip_model=chip,
        perf_cores=perf_cores,
        eff_cores=eff_cores,
        total_logical_cpus=total_cpus,
    )


def parse_vcpu_count(args: str) -> Optional[int]:
    """Extract guest vCPU count from QEMU (-smp) or Cuttlefish/crosvm (--cpus) flags."""
    m = QEMU_SMP_RE.search(args)
    if m:
        return int(m.group(1))
    m = CROSVM_CPUS_RE.search(args)
    if m:
        return int(m.group(1))
    return None


def detect_gpu_accel_flags(args: str) -> list[str]:
    lower = args.lower()
    return [flag for flag in GPU_ACCEL_FLAGS if flag in lower]


def parse_ps_hypervisors(ps_output: str) -> list[HypervisorProcess]:
    """Parse `ps -axo pid,ni,comm,args` output for QEMU/Cuttlefish hypervisor processes."""
    found: list[HypervisorProcess] = []
    lines = ps_output.splitlines()
    for line in lines[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 3)
        if len(parts) < 4:
            continue
        pid_s, ni_s, comm, args = parts
        if not pid_s.isdigit():
            continue
        try:
            nice_val = int(ni_s)
        except ValueError:
            nice_val = 0
        if not (HYPERVISOR_COMM_RE.search(comm) or HYPERVISOR_COMM_RE.search(args)):
            continue
        # Avoid matching this Python script or grep/ps wrappers.
        lower_comm = comm.lower()
        if "python" in lower_comm or lower_comm in ("ps", "grep", "rg"):
            continue
        found.append(
            HypervisorProcess(
                pid=int(pid_s),
                nice=nice_val,
                comm=comm,
                args=args,
                vcpu_count=parse_vcpu_count(args),
                gpu_flags_found=detect_gpu_accel_flags(args),
                mem_prealloc=bool(MEM_PREALLOC_RE.search(args)),
            )
        )
    return found


def locate_hypervisor_processes() -> list[HypervisorProcess]:
    if not shutil.which("ps"):
        return []
    res = _run_cmd(["ps", "-axo", "pid,ni,comm,args"], timeout=5.0)
    if res.returncode != 0:
        return []
    return parse_ps_hypervisors(res.stdout)


def parse_surfaceflinger_gles(dumpsys_output: str) -> str:
    """Extract the `GLES:` renderer string from `adb shell dumpsys SurfaceFlinger`."""
    m = SURFACEFLINGER_GLES_RE.search(dumpsys_output)
    return m.group(1).strip() if m else ""


def query_surfaceflinger_gles() -> str:
    if not shutil.which("adb"):
        return ""
    res = _run_adb_shell("dumpsys SurfaceFlinger", timeout=10.0)
    if res.returncode != 0:
        return ""
    return parse_surfaceflinger_gles(res.stdout)


def classify_gles_renderer(gles_line: str) -> tuple[bool, bool]:
    """Return (is_virgl_hardware, is_llvmpipe) for a SurfaceFlinger GLES string."""
    lower = gles_line.lower()
    is_llvm = any(
        tok in lower for tok in ("llvmpipe", "swrast", "softpipe", "lavapipe", "swiftshader")
    )
    is_hw_virgl = (
        not is_llvm
        and any(tok in lower for tok in ("virgl", "venus", "gfxstream", "angle", "metal", "apple"))
    )
    return is_hw_virgl, is_llvm


# ---------------------------------------------------------------------------
# P-Core Scheduling & Priority Enforcement
# ---------------------------------------------------------------------------


def pin_hypervisor_process(proc: HypervisorProcess) -> PinActionResult:
    """Remove hypervisor PID from background/E-core QoS and boost priority if permitted."""
    tp_ok = False
    tp_msg = "taskpolicy unavailable"
    rn_ok = False
    rn_msg = "renice unavailable"

    if shutil.which("taskpolicy"):
        res = _run_cmd(["taskpolicy", "-B", "-p", str(proc.pid)], timeout=5.0)
        tp_ok = res.returncode == 0
        tp_msg = "removed background QoS (P-core eligible)" if tp_ok else (res.stderr or res.stdout).strip()

    if shutil.which("renice"):
        res = _run_cmd(["renice", "-n", "-10", "-p", str(proc.pid)], timeout=5.0)
        rn_ok = res.returncode == 0
        if rn_ok:
            rn_msg = "nice set to -10"
        else:
            err = (res.stderr or res.stdout).strip()
            rn_msg = f"not permitted ({err})" if err else "not permitted (run with sudo for -10)"

    return PinActionResult(
        pid=proc.pid,
        comm=proc.comm,
        taskpolicy_ok=tp_ok,
        taskpolicy_msg=tp_msg,
        renice_ok=rn_ok,
        renice_msg=rn_msg,
    )


def parse_noisy_processes(ps_output: str, min_cpu: float = 5.0) -> list[NoisyProcess]:
    """Identify high-CPU or known jitter-inducing macOS background processes."""
    noisy: list[NoisyProcess] = []
    known_lower = {name.lower() for name in NOISY_HOST_PROCS}
    for line in ps_output.splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, cpu_s, comm = parts
        if not pid_s.isdigit():
            continue
        try:
            cpu_val = float(cpu_s)
        except ValueError:
            continue
        base_name = os.path.basename(comm)
        if cpu_val >= min_cpu or (base_name.lower() in known_lower and cpu_val >= 1.0):
            noisy.append(NoisyProcess(pid=int(pid_s), cpu_pct=cpu_val, comm=base_name))
    noisy.sort(key=lambda p: p.cpu_pct, reverse=True)
    return noisy[:10]


def sample_noisy_host_processes() -> list[NoisyProcess]:
    if not shutil.which("ps"):
        return []
    res = _run_cmd(["ps", "-axo", "pid,pcpu,comm"], timeout=5.0)
    if res.returncode != 0:
        return []
    return parse_noisy_processes(res.stdout)


# ---------------------------------------------------------------------------
# Jitter Calibration Gate
# ---------------------------------------------------------------------------


def compute_cv_pct(values: list[float]) -> float:
    """Compute sample coefficient of variation (stdev / mean * 100)."""
    if len(values) < 2:
        return 0.0
    mean = statistics.fmean(values)
    if mean <= 0.0:
        return 0.0
    stdev = statistics.stdev(values)
    return (stdev / mean) * 100.0


def _read_guest_clock_ns() -> Optional[int]:
    if not shutil.which("adb"):
        return None
    res = _run_adb_shell("date +%s%N", timeout=5.0)
    if res.returncode != 0:
        return None
    tok = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
    if tok.isdigit() and len(tok) >= 12:
        return int(tok)
    return None


def calibrate_host_jitter(
    *,
    max_jitter_pct: float = 2.0,
    duration_s: float = 3.0,
    samples: int = 5,
    use_adb: bool = True,
) -> JitterCalibrationResult:
    """Run a 3-second high-resolution timer & host/guest clock drift check across 5 samples."""
    sample_count = max(2, samples)
    per_sample_s = max(0.05, duration_s / float(sample_count))

    host_intervals_ms: list[float] = []
    guest_intervals_ms: list[float] = []
    drift_ms: list[float] = []

    guest_available = use_adb and (_read_guest_clock_ns() is not None)
    note = "" if guest_available else "guest clock unavailable; calibrated host CLOCK_MONOTONIC only"

    for _ in range(sample_count):
        h0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        g0 = _read_guest_clock_ns() if guest_available else None

        # Sleep to cover target interval while avoiding heavy CPU load on host.
        target_end = h0 + int(per_sample_s * 1_000_000_000)
        remaining_s = (target_end - time.clock_gettime_ns(time.CLOCK_MONOTONIC)) / 1_000_000_000.0
        if remaining_s > 0.0:
            time.sleep(remaining_s)

        g1 = _read_guest_clock_ns() if (guest_available and g0 is not None) else None
        h1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)

        h_ms = (h1 - h0) / 1_000_000.0
        host_intervals_ms.append(h_ms)

        if g0 is not None and g1 is not None and g1 >= g0:
            g_ms = (g1 - g0) / 1_000_000.0
            guest_intervals_ms.append(g_ms)
            drift_ms.append(g_ms - h_ms)

    host_cv = compute_cv_pct(host_intervals_ms)
    guest_cv = compute_cv_pct(guest_intervals_ms) if len(guest_intervals_ms) >= 2 else 0.0
    effective_cv = max(host_cv, guest_cv)
    exceeded = effective_cv > max_jitter_pct
    noisy = sample_noisy_host_processes() if exceeded else []

    return JitterCalibrationResult(
        samples=sample_count,
        duration_s=duration_s,
        host_intervals_ms=host_intervals_ms,
        guest_intervals_ms=guest_intervals_ms,
        drift_ms=drift_ms,
        host_cv_pct=host_cv,
        guest_cv_pct=guest_cv,
        effective_cv_pct=effective_cv,
        exceeded_threshold=exceeded,
        max_jitter_pct=max_jitter_pct,
        noisy_processes=noisy,
        note=note,
    )


# ---------------------------------------------------------------------------
# Main Guard Orchestrator
# ---------------------------------------------------------------------------


def run_preflight_guard(
    *,
    pin_host: bool = False,
    require_virgl: bool = False,
    enforce_pcores: bool = False,
    max_jitter_pct: float = 2.0,
    run_jitter: bool = True,
    jitter_duration_s: float = 3.0,
    jitter_samples: int = 5,
    use_adb: bool = True,
) -> HostGuardReport:
    """Execute host hardware, hypervisor, virgl, scheduling, and jitter pre-flight checks."""
    warnings: list[str] = []
    errors: list[str] = []

    hardware = detect_host_hardware()
    hypervisors = locate_hypervisor_processes()

    if not hypervisors:
        warnings.append("No running qemu-system-riscv64 / crosvm / launch_cvd / run_cvd process detected.")

    for proc in hypervisors:
        # 1a) vCPU vs P-core count check
        if hardware.perf_cores is not None and proc.vcpu_count is not None:
            if proc.vcpu_count > hardware.perf_cores:
                msg = (
                    f"{proc.comm} (pid {proc.pid}) configures {proc.vcpu_count} vCPUs > "
                    f"{hardware.perf_cores} Apple Silicon P-cores (forces spillover onto E-cores)."
                )
                if enforce_pcores:
                    errors.append(msg)
                else:
                    warnings.append(msg)

        # 1b) GPU acceleration flags check
        if not proc.gpu_flags_found:
            msg = (
                f"{proc.comm} (pid {proc.pid}) has no virtio-gpu-gl/virgl/venus/gfxstream flag "
                "in command line."
            )
            warnings.append(msg)

        # 1c) Memory preallocation check
        if not proc.mem_prealloc:
            warnings.append(
                f"{proc.comm} (pid {proc.pid}) does not show -mem-prealloc / locked RAM; "
                "mid-trial host page-fault stalls may occur."
            )

    # Cross-check SurfaceFlinger GLES renderer over ADB.
    gles_renderer = query_surfaceflinger_gles() if use_adb else ""
    is_virgl_hw, is_llvmpipe = classify_gles_renderer(gles_renderer)
    if is_llvmpipe:
        msg = f"SurfaceFlinger is using software rendering (llvmpipe/swrast): {gles_renderer}"
        if require_virgl:
            errors.append(msg)
        else:
            warnings.append(msg)
    elif require_virgl and not is_virgl_hw:
        errors.append(
            f"--require-virgl failed: hardware-backed virgl not confirmed "
            f"(GLES={gles_renderer or '<unavailable>'})."
        )

    # 2) P-core scheduling & priority enforcement
    pin_results: list[PinActionResult] = []
    if pin_host or enforce_pcores:
        for proc in hypervisors:
            pr = pin_hypervisor_process(proc)
            pin_results.append(pr)
            if not pr.taskpolicy_ok:
                msg = f"taskpolicy -B -p {proc.pid} failed: {pr.taskpolicy_msg}"
                if enforce_pcores:
                    errors.append(msg)
                else:
                    warnings.append(msg)
            if not pr.renice_ok:
                warnings.append(f"renice -n -10 -p {proc.pid}: {pr.renice_msg}")

    # 3) Jitter calibration gate
    jitter: Optional[JitterCalibrationResult] = None
    if run_jitter:
        jitter = calibrate_host_jitter(
            max_jitter_pct=max_jitter_pct,
            duration_s=jitter_duration_s,
            samples=jitter_samples,
            use_adb=use_adb,
        )
        if jitter.exceeded_threshold:
            noisy_str = ", ".join(
                f"{p.comm}({p.cpu_pct:.1f}%)" for p in jitter.noisy_processes[:5]
            )
            detail = f" [noisy: {noisy_str}]" if noisy_str else ""
            msg = (
                f"Host jitter CV {jitter.effective_cv_pct:.2f}% exceeds "
                f"--max-jitter {max_jitter_pct:.2f}%{detail}."
            )
            if enforce_pcores:
                errors.append(msg)
            else:
                warnings.append(msg)

    passed = len(errors) == 0
    return HostGuardReport(
        hardware=hardware,
        hypervisors=hypervisors,
        gles_renderer=gles_renderer,
        is_virgl_hardware=is_virgl_hw,
        is_llvmpipe=is_llvmpipe,
        pin_results=pin_results,
        jitter=jitter,
        wrapper_command=COLD_BOOT_WRAPPER_HINT,
        warnings=warnings,
        errors=errors,
        passed=passed,
    )


def format_report_text(report: HostGuardReport) -> str:
    hw = report.hardware
    lines = [
        "=== macOS Apple Silicon Host Guard ===",
        f"Host Chip:    {hw.chip_model}",
        f"Cores:        P-cores={hw.perf_cores if hw.perf_cores is not None else '?'}, "
        f"E-cores={hw.eff_cores if hw.eff_cores is not None else '?'}, "
        f"Logical={hw.total_logical_cpus if hw.total_logical_cpus is not None else '?'}",
        f"GLES:         {report.gles_renderer or '<unavailable>'} "
        f"(virgl_hw={report.is_virgl_hardware}, llvmpipe={report.is_llvmpipe})",
    ]
    if report.hypervisors:
        for proc in report.hypervisors:
            gpu_s = ",".join(proc.gpu_flags_found) if proc.gpu_flags_found else "none"
            lines.append(
                f"Hypervisor:   pid={proc.pid} ni={proc.nice} comm={proc.comm} "
                f"vcpus={proc.vcpu_count if proc.vcpu_count is not None else '?'} "
                f"gpu=[{gpu_s}] mem_prealloc={proc.mem_prealloc}"
            )
    else:
        lines.append("Hypervisor:   <none detected>")

    for pr in report.pin_results:
        lines.append(
            f"Pin Policy:   pid={pr.pid} ({pr.comm}) "
            f"taskpolicy={'OK' if pr.taskpolicy_ok else 'FAIL'} ({pr.taskpolicy_msg}); "
            f"renice={'OK' if pr.renice_ok else 'WARN'} ({pr.renice_msg})"
        )

    if report.jitter is not None:
        j = report.jitter
        lines.append(
            f"Jitter Gate:  effective_cv={j.effective_cv_pct:.2f}% "
            f"(host={j.host_cv_pct:.2f}%, guest={j.guest_cv_pct:.2f}%, "
            f"max={j.max_jitter_pct:.2f}%, status={'FAIL' if j.exceeded_threshold else 'PASS'})"
        )
        if j.note:
            lines.append(f"              note: {j.note}")
        if j.noisy_processes:
            top = ", ".join(f"{p.comm}({p.cpu_pct:.1f}%)" for p in j.noisy_processes[:5])
            lines.append(f"Noisy Procs:  {top}")

    for w in report.warnings:
        lines.append(f"[WARN] {w}")
    for e in report.errors:
        lines.append(f"[FAIL] {e}")

    lines.append(f"Cold-boot wrapper: {report.wrapper_command}")
    return "\n".join(lines)


def format_report_markdown(report: HostGuardReport) -> list[str]:
    hw = report.hardware
    p_str = str(hw.perf_cores) if hw.perf_cores is not None else "unknown"
    e_str = str(hw.eff_cores) if hw.eff_cores is not None else "unknown"
    lines = [
        f"- **Host Environment:** `{hw.chip_model}` (`platform={hw.platform}`, P-cores=`{p_str}`, E-cores=`{e_str}`)",
        f"- **GLES Renderer:** `{report.gles_renderer or '<unavailable>'}` "
        f"(hardware_virgl=`{report.is_virgl_hardware}`, llvmpipe=`{report.is_llvmpipe}`)",
    ]
    if report.jitter is not None:
        j = report.jitter
        lines.append(
            f"- **Pre-Flight Jitter:** `CV={j.effective_cv_pct:.2f}%` "
            f"(host=`{j.host_cv_pct:.2f}%`, guest=`{j.guest_cv_pct:.2f}%`, "
            f"threshold=`{j.max_jitter_pct:.2f}%`, status=`{'FAIL' if j.exceeded_threshold else 'PASS'}`)"
        )
    if report.hypervisors:
        hv = ", ".join(
            f"`{p.comm}`(pid={p.pid}, vcpus={p.vcpu_count if p.vcpu_count is not None else '?'}, "
            f"mem_prealloc={p.mem_prealloc})"
            for p in report.hypervisors
        )
        lines.append(f"- **Hypervisor:** {hv}")
    if report.warnings:
        lines.append(f"- **Host Guard Warnings:** {len(report.warnings)}")
    return lines


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="macOS Apple Silicon host-tuning and pre-flight validation guard for Nandina."
    )
    parser.add_argument(
        "--pin-host",
        action="store_true",
        help="Apply taskpolicy -B and renice -n -10 (when permitted) to running hypervisor PIDs.",
    )
    parser.add_argument(
        "--enforce-pcores",
        action="store_true",
        help="Fail fast if vCPUs exceed P-cores, taskpolicy fails, or jitter exceeds --max-jitter.",
    )
    parser.add_argument(
        "--require-virgl",
        action="store_true",
        help="Fail fast if SurfaceFlinger reports llvmpipe or lacks hardware-backed virgl.",
    )
    parser.add_argument(
        "--max-jitter",
        type=float,
        default=2.0,
        help="Maximum allowed host/guest jitter CV %% before warning/aborting (default: 2.0).",
    )
    parser.add_argument(
        "--skip-jitter",
        action="store_true",
        help="Skip the 3-second jitter calibration gate.",
    )
    parser.add_argument(
        "--no-adb",
        action="store_true",
        help="Skip ADB queries (SurfaceFlinger GLES and guest clock).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit report as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.max_jitter < 0.0:
        print("Error: --max-jitter must be non-negative.", file=sys.stderr)
        return 2

    report = run_preflight_guard(
        pin_host=args.pin_host,
        require_virgl=args.require_virgl,
        enforce_pcores=args.enforce_pcores,
        max_jitter_pct=args.max_jitter,
        run_jitter=not args.skip_jitter,
        use_adb=not args.no_adb,
    )

    if args.json:
        print(json.dumps(dataclasses.asdict(report), indent=2))
    else:
        print(format_report_text(report))

    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
