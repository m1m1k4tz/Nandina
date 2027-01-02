#!/usr/bin/env python3
"""Headless ADB benchmark orchestrator and bottleneck analyzer for Project Nandina.

Runs repeatable, screenrecord-free performance experiments over ADB and emits:
  - results_raw.csv      (raw per-trial measurements)
  - results_summary.md   (median, min, max, IQR tables + overhead/speedup ratios + bottleneck report)

Uses only the Python 3 standard library.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import os
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import macos_host_guard

DEVICE_PPSSPP_INI_PATH = "/sdcard/PSP/SYSTEM/ppsspp.ini"
DEVICE_PERF_DATA_PATH = "/data/local/tmp/nandina_paper_perf.data"

PPSSPP_PACKAGE = "org.ppsspp.ppsspp"
PPSSPP_ACTIVITY = "org.ppsspp.ppsspp/.PpssppActivity"
MINDUSTRY_PACKAGE = "io.anuke.mindustry"
SPD_PACKAGE = "com.shatteredpixel.shatteredpixeldungeon"

PROPS_TO_QUERY = (
    "ro.product.cpu.abilist",
    "ro.dalvik.vm.native.bridge",
    "ro.dalvik.vm.isa.arm64",
    "persist.sys.nativebridge",
)

# Output format of tests/nandina_stress/nandina_stress.cc:
#   [PASS] jit_wx_mprotect_10m                12345678 ns  (...)
STRESS_LINE_RE = re.compile(
    r"^\s*\[(PASS|FAIL)\]\s+([A-Za-z0-9_]+)\s+(\d+)\s+ns(?:\s+\((.*)\))?\s*$"
)

# PPSSPP logcat FPS/VPS patterns (varies by PPSSPP version/build).
PPSSPP_FPS_RE = re.compile(
    r"(?:FPS|fps)\s*[:=]\s*(\d+(?:\.\d+)?)",
)
PPSSPP_VPS_RE = re.compile(
    r"(?:VPS|vps)\s*[:=]\s*(\d+(?:\.\d+)?)",
)
PPSSPP_SPEED_RE = re.compile(
    r"(?:speed|Speed)\s*[:=]\s*(\d+(?:\.\d+)?)\s*%",
)

# dumpsys gfxinfo summary patterns.
GFX_PERCENTILE_RE = re.compile(
    r"(50th|90th|95th|99th)\s+percentile:\s*(\d+(?:\.\d+)?)\s*ms",
    re.IGNORECASE,
)
GFX_JANKY_RE = re.compile(
    r"Janky\s+frames:\s*(\d+)\s*\((\d+(?:\.\d+)?)%\)",
    re.IGNORECASE,
)
GFX_TOTAL_FRAMES_RE = re.compile(
    r"Total\s+frames\s+rendered:\s*(\d+)",
    re.IGNORECASE,
)

# simpleperf report row patterns.
# Typical output line with `--sort dso,symbol -n`:
#   24.51%   1234   /system/lib64/libnandina.so   berberis::ExecuteGuest
SIMPLEPERF_ROW_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)%\s+(\d+)\s+(\S+)\s+(.+?)\s*$"
)

# Bottleneck classifier regexes (checked in priority order).
BUCKET_SYSCALL_RE = re.compile(
    r"\[kernel\.kallsyms\]|vmlinux|__arm64_sys|__riscv_sys|\bsys_|"
    r"do_page_fault|handle_mm_fault|page_fault|\bfutex\b|\bmmap\b|\bmprotect\b|"
    r"syscall|entry_common|__kernel_|do_mmap|do_mprotect",
    re.IGNORECASE,
)
BUCKET_GPU_RE = re.compile(
    r"\bmesa\b|\bvirgl\b|\bllvmpipe\b|\bgallium\b|\bswrast\b|\bzink\b|"
    r"libdri|dri_driver|libgl(?:es)?|libegl|libvulkan|vulkan_|\bangle\b|"
    r"renderengine|surfaceflinger|libhwui|libskia|skia::|gfxstream|ranchu",
    re.IGNORECASE,
)
BUCKET_JNI_RE = re.compile(
    r"\blibart\b|nativebridge|libnativebridge|\bjni\b|trampoline|proxy_loader|"
    r"libberberis_proxy|dalvik|art_quick|art_jni|java::|ExecuteSwitch",
    re.IGNORECASE,
)
BUCKET_TRANSLATION_RE = re.compile(
    r"libnandina|libberberis|nandina|berberis|lite_translator|heavy_optimizer|"
    r"translation_cache|direct_dispatch|indirect_dispatch|\[JIT\]|\banon\b|"
    r"dynarec|ppsspp|libmindustry|libgdx",
    re.IGNORECASE,
)

CATEGORY_LABELS = {
    "translation": "Guest/Nandina DynaRec & dispatcher",
    "jni": "ART / JNI boundary & NativeBridge thunking",
    "syscall": "Guest Linux kernel / futex / mmap syscalls",
    "gpu": "Userspace Mesa / virgl / llvmpipe graphics",
}

BOUND_DIAGNOSIS = {
    "translation": "CPU-translation-bound",
    "jni": "JNI-bound",
    "syscall": "syscall-bound",
    "gpu": "GPU-rasterization-bound",
}


@dataclasses.dataclass
class RawRecord:
    workload: str
    variant: str
    trial: int
    metric: str
    value: float
    unit: str
    notes: str = ""


@dataclasses.dataclass
class Stats:
    count: int
    median: float
    minimum: float
    maximum: float
    iqr: float


@dataclasses.dataclass
class HotspotEntry:
    overhead_pct: float
    samples: int
    dso: str
    symbol: str
    category: str


@dataclasses.dataclass
class BottleneckReport:
    workload: str
    variant: str
    category_pct: dict[str, float]
    unclassified_pct: float
    dominant_category: str
    diagnosis: str
    top_entries: list[HotspotEntry]
    raw_report_path: Optional[pathlib.Path] = None
    error: str = ""


# ---------------------------------------------------------------------------
# Statistical Helpers
# ---------------------------------------------------------------------------


def percentile_linear(sorted_values: list[float], pct: float) -> float:
    """Compute percentile (0..100) using linear interpolation on a sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac


def compute_stats(values: list[float]) -> Optional[Stats]:
    if not values:
        return None
    ordered = sorted(values)
    q1 = percentile_linear(ordered, 25.0)
    q3 = percentile_linear(ordered, 75.0)
    return Stats(
        count=len(ordered),
        median=float(statistics.median(ordered)),
        minimum=ordered[0],
        maximum=ordered[-1],
        iqr=q3 - q1,
    )


def format_float(value: float, unit: str = "") -> str:
    if unit == "ns":
        return f"{value:,.0f}"
    if abs(value) >= 100.0:
        return f"{value:.2f}"
    if abs(value) >= 1.0:
        return f"{value:.3f}"
    return f"{value:.4f}"


# ---------------------------------------------------------------------------
# Parsers (pure functions for easy offline testing)
# ---------------------------------------------------------------------------


def parse_stress_output(stdout: str) -> dict[str, tuple[bool, int, str]]:
    """Return {test_name: (passed, elapsed_ns, detail)} from nandina_stress stdout."""
    results: dict[str, tuple[bool, int, str]] = {}
    for line in stdout.splitlines():
        m = STRESS_LINE_RE.match(line)
        if not m:
            continue
        passed = m.group(1) == "PASS"
        name = m.group(2)
        elapsed_ns = int(m.group(3))
        detail = (m.group(4) or "").strip()
        results[name] = (passed, elapsed_ns, detail)
    return results


def parse_gfxinfo_framestats(output: str) -> dict[str, float]:
    """Extract frame-time percentiles (ms), jank %, total_frames, and est FPS from dumpsys gfxinfo."""
    metrics: dict[str, float] = {}
    frame_times_ms: list[float] = []

    in_profile = False
    header_cols: dict[str, int] = {}
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if line == "---PROFILEDATA---":
            in_profile = not in_profile
            header_cols = {}
            continue
        if in_profile:
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if not header_cols:
                header_cols = {col: idx for idx, col in enumerate(parts) if col}
                continue
            try:
                flags_idx = header_cols.get("Flags", 0)
                if flags_idx < len(parts) and parts[flags_idx] not in ("0", ""):
                    continue
                intended_idx = header_cols.get("IntendedVsync", 1)
                completed_idx = header_cols.get("FrameCompleted", 13)
                if completed_idx >= len(parts) or intended_idx >= len(parts):
                    continue
                intended_ns = int(parts[intended_idx])
                completed_ns = int(parts[completed_idx])
                if intended_ns > 0 and completed_ns > intended_ns:
                    delta_ms = (completed_ns - intended_ns) / 1_000_000.0
                    if 0.0 < delta_ms < 10_000.0:
                        frame_times_ms.append(delta_ms)
            except (ValueError, IndexError):
                continue

    if frame_times_ms:
        ordered = sorted(frame_times_ms)
        metrics["p50_ms"] = percentile_linear(ordered, 50.0)
        metrics["p90_ms"] = percentile_linear(ordered, 90.0)
        metrics["p95_ms"] = percentile_linear(ordered, 95.0)
        metrics["p99_ms"] = percentile_linear(ordered, 99.0)
        janky = sum(1 for t in ordered if t > 16.6667)
        metrics["jank_pct"] = (janky / len(ordered)) * 100.0
        metrics["total_frames"] = float(len(ordered))

    # Overlay/backfill from Android summary lines when available.
    for m in GFX_PERCENTILE_RE.finditer(output):
        label = m.group(1).lower()
        val = float(m.group(2))
        key = {
            "50th": "p50_ms",
            "90th": "p90_ms",
            "95th": "p95_ms",
            "99th": "p99_ms",
        }[label]
        metrics.setdefault(key, val)

    jank_match = GFX_JANKY_RE.search(output)
    if jank_match and "jank_pct" not in metrics:
        metrics["jank_pct"] = float(jank_match.group(2))

    total_match = GFX_TOTAL_FRAMES_RE.search(output)
    if total_match and "total_frames" not in metrics:
        metrics["total_frames"] = float(total_match.group(1))

    return metrics


def parse_ppsspp_logcat(log_text: str) -> dict[str, float]:
    """Parse median FPS, VPS, and speed % emitted by PPSSPP in logcat (if present)."""
    fps_vals: list[float] = []
    vps_vals: list[float] = []
    speed_vals: list[float] = []

    for line in log_text.splitlines():
        if "ppsspp" not in line.lower() and "fps" not in line.lower() and "vps" not in line.lower():
            continue
        m_fps = PPSSPP_FPS_RE.search(line)
        if m_fps:
            val = float(m_fps.group(1))
            if 0.0 < val < 1000.0:
                fps_vals.append(val)
        m_vps = PPSSPP_VPS_RE.search(line)
        if m_vps:
            val = float(m_vps.group(1))
            if 0.0 < val < 1000.0:
                vps_vals.append(val)
        m_spd = PPSSPP_SPEED_RE.search(line)
        if m_spd:
            val = float(m_spd.group(1))
            if 0.0 < val < 5000.0:
                speed_vals.append(val)

    out: dict[str, float] = {}
    if fps_vals:
        out["fps"] = float(statistics.median(fps_vals))
    if vps_vals:
        out["vps"] = float(statistics.median(vps_vals))
    if speed_vals:
        out["speed_pct"] = float(statistics.median(speed_vals))
    return out


def classify_hotspot(dso: str, symbol: str) -> str:
    target = f"{dso} {symbol}"
    if BUCKET_SYSCALL_RE.search(target):
        return "syscall"
    if BUCKET_GPU_RE.search(target):
        return "gpu"
    if BUCKET_JNI_RE.search(target):
        return "jni"
    if BUCKET_TRANSLATION_RE.search(target):
        return "translation"
    return "unclassified"


def classify_simpleperf_report(
    workload: str,
    variant: str,
    report_text: str,
    raw_report_path: Optional[pathlib.Path] = None,
) -> BottleneckReport:
    """Categorize simpleperf report rows into the four Nandina bottleneck buckets."""
    category_pct = {k: 0.0 for k in CATEGORY_LABELS}
    unclassified_pct = 0.0
    entries: list[HotspotEntry] = []

    for line in report_text.splitlines():
        m = SIMPLEPERF_ROW_RE.match(line)
        if not m:
            continue
        pct = float(m.group(1))
        samples = int(m.group(2))
        dso = m.group(3)
        symbol = m.group(4)
        cat = classify_hotspot(dso, symbol)
        entry = HotspotEntry(
            overhead_pct=pct,
            samples=samples,
            dso=dso,
            symbol=symbol,
            category=cat,
        )
        entries.append(entry)
        if cat in category_pct:
            category_pct[cat] += pct
        else:
            unclassified_pct += pct

    ranked = sorted(category_pct.items(), key=lambda kv: kv[1], reverse=True)
    dominant = ranked[0][0] if ranked and ranked[0][1] > 0.0 else "unclassified"
    diagnosis = BOUND_DIAGNOSIS.get(dominant, "inconclusive (no dominant hotspot)")
    top_entries = sorted(entries, key=lambda e: e.overhead_pct, reverse=True)[:10]

    return BottleneckReport(
        workload=workload,
        variant=variant,
        category_pct=category_pct,
        unclassified_pct=unclassified_pct,
        dominant_category=dominant,
        diagnosis=diagnosis,
        top_entries=top_entries,
        raw_report_path=raw_report_path,
    )


# ---------------------------------------------------------------------------
# ADB Helpers
# ---------------------------------------------------------------------------


def adb_base_cmd() -> list[str]:
    cmd = ["adb"]
    serial = os.environ.get("ANDROID_SERIAL", "").strip()
    if serial:
        cmd.extend(["-s", serial])
    return cmd


def run_adb(
    args: list[str],
    *,
    check: bool = False,
    capture_output: bool = True,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        adb_base_cmd() + args,
        check=check,
        capture_output=capture_output,
        text=True,
        errors="replace",
        timeout=timeout,
    )


def ensure_adb_ready() -> str:
    if shutil.which("adb") is None:
        print("Error: 'adb' not found on PATH. Install Android platform-tools.", file=sys.stderr)
        sys.exit(1)
    res = run_adb(["devices"], check=False)
    if res.returncode != 0:
        print(f"Error: 'adb devices' failed: {res.stderr.strip()}", file=sys.stderr)
        sys.exit(1)
    active = [
        line.split()[0]
        for line in res.stdout.splitlines()[1:]
        if line.strip() and line.split()[-1] == "device"
    ]
    if not active:
        print("Error: No active ADB device detected. Check 'adb devices'.", file=sys.stderr)
        sys.exit(1)
    target = os.environ.get("ANDROID_SERIAL", "").strip()
    if target and target not in active:
        print(
            f"Error: ANDROID_SERIAL={target!r} not in active devices: {', '.join(active)}",
            file=sys.stderr,
        )
        sys.exit(1)
    chosen = target or active[0]
    print(f"[adb] Connected target: {chosen}")
    return chosen


def query_device_props(output_dir: pathlib.Path) -> dict[str, str]:
    props: dict[str, str] = {}
    lines: list[str] = []
    for prop in PROPS_TO_QUERY:
        res = run_adb(["shell", "getprop", prop], check=False)
        val = res.stdout.strip() if res.returncode == 0 else "<error>"
        props[prop] = val
        lines.append(f"{prop}={val or '<unset>'}")
    (output_dir / "device_props.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return props


def guest_has_simpleperf() -> bool:
    res = run_adb(["shell", "command", "-v", "simpleperf"], check=False)
    return res.returncode == 0 and bool(res.stdout.strip())


def device_file_exists(path: str) -> bool:
    res = run_adb(["shell", "test", "-x", path], check=False)
    return res.returncode == 0


def wait_for_pid(package: str, timeout_s: float = 15.0) -> Optional[int]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = run_adb(["shell", "pidof", package], check=False)
        if res.returncode == 0 and res.stdout.strip():
            tok = res.stdout.strip().split()[0]
            if tok.isdigit():
                return int(tok)
        time.sleep(0.5)
    return None


def build_ppsspp_ini(backend: str, jit: bool) -> str:
    graphics_backend = 0 if backend == "gles" else 3
    return "\n".join(
        [
            "[General]",
            "FirstRun = False",
            "",
            "[CPU]",
            f"Jit = {'True' if jit else 'False'}",
            "",
            "[Graphics]",
            f"GraphicsBackend = {graphics_backend}",
            "ShowFPSCounter = 3",
            "",
        ]
    )


def push_ppsspp_config(backend: str, jit: bool) -> None:
    ini_contents = build_ppsspp_ini(backend, jit)
    remote_dir = str(pathlib.PurePosixPath(DEVICE_PPSSPP_INI_PATH).parent)
    run_adb(["shell", "mkdir", "-p", remote_dir], check=True)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".ini", prefix="ppsspp_", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(ini_contents)
        tmp_path = pathlib.Path(tmp.name)
    try:
        run_adb(["push", str(tmp_path), DEVICE_PPSSPP_INI_PATH], check=True)
    finally:
        tmp_path.unlink(missing_ok=True)


def run_simpleperf_report(output_dir: pathlib.Path, tag: str) -> tuple[str, pathlib.Path]:
    report_path = output_dir / f"simpleperf_{tag}.txt"
    cmd = (
        f"simpleperf report -i {DEVICE_PERF_DATA_PATH} "
        "--sort dso,symbol -n --percent-limit 0.1"
    )
    res = run_adb(["shell", cmd], check=False, timeout=60)
    if res.returncode != 0:
        # Retry without --percent-limit for older simpleperf builds.
        fallback_cmd = f"simpleperf report -i {DEVICE_PERF_DATA_PATH} --sort dso,symbol -n"
        res = run_adb(["shell", fallback_cmd], check=False, timeout=60)
    text = res.stdout if res.returncode == 0 else ""
    report_path.write_text(text or res.stderr, encoding="utf-8")
    return text, report_path


def start_logcat_buffer() -> tuple[subprocess.Popen[str], list[str], threading.Thread, threading.Event]:
    run_adb(["logcat", "-c"], check=False)
    proc = subprocess.Popen(
        adb_base_cmd() + ["logcat", "-v", "brief"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    lines: list[str] = []
    stop_event = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            if stop_event.is_set() and proc.poll() is not None:
                break

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return proc, lines, thread, stop_event


def stop_logcat_buffer(
    proc: subprocess.Popen[str],
    thread: threading.Thread,
    stop_event: threading.Event,
) -> None:
    stop_event.set()
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
    thread.join(timeout=3)


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------


def run_stress_workload(
    *,
    arm64_bin: str,
    rv64_bin: str,
    trials: int,
    has_simpleperf: bool,
    output_dir: pathlib.Path,
) -> tuple[list[RawRecord], list[BottleneckReport]]:
    records: list[RawRecord] = []
    reports: list[BottleneckReport] = []

    variants = [("arm64_nandina", arm64_bin), ("riscv64_native", rv64_bin)]
    for variant, dev_bin in variants:
        if not device_file_exists(dev_bin):
            print(f"[stress] Skipping {variant}: {dev_bin} not found or not executable on device.")
            continue

        print(f"[stress] Warmup run for {variant} ({dev_bin})")
        run_adb(["shell", dev_bin], check=False, timeout=180)

        for trial in range(1, trials + 1):
            is_final = trial == trials
            print(f"[stress] {variant} trial {trial}/{trials}" + (" [simpleperf]" if is_final and has_simpleperf else ""))
            res = run_adb(["shell", dev_bin], check=False, timeout=180)
            parsed = parse_stress_output(res.stdout)
            if not parsed:
                print(
                    f"[stress] Warning: no parseable metrics from {dev_bin} (exit {res.returncode}).",
                    file=sys.stderr,
                )
            for test_name, (passed, elapsed_ns, detail) in parsed.items():
                status_note = detail if passed else f"FAIL {detail}".strip()
                records.append(
                    RawRecord(
                        workload="nandina_stress",
                        variant=variant,
                        trial=trial,
                        metric=test_name,
                        value=float(elapsed_ns),
                        unit="ns",
                        notes=status_note,
                    )
                )

            if is_final and has_simpleperf:
                run_adb(["shell", "rm", "-f", DEVICE_PERF_DATA_PATH], check=False)
                sp = run_adb(
                    [
                        "shell",
                        "simpleperf",
                        "record",
                        "--call-graph",
                        "fp",
                        "-o",
                        DEVICE_PERF_DATA_PATH,
                        "--",
                        dev_bin,
                    ],
                    check=False,
                    timeout=180,
                )
                if sp.returncode == 0:
                    text, path = run_simpleperf_report(output_dir, f"stress_{variant}")
                    reports.append(classify_simpleperf_report("nandina_stress", variant, text, path))
                else:
                    reports.append(
                        BottleneckReport(
                            workload="nandina_stress",
                            variant=variant,
                            category_pct={k: 0.0 for k in CATEGORY_LABELS},
                            unclassified_pct=0.0,
                            dominant_category="unclassified",
                            diagnosis="simpleperf failed",
                            top_entries=[],
                            error=(sp.stderr or sp.stdout).strip(),
                        )
                    )

    return records, reports


def launch_package(package: str, rom_path: Optional[str] = None) -> None:
    run_adb(["shell", "am", "force-stop", package], check=False)
    time.sleep(0.5)
    if package == PPSSPP_PACKAGE and rom_path:
        uri = rom_path if rom_path.startswith("file://") else f"file://{rom_path}"
        run_adb(
            [
                "shell",
                "am",
                "start",
                "-n",
                PPSSPP_ACTIVITY,
                "-a",
                "android.intent.action.VIEW",
                "-d",
                uri,
            ],
            check=False,
        )
    else:
        run_adb(
            [
                "shell",
                "monkey",
                "-p",
                package,
                "-c",
                "android.intent.category.LAUNCHER",
                "1",
            ],
            check=False,
        )


def run_ppsspp_workload(
    *,
    rom_path: Optional[str],
    backend: str,
    trials: int,
    warmup_s: float,
    sample_s: float,
    has_simpleperf: bool,
    output_dir: pathlib.Path,
) -> tuple[list[RawRecord], list[BottleneckReport]]:
    records: list[RawRecord] = []
    reports: list[BottleneckReport] = []

    if not rom_path:
        print("[ppsspp] Skipping PPSSPP workload: --rom-path not specified.")
        return records, reports

    for jit_enabled in (False, True):
        variant = "jit_dynarec" if jit_enabled else "interpreter"
        push_ppsspp_config(backend, jit_enabled)
        print(f"[ppsspp] Mode={variant} (Jit={jit_enabled}, backend={backend})")

        for trial in range(1, trials + 1):
            is_final = trial == trials
            print(
                f"[ppsspp] {variant} trial {trial}/{trials} "
                f"(warmup={warmup_s}s, sample={sample_s}s)"
                + (" [simpleperf]" if is_final and has_simpleperf else "")
            )
            log_proc, log_lines, log_thread, log_stop = start_logcat_buffer()
            try:
                launch_package(PPSSPP_PACKAGE, rom_path=rom_path)
                pid = wait_for_pid(PPSSPP_PACKAGE, timeout_s=15.0)
                time.sleep(warmup_s)
                run_adb(["shell", "dumpsys", "gfxinfo", PPSSPP_PACKAGE, "reset"], check=False)

                sp_proc: Optional[subprocess.Popen[str]] = None
                if is_final and has_simpleperf and pid is not None:
                    run_adb(["shell", "rm", "-f", DEVICE_PERF_DATA_PATH], check=False)
                    sp_proc = subprocess.Popen(
                        adb_base_cmd()
                        + [
                            "shell",
                            "simpleperf",
                            "record",
                            "--call-graph",
                            "fp",
                            "-p",
                            str(pid),
                            "--duration",
                            str(max(1, int(math.ceil(sample_s)))),
                            "-o",
                            DEVICE_PERF_DATA_PATH,
                        ],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        errors="replace",
                    )

                time.sleep(sample_s)
                gfx_res = run_adb(
                    ["shell", "dumpsys", "gfxinfo", PPSSPP_PACKAGE, "framestats"],
                    check=False,
                    timeout=30,
                )
                gfx_metrics = parse_gfxinfo_framestats(gfx_res.stdout)

                if sp_proc is not None:
                    sp_out, sp_err = sp_proc.communicate(timeout=int(sample_s) + 30)
                    if sp_proc.returncode == 0:
                        text, path = run_simpleperf_report(output_dir, f"ppsspp_{variant}")
                        reports.append(classify_simpleperf_report("ppsspp", variant, text, path))
                    else:
                        reports.append(
                            BottleneckReport(
                                workload="ppsspp",
                                variant=variant,
                                category_pct={k: 0.0 for k in CATEGORY_LABELS},
                                unclassified_pct=0.0,
                                dominant_category="unclassified",
                                diagnosis="simpleperf failed",
                                top_entries=[],
                                error=(sp_err or sp_out).strip(),
                            )
                        )
            finally:
                stop_logcat_buffer(log_proc, log_thread, log_stop)
                run_adb(["shell", "am", "force-stop", PPSSPP_PACKAGE], check=False)

            log_metrics = parse_ppsspp_logcat("".join(log_lines))
            if "fps" in log_metrics:
                fps_val = log_metrics["fps"]
                fps_source = "logcat"
            elif gfx_metrics.get("total_frames", 0.0) > 0.0 and sample_s > 0.0:
                fps_val = gfx_metrics["total_frames"] / sample_s
                fps_source = "gfxinfo"
            else:
                fps_val = 0.0
                fps_source = "unavailable"

            if fps_val > 0.0:
                records.append(
                    RawRecord("ppsspp", variant, trial, "fps", fps_val, "fps", fps_source)
                )
            if "vps" in log_metrics:
                records.append(
                    RawRecord("ppsspp", variant, trial, "vps", log_metrics["vps"], "vps", "logcat")
                )
            for key in ("p50_ms", "p90_ms", "p95_ms", "p99_ms"):
                if key in gfx_metrics:
                    records.append(
                        RawRecord("ppsspp", variant, trial, key, gfx_metrics[key], "ms", "gfxinfo")
                    )
            if "jank_pct" in gfx_metrics:
                records.append(
                    RawRecord("ppsspp", variant, trial, "jank_pct", gfx_metrics["jank_pct"], "%", "gfxinfo")
                )

    return records, reports


def run_gfxinfo_app_workload(
    *,
    workload_name: str,
    package: str,
    trials: int,
    warmup_s: float,
    sample_s: float,
    has_simpleperf: bool,
    output_dir: pathlib.Path,
) -> tuple[list[RawRecord], list[BottleneckReport]]:
    records: list[RawRecord] = []
    reports: list[BottleneckReport] = []

    for trial in range(1, trials + 1):
        is_final = trial == trials
        print(
            f"[{workload_name}] trial {trial}/{trials} "
            f"(warmup={warmup_s}s, sample={sample_s}s)"
            + (" [simpleperf]" if is_final and has_simpleperf else "")
        )
        launch_package(package)
        pid = wait_for_pid(package, timeout_s=15.0)
        time.sleep(warmup_s)

        run_adb(["shell", "dumpsys", "gfxinfo", package, "reset"], check=False)

        sp_proc: Optional[subprocess.Popen[str]] = None
        if is_final and has_simpleperf and pid is not None:
            run_adb(["shell", "rm", "-f", DEVICE_PERF_DATA_PATH], check=False)
            sp_proc = subprocess.Popen(
                adb_base_cmd()
                + [
                    "shell",
                    "simpleperf",
                    "record",
                    "--call-graph",
                    "fp",
                    "-p",
                    str(pid),
                    "--duration",
                    str(max(1, int(math.ceil(sample_s)))),
                    "-o",
                    DEVICE_PERF_DATA_PATH,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
            )

        time.sleep(sample_s)
        gfx_res = run_adb(
            ["shell", "dumpsys", "gfxinfo", package, "framestats"],
            check=False,
            timeout=30,
        )
        metrics = parse_gfxinfo_framestats(gfx_res.stdout)

        if sp_proc is not None:
            sp_out, sp_err = sp_proc.communicate(timeout=int(sample_s) + 30)
            if sp_proc.returncode == 0:
                text, path = run_simpleperf_report(output_dir, workload_name)
                reports.append(classify_simpleperf_report(workload_name, package, text, path))
            else:
                reports.append(
                    BottleneckReport(
                        workload=workload_name,
                        variant=package,
                        category_pct={k: 0.0 for k in CATEGORY_LABELS},
                        unclassified_pct=0.0,
                        dominant_category="unclassified",
                        diagnosis="simpleperf failed",
                        top_entries=[],
                        error=(sp_err or sp_out).strip(),
                    )
                )

        run_adb(["shell", "am", "force-stop", package], check=False)

        for key in ("p50_ms", "p90_ms", "p95_ms", "p99_ms"):
            if key in metrics:
                records.append(RawRecord(workload_name, package, trial, key, metrics[key], "ms", "gfxinfo"))
        if "jank_pct" in metrics:
            records.append(RawRecord(workload_name, package, trial, "jank_pct", metrics["jank_pct"], "%", "gfxinfo"))
        if metrics.get("total_frames", 0.0) > 0.0 and sample_s > 0.0:
            records.append(
                RawRecord(
                    workload_name,
                    package,
                    trial,
                    "fps",
                    metrics["total_frames"] / sample_s,
                    "fps",
                    "gfxinfo",
                )
            )

    return records, reports


# ---------------------------------------------------------------------------
# Export & Reporting
# ---------------------------------------------------------------------------


def write_raw_csv(records: list[RawRecord], csv_path: pathlib.Path) -> None:
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["workload", "variant", "trial", "metric", "value", "unit", "notes"])
        for r in records:
            writer.writerow([r.workload, r.variant, r.trial, r.metric, r.value, r.unit, r.notes])


def aggregate_records(records: list[RawRecord]) -> dict[tuple[str, str, str, str], Stats]:
    grouped: dict[tuple[str, str, str, str], list[float]] = {}
    for r in records:
        key = (r.workload, r.variant, r.metric, r.unit)
        grouped.setdefault(key, []).append(r.value)
    out: dict[tuple[str, str, str, str], Stats] = {}
    for key, vals in grouped.items():
        st = compute_stats(vals)
        if st is not None:
            out[key] = st
    return out


def render_summary_markdown(
    *,
    records: list[RawRecord],
    bottlenecks: list[BottleneckReport],
    props: dict[str, str],
    trials: int,
    warmup_s: float,
    sample_s: float,
    host_report: Optional[macos_host_guard.HostGuardReport] = None,
) -> str:
    agg = aggregate_records(records)
    lines: list[str] = [
        "# Nandina Benchmark Summary",
        "",
        f"- **Trials:** {trials} | **Warmup:** {warmup_s}s | **Sample:** {sample_s}s | **Screenrecord:** disabled",
    ]
    if props:
        prop_str = ", ".join(f"`{k}={v or '<unset>'}`" for k, v in props.items())
        lines.append(f"- **Device Props:** {prop_str}")
    if host_report is not None:
        lines.extend(macos_host_guard.format_report_markdown(host_report))
    lines.append("")

    # Section 1: nandina_stress overhead ratios
    stress_metrics = sorted({m for (w, _v, m, _u) in agg if w == "nandina_stress"})
    if stress_metrics:
        lines.extend(
            [
                "## 1. `nandina_stress` (ARM64 via Nandina vs. Native RISC-V64)",
                "",
                "| Kernel | ARM64 Median (ns) | ARM64 Min–Max (IQR) | RV64 Median (ns) | RV64 Min–Max (IQR) | Overhead Ratio (ARM64/RV64) |",
                "|---|---:|---|---:|---|---:|",
            ]
        )
        for metric in stress_metrics:
            arm_st = agg.get(("nandina_stress", "arm64_nandina", metric, "ns"))
            rv_st = agg.get(("nandina_stress", "riscv64_native", metric, "ns"))
            arm_med = format_float(arm_st.median, "ns") if arm_st else "—"
            arm_rng = (
                f"{format_float(arm_st.minimum, 'ns')}–{format_float(arm_st.maximum, 'ns')} "
                f"(IQR {format_float(arm_st.iqr, 'ns')})"
                if arm_st
                else "—"
            )
            rv_med = format_float(rv_st.median, "ns") if rv_st else "—"
            rv_rng = (
                f"{format_float(rv_st.minimum, 'ns')}–{format_float(rv_st.maximum, 'ns')} "
                f"(IQR {format_float(rv_st.iqr, 'ns')})"
                if rv_st
                else "—"
            )
            if arm_st and rv_st and rv_st.median > 0.0:
                ratio = f"{arm_st.median / rv_st.median:.2f}x"
            else:
                ratio = "—"
            lines.append(f"| `{metric}` | {arm_med} | {arm_rng} | {rv_med} | {rv_rng} | **{ratio}** |")
        lines.append("")

    # Section 2: PPSSPP Interpreter vs DynaRec
    ppsspp_metrics = sorted({m for (w, _v, m, _u) in agg if w == "ppsspp"})
    if ppsspp_metrics:
        lines.extend(
            [
                "## 2. PPSSPP (`Jit = False` vs. `Jit = True`)",
                "",
                "| Metric | Unit | Interpreter Median (IQR) | Interpreter Min–Max | DynaRec Median (IQR) | DynaRec Min–Max | Speedup / Delta |",
                "|---|---|---:|---|---:|---|---:|",
            ]
        )
        for metric in ppsspp_metrics:
            unit = next((u for (w, _v, m, u) in agg if w == "ppsspp" and m == metric), "")
            interp_st = agg.get(("ppsspp", "interpreter", metric, unit))
            jit_st = agg.get(("ppsspp", "jit_dynarec", metric, unit))
            i_med = f"{format_float(interp_st.median, unit)} ({format_float(interp_st.iqr, unit)})" if interp_st else "—"
            i_rng = f"{format_float(interp_st.minimum, unit)}–{format_float(interp_st.maximum, unit)}" if interp_st else "—"
            j_med = f"{format_float(jit_st.median, unit)} ({format_float(jit_st.iqr, unit)})" if jit_st else "—"
            j_rng = f"{format_float(jit_st.minimum, unit)}–{format_float(jit_st.maximum, unit)}" if jit_st else "—"
            if interp_st and jit_st and interp_st.median > 0.0 and metric in ("fps", "vps"):
                delta = f"**{jit_st.median / interp_st.median:.2f}x**"
            elif interp_st and jit_st and jit_st.median > 0.0 and metric.endswith("_ms"):
                delta = f"{interp_st.median / jit_st.median:.2f}x faster"
            else:
                delta = "—"
            lines.append(f"| `{metric}` | {unit} | {i_med} | {i_rng} | {j_med} | {j_rng} | {delta} |")
        lines.append("")

    # Section 3: App Frame Times (gfxinfo)
    app_workloads = sorted({w for (w, _v, _m, _u) in agg if w not in ("nandina_stress", "ppsspp")})
    if app_workloads:
        lines.extend(
            [
                "## 3. Application Frame Times (`dumpsys gfxinfo framestats`)",
                "",
                "| Workload | Metric | Unit | Median | Min | Max | IQR |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for workload in app_workloads:
            for (w, _v, metric, unit), st in sorted(agg.items()):
                if w != workload:
                    continue
                lines.append(
                    f"| `{workload}` | `{metric}` | {unit} | "
                    f"{format_float(st.median, unit)} | {format_float(st.minimum, unit)} | "
                    f"{format_float(st.maximum, unit)} | {format_float(st.iqr, unit)} |"
                )
        lines.append("")

    # Section 4: Automated Bottleneck Classifier
    if bottlenecks:
        lines.extend(
            [
                "## 4. Automated Bottleneck Classification (`simpleperf --call-graph fp`)",
                "",
                "| Workload | Variant | Primary Diagnosis | DynaRec/Guest % | ART/JNI % | Kernel/Syscall % | Mesa/GPU % | Other % |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for br in bottlenecks:
            if br.error:
                lines.append(f"| `{br.workload}` | `{br.variant}` | error: {br.error} | — | — | — | — | — |")
                continue
            lines.append(
                f"| `{br.workload}` | `{br.variant}` | **{br.diagnosis}** | "
                f"{br.category_pct['translation']:.1f}% | "
                f"{br.category_pct['jni']:.1f}% | "
                f"{br.category_pct['syscall']:.1f}% | "
                f"{br.category_pct['gpu']:.1f}% | "
                f"{br.unclassified_pct:.1f}% |"
            )
        lines.append("")

        for br in bottlenecks:
            if br.top_entries:
                lines.append(f"### Top Hotspots: `{br.workload}` ({br.variant}) — {br.diagnosis}")
                lines.append("")
                lines.append("| Overhead | Samples | Category | DSO | Symbol |")
                lines.append("|---:|---:|---|---|---|")
                for e in br.top_entries[:5]:
                    lines.append(
                        f"| {e.overhead_pct:.2f}% | {e.samples} | `{e.category}` | `{e.dso}` | `{e.symbol}` |"
                    )
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def print_bottleneck_report(bottlenecks: list[BottleneckReport]) -> None:
    if not bottlenecks:
        return
    print("\n=== Prioritized Bottleneck Diagnostic Report ===")
    for br in bottlenecks:
        if br.error:
            print(f"- {br.workload} ({br.variant}): profiling failed ({br.error})")
            continue
        ranked = sorted(br.category_pct.items(), key=lambda kv: kv[1], reverse=True)
        breakdown = ", ".join(f"{k}={v:.1f}%" for k, v in ranked)
        print(
            f"- {br.workload} ({br.variant}): {br.diagnosis} "
            f"[{breakdown}, unclassified={br.unclassified_pct:.1f}%]"
        )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Headless ADB benchmark orchestrator and simpleperf bottleneck analyzer "
            "for Project Nandina (no screenrecord)."
        )
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Number of measurement trials per workload/variant (default: 5).",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=10.0,
        help="Warmup seconds before sampling each app trial (default: 10).",
    )
    parser.add_argument(
        "--sample",
        type=float,
        default=20.0,
        help="Sampling window in seconds per app trial (default: 20).",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("./artifacts/paper_bench"),
        help="Output directory for results_raw.csv, results_summary.md, and simpleperf reports.",
    )
    parser.add_argument(
        "--workloads",
        default="all",
        help="Comma-separated workloads: all,stress,ppsspp,mindustry,spd (default: all).",
    )
    parser.add_argument(
        "--rom-path",
        default=None,
        help="Guest ROM path for PPSSPP direct boot (e.g., /sdcard/Download/psp_test/cube.elf).",
    )
    parser.add_argument(
        "--ppsspp-backend",
        choices=("gles", "vulkan"),
        default="gles",
        help="PPSSPP graphics backend in ppsspp.ini (default: gles).",
    )
    parser.add_argument(
        "--stress-arm64-bin",
        default="/data/local/tmp/nandina_stress_arm64",
        help="Device path to arm64-v8a nandina_stress binary.",
    )
    parser.add_argument(
        "--stress-rv64-bin",
        default="/data/local/tmp/nandina_stress_riscv64",
        help="Device path to native riscv64 nandina_stress binary.",
    )
    parser.add_argument(
        "--no-simpleperf",
        action="store_true",
        help="Disable simpleperf profiling on the final trial.",
    )
    parser.add_argument(
        "--enforce-pcores",
        action="store_true",
        help="Run macos_host_guard with --pin-host and abort if vCPUs > P-cores, taskpolicy fails, or jitter exceeds --max-jitter.",
    )
    parser.add_argument(
        "--require-virgl",
        action="store_true",
        help="Fail fast in pre-flight if SurfaceFlinger reports llvmpipe or lacks hardware-backed virgl.",
    )
    parser.add_argument(
        "--max-jitter",
        type=float,
        default=2.0,
        help="Maximum allowed pre-flight host/guest jitter CV %% (default: 2.0).",
    )
    args = parser.parse_args(argv)
    if args.trials <= 0:
        parser.error("--trials must be a positive integer")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.sample <= 0:
        parser.error("--sample must be positive")
    if args.max_jitter < 0:
        parser.error("--max-jitter must be non-negative")
    return args


def resolve_workloads(spec: str) -> set[str]:
    valid = {"stress", "ppsspp", "mindustry", "spd"}
    items = {tok.strip().lower() for tok in spec.split(",") if tok.strip()}
    if not items or "all" in items:
        return set(valid)
    unknown = items - valid
    if unknown:
        print(f"Error: unknown workload(s): {', '.join(sorted(unknown))}", file=sys.stderr)
        sys.exit(2)
    return items


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    workloads = resolve_workloads(args.workloads)
    output_dir: pathlib.Path = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ensure_adb_ready()
    props = query_device_props(output_dir)

    host_report = macos_host_guard.run_preflight_guard(
        pin_host=args.enforce_pcores,
        require_virgl=args.require_virgl,
        enforce_pcores=args.enforce_pcores,
        max_jitter_pct=args.max_jitter,
        run_jitter=True,
        use_adb=True,
    )
    print(macos_host_guard.format_report_text(host_report))
    (output_dir / "host_guard.txt").write_text(
        macos_host_guard.format_report_text(host_report) + "\n",
        encoding="utf-8",
    )
    if not host_report.passed:
        print(
            "Error: pre-flight macos_host_guard failed; aborting before Trial 1.",
            file=sys.stderr,
        )
        return 1

    has_simpleperf = (not args.no_simpleperf) and guest_has_simpleperf()
    if not args.no_simpleperf and not has_simpleperf:
        print("[simpleperf] Not available on guest; skipping bottleneck profiling.")

    all_records: list[RawRecord] = []
    all_bottlenecks: list[BottleneckReport] = []

    if "stress" in workloads:
        recs, reps = run_stress_workload(
            arm64_bin=args.stress_arm64_bin,
            rv64_bin=args.stress_rv64_bin,
            trials=args.trials,
            has_simpleperf=has_simpleperf,
            output_dir=output_dir,
        )
        all_records.extend(recs)
        all_bottlenecks.extend(reps)

    if "ppsspp" in workloads:
        recs, reps = run_ppsspp_workload(
            rom_path=args.rom_path,
            backend=args.ppsspp_backend,
            trials=args.trials,
            warmup_s=args.warmup,
            sample_s=args.sample,
            has_simpleperf=has_simpleperf,
            output_dir=output_dir,
        )
        all_records.extend(recs)
        all_bottlenecks.extend(reps)

    if "mindustry" in workloads:
        recs, reps = run_gfxinfo_app_workload(
            workload_name="mindustry",
            package=MINDUSTRY_PACKAGE,
            trials=args.trials,
            warmup_s=args.warmup,
            sample_s=args.sample,
            has_simpleperf=has_simpleperf,
            output_dir=output_dir,
        )
        all_records.extend(recs)
        all_bottlenecks.extend(reps)

    if "spd" in workloads:
        recs, reps = run_gfxinfo_app_workload(
            workload_name="shattered_pixel_dungeon",
            package=SPD_PACKAGE,
            trials=args.trials,
            warmup_s=args.warmup,
            sample_s=args.sample,
            has_simpleperf=has_simpleperf,
            output_dir=output_dir,
        )
        all_records.extend(recs)
        all_bottlenecks.extend(reps)

    csv_path = output_dir / "results_raw.csv"
    md_path = output_dir / "results_summary.md"
    write_raw_csv(all_records, csv_path)
    md_text = render_summary_markdown(
        records=all_records,
        bottlenecks=all_bottlenecks,
        props=props,
        trials=args.trials,
        warmup_s=args.warmup,
        sample_s=args.sample,
        host_report=host_report,
    )
    md_path.write_text(md_text, encoding="utf-8")

    print(f"\n[output] Raw CSV:          {csv_path} ({len(all_records)} rows)")
    print(f"[output] Summary Markdown: {md_path}")
    print_bottleneck_report(all_bottlenecks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
