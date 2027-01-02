#!/usr/bin/env python3
"""Automate showcase video capture and NativeBridge profiling over ADB on macOS."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

DEVICE_VIDEO_PATH = "/sdcard/nandina_demo.mp4"
DEVICE_PERF_DATA_PATH = "/data/local/tmp/perf.data"
DEVICE_PPSSPP_INI_PATH = "/sdcard/PSP/SYSTEM/ppsspp.ini"
PPSSPP_PACKAGE = "org.ppsspp.ppsspp"
PPSSPP_ACTIVITY = "org.ppsspp.ppsspp/.PpssppActivity"

PROPS_TO_QUERY = (
    "ro.product.cpu.abilist",
    "ro.dalvik.vm.native.bridge",
    "persist.sys.nativebridge",
)

LOGCAT_FILTER_RE = re.compile(
    r"nativebridge|houdini|box64|nandina|berberis|sigsegv|avc:\s*denied|"
    r"fatal\s+signal|tombstone|choreographer.*skipped\s+\d+\s+frames|"
    r"frame\s*drop|dropped\s+\d+\s+frames",
    re.IGNORECASE,
)

SKIPPED_FRAMES_RE = re.compile(r"skipped\s+(\d+)\s+frames", re.IGNORECASE)
AVCDENIAL_RE = re.compile(r"avc:\s*denied", re.IGNORECASE)
TRANSLATION_ERROR_RE = re.compile(
    r"sigsegv|fatal\s+signal|tombstone|"
    r"(?:nativebridge|houdini|box64|nandina|berberis).*(?:error|fail|abort|crash|exception|unimplemented|not\s+found)",
    re.IGNORECASE,
)
FRAME_DROP_RE = re.compile(
    r"skipped\s+\d+\s+frames|frame\s*drop|dropped\s+\d+\s+frames",
    re.IGNORECASE,
)


def adb_base_cmd() -> list[str]:
    cmd = ["adb"]
    serial = os.environ.get("ANDROID_SERIAL", "").strip()
    if serial:
        cmd.extend(["-s", serial])
    return cmd


def run_adb(
    args: list[str],
    *,
    check: bool = True,
    capture_output: bool = True,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess[str]:
    cmd = adb_base_cmd() + args
    return subprocess.run(
        cmd,
        check=check,
        capture_output=capture_output,
        text=True,
        errors="replace",
        timeout=timeout,
    )


def ensure_adb_ready() -> None:
    if shutil.which("adb") is None:
        print("Error: 'adb' not found on PATH. Install Android platform-tools.", file=sys.stderr)
        sys.exit(1)

    res = run_adb(["devices"], check=False)
    if res.returncode != 0:
        print(f"Error: 'adb devices' failed: {res.stderr.strip()}", file=sys.stderr)
        sys.exit(1)

    active_devices = [
        line.split()[0]
        for line in res.stdout.splitlines()[1:]
        if line.strip() and line.split()[-1] == "device"
    ]
    if not active_devices:
        print("Error: No active ADB device detected. Check 'adb devices'.", file=sys.stderr)
        sys.exit(1)

    target = os.environ.get("ANDROID_SERIAL", "").strip()
    if target and target not in active_devices:
        print(
            f"Error: ANDROID_SERIAL={target!r} is not in active devices: {', '.join(active_devices)}",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[adb] Connected target: {target or active_devices[0]}")


def query_device_props(output_dir: pathlib.Path) -> dict[str, str]:
    props: dict[str, str] = {}
    lines: list[str] = []
    print("[props] Querying device properties:")
    for prop in PROPS_TO_QUERY:
        res = run_adb(["shell", "getprop", prop], check=False)
        value = res.stdout.strip() if res.returncode == 0 else "<error>"
        props[prop] = value
        line = f"{prop}={value or '<unset>'}"
        lines.append(line)
        print(f"  {line}")

    (output_dir / "device_props.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return props


def build_ppsspp_ini(backend: str) -> str:
    graphics_backend = 0 if backend == "gles" else 3
    return "\n".join(
        [
            "[General]",
            "FirstRun = False",
            "",
            "[CPU]",
            "Jit = True",
            "",
            "[Graphics]",
            f"GraphicsBackend = {graphics_backend}",
            "ShowFPSCounter = 3",
            "",
        ]
    )


def push_ppsspp_config(backend: str) -> None:
    ini_contents = build_ppsspp_ini(backend)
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

    backend_id = 0 if backend == "gles" else 3
    print(
        f"[ppsspp] Pushed {DEVICE_PPSSPP_INI_PATH} "
        f"(ShowFPSCounter=3, Jit=True, GraphicsBackend={backend_id} [{backend}])"
    )


def start_logcat_capture(
    log_path: pathlib.Path,
) -> tuple[subprocess.Popen[str], threading.Thread, threading.Event]:
    run_adb(["logcat", "-c"], check=False)
    proc = subprocess.Popen(
        adb_base_cmd() + ["logcat", "-v", "threadtime"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    stop_event = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        with log_path.open("w", encoding="utf-8") as log_file:
            for line in proc.stdout:
                if LOGCAT_FILTER_RE.search(line):
                    log_file.write(line)
                    log_file.flush()
                if stop_event.is_set() and proc.poll() is not None:
                    break

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    print(f"[logcat] Cleared buffer and streaming filtered logs -> {log_path}")
    return proc, thread, stop_event


def stop_logcat_capture(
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


def launch_app(package: str, rom_path: Optional[str]) -> None:
    if package == PPSSPP_PACKAGE and rom_path:
        uri = rom_path if rom_path.startswith("file://") else f"file://{rom_path}"
        cmd = [
            "shell",
            "am",
            "start",
            "-n",
            PPSSPP_ACTIVITY,
            "-a",
            "android.intent.action.VIEW",
            "-d",
            uri,
        ]
        print(f"[launch] Starting PPSSPP directly with ROM: {uri}")
        res = run_adb(cmd, check=False)
    else:
        cmd = [
            "shell",
            "monkey",
            "-p",
            package,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        ]
        print(f"[launch] Starting {package} via monkey launcher intent")
        res = run_adb(cmd, check=False)

    if res.returncode != 0:
        print(
            f"[launch] Warning: launch returned {res.returncode}: "
            f"{(res.stderr or res.stdout).strip()}",
            file=sys.stderr,
        )


def wait_for_pid(package: str, timeout_s: int = 10) -> Optional[int]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = run_adb(["shell", "pidof", package], check=False)
        if res.returncode == 0 and res.stdout.strip():
            first_token = res.stdout.strip().split()[0]
            if first_token.isdigit():
                return int(first_token)
        time.sleep(0.5)
    return None


def guest_has_simpleperf() -> bool:
    res = run_adb(["shell", "command", "-v", "simpleperf"], check=False)
    return res.returncode == 0 and bool(res.stdout.strip())


def run_capture_and_profile(
    duration: int,
    app_pid: Optional[int],
    simpleperf_available: bool,
    output_dir: pathlib.Path,
) -> tuple[bool, Optional[pathlib.Path]]:
    run_adb(["shell", "rm", "-f", DEVICE_VIDEO_PATH], check=False)

    screenrecord_cmd = adb_base_cmd() + [
        "shell",
        "screenrecord",
        "--bit-rate",
        "8000000",
        "--time-limit",
        str(duration),
        DEVICE_VIDEO_PATH,
    ]
    print(
        f"[record] Starting screenrecord ({duration}s, 8 Mbps) -> {DEVICE_VIDEO_PATH}"
    )
    sr_proc = subprocess.Popen(
        screenrecord_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )

    sp_proc: Optional[subprocess.Popen[str]] = None
    if simpleperf_available and app_pid is not None:
        run_adb(["shell", "rm", "-f", DEVICE_PERF_DATA_PATH], check=False)
        simpleperf_cmd = adb_base_cmd() + [
            "shell",
            "simpleperf",
            "record",
            "-p",
            str(app_pid),
            "--duration",
            str(duration),
            "-o",
            DEVICE_PERF_DATA_PATH,
        ]
        print(
            f"[simpleperf] Recording PID {app_pid} ({duration}s) -> {DEVICE_PERF_DATA_PATH}"
        )
        sp_proc = subprocess.Popen(
            simpleperf_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
    elif not simpleperf_available:
        print("[simpleperf] Not available on guest; skipping profiling.")
    else:
        print("[simpleperf] Could not resolve app PID; skipping profiling.")

    wait_timeout = duration + 30
    sr_out, sr_err = sr_proc.communicate(timeout=wait_timeout)
    video_ok = sr_proc.returncode == 0
    if not video_ok:
        print(
            f"[record] Warning: screenrecord exited with {sr_proc.returncode}: "
            f"{(sr_err or sr_out).strip()}",
            file=sys.stderr,
        )

    perf_report_path: Optional[pathlib.Path] = None
    if sp_proc is not None:
        sp_out, sp_err = sp_proc.communicate(timeout=wait_timeout)
        if sp_proc.returncode == 0:
            report_res = run_adb(
                [
                    "shell",
                    f"simpleperf report -i {DEVICE_PERF_DATA_PATH} "
                    "--sort dso,symbol -n | head -n 40",
                ],
                check=False,
                timeout=30,
            )
            perf_report_path = output_dir / "simpleperf_report.txt"
            if report_res.returncode == 0:
                perf_report_path.write_text(report_res.stdout, encoding="utf-8")
                print(f"[simpleperf] Saved hotspot summary -> {perf_report_path}")
            else:
                msg = (report_res.stderr or report_res.stdout).strip()
                perf_report_path.write_text(
                    f"simpleperf report failed (exit {report_res.returncode}):\n{msg}\n",
                    encoding="utf-8",
                )
                print(
                    f"[simpleperf] Warning: report failed ({report_res.returncode}): {msg}",
                    file=sys.stderr,
                )
        else:
            print(
                f"[simpleperf] Warning: record exited with {sp_proc.returncode}: "
                f"{(sp_err or sp_out).strip()}",
                file=sys.stderr,
            )

    # Allow screenrecord to finalize the MP4 container before pulling.
    time.sleep(1.0)
    return video_ok, perf_report_path


def pull_video(output_dir: pathlib.Path) -> Optional[pathlib.Path]:
    local_video = output_dir / "nandina_demo.mp4"
    res = run_adb(["pull", DEVICE_VIDEO_PATH, str(local_video)], check=False)
    if res.returncode == 0 and local_video.exists():
        size_mb = local_video.stat().st_size / (1024 * 1024)
        print(f"[pull] Saved video -> {local_video} ({size_mb:.2f} MiB)")
        return local_video
    print(
        f"[pull] Warning: failed to pull {DEVICE_VIDEO_PATH}: "
        f"{(res.stderr or res.stdout).strip()}",
        file=sys.stderr,
    )
    return None


def analyze_logcat(log_path: pathlib.Path) -> dict[str, int]:
    stats = {
        "total_filtered_lines": 0,
        "frame_drop_events": 0,
        "skipped_frames_total": 0,
        "skipped_frames_max": 0,
        "translation_errors": 0,
        "sigsegv_count": 0,
        "selinux_denials": 0,
    }
    if not log_path.exists():
        return stats

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            stats["total_filtered_lines"] += 1
            if FRAME_DROP_RE.search(line):
                stats["frame_drop_events"] += 1
                m = SKIPPED_FRAMES_RE.search(line)
                if m:
                    skipped = int(m.group(1))
                    stats["skipped_frames_total"] += skipped
                    if skipped > stats["skipped_frames_max"]:
                        stats["skipped_frames_max"] = skipped
            if "SIGSEGV" in line.upper():
                stats["sigsegv_count"] += 1
            if TRANSLATION_ERROR_RE.search(line):
                stats["translation_errors"] += 1
            if AVCDENIAL_RE.search(line):
                stats["selinux_denials"] += 1

    return stats


def print_summary(
    package: str,
    duration: int,
    props: dict[str, str],
    video_path: Optional[pathlib.Path],
    log_path: pathlib.Path,
    perf_report_path: Optional[pathlib.Path],
    stats: dict[str, int],
) -> None:
    print("\n=== Nandina Demo Runner Summary ===")
    print(f"Package:              {package}")
    print(f"Duration:             {duration}s")
    for prop, val in props.items():
        print(f"Prop {prop}: {val or '<unset>'}")
    print(f"Video:                {video_path if video_path else '<not captured>'}")
    print(f"Filtered Logcat:      {log_path} ({stats['total_filtered_lines']} lines)")
    print(
        f"Simpleperf Report:    "
        f"{perf_report_path if perf_report_path else '<skipped/unavailable>'}"
    )
    print(
        f"Frame Drops:          {stats['frame_drop_events']} event(s)"
        + (
            f" (skipped total={stats['skipped_frames_total']}, max={stats['skipped_frames_max']})"
            if stats["skipped_frames_total"]
            else ""
        )
    )
    print(
        f"Translation Errors:   {stats['translation_errors']} line(s) "
        f"(SIGSEGV={stats['sigsegv_count']})"
    )
    print(f"SELinux Denials:      {stats['selinux_denials']} avc: denied line(s)")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capture showcase video and NativeBridge/simpleperf profiling over ADB."
        )
    )
    parser.add_argument(
        "--package",
        required=True,
        help="Target Android package name (e.g., io.anuke.mindustry, org.ppsspp.ppsspp).",
    )
    parser.add_argument(
        "--duration",
        type=int,
        default=30,
        help="Capture and profiling duration in seconds (default: 30).",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=pathlib.Path("./artifacts/demo_capture"),
        help="Local output directory for video, logcat, and simpleperf report.",
    )
    parser.add_argument(
        "--rom-path",
        default=None,
        help="Optional guest ROM path for PPSSPP direct boot (e.g., /sdcard/Download/psp_test/cube.elf).",
    )
    parser.add_argument(
        "--ppsspp-backend",
        choices=("gles", "vulkan"),
        default="gles",
        help="PPSSPP graphics backend when generating ppsspp.ini (default: gles).",
    )
    args = parser.parse_args(argv)
    if args.duration <= 0:
        parser.error("--duration must be a positive integer")
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    output_dir: pathlib.Path = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "logcat_filtered.log"

    ensure_adb_ready()
    props = query_device_props(output_dir)

    if args.package == PPSSPP_PACKAGE:
        push_ppsspp_config(args.ppsspp_backend)

    logcat_proc, logcat_thread, logcat_stop = start_logcat_capture(log_path)
    video_path: Optional[pathlib.Path] = None
    perf_report_path: Optional[pathlib.Path] = None
    try:
        launch_app(args.package, args.rom_path)
        app_pid = wait_for_pid(args.package, timeout_s=10)
        if app_pid is not None:
            print(f"[app] Resolved PID for {args.package}: {app_pid}")
        else:
            print(f"[app] Warning: PID for {args.package} not found within 10s.")

        has_simpleperf = guest_has_simpleperf()
        video_ok, perf_report_path = run_capture_and_profile(
            duration=args.duration,
            app_pid=app_pid,
            simpleperf_available=has_simpleperf,
            output_dir=output_dir,
        )
        if video_ok:
            video_path = pull_video(output_dir)
    except KeyboardInterrupt:
        print("\n[interrupt] Stopping capture early...", file=sys.stderr)
    finally:
        stop_logcat_capture(logcat_proc, logcat_thread, logcat_stop)

    stats = analyze_logcat(log_path)
    print_summary(
        package=args.package,
        duration=args.duration,
        props=props,
        video_path=video_path,
        log_path=log_path,
        perf_report_path=perf_report_path,
        stats=stats,
    )
    return 0 if video_path is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
