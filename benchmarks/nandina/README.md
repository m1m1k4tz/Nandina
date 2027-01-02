# Nandina Benchmarking, Showcase & Host Validation Suite

Self-contained macOS workflow for validating, capturing, and benchmarking Project Nandina (`arm64-v8a` → `riscv64` Android NativeBridge) over ADB.

## Directory Layout

```text
benchmarks/nandina/
├── Makefile
├── README.md
├── scripts/
│   ├── prepare_showcase_apks.sh      # APK + PSP ROM downloader & arm64-v8a repackager
│   ├── nandina_demo_runner.py        # Video capture + logcat + simpleperf demo runner
│   ├── check_guest_gpu.sh            # SurfaceFlinger / virgl / gfxinfo diagnostics
│   ├── macos_host_guard.py           # Apple Silicon P-core QoS pinning & jitter gate
│   └── nandina_paper_bench.py        # Multi-trial headless benchmark & bottleneck classifier
├── stress/
│   ├── CMakeLists.txt                # Dual-target build (arm64-v8a + native riscv64)
│   ├── nandina_stress.cpp            # W^X memfd JIT, SIGSEGV, futex, and NEON/RVV tests
│   └── build_and_run.sh              # NDK + riscv64 cross-compile & ADB execution wrapper
└── artifacts/                        # Git-ignored output directory for APKs, ROMs, CSVs, MP4s
    └── .gitignore
```

## End-to-End Quickstart (macOS)

From `benchmarks/nandina/`:

```bash
make check-env && make setup && make preflight && make bench
```

This verifies required host tools and an active ADB target, downloads and repackages `arm64-v8a`-only APKs plus a legal PSP test binary, enforces Apple Silicon P-core scheduling / `virgl` GPU checks / jitter calibration, and executes the headless multi-trial benchmark suite producing:
- `artifacts/bench_<timestamp>/results_raw.csv` — raw per-trial metrics
- `artifacts/bench_<timestamp>/results_summary.md` — median, min, max, IQR tables, overhead/speedup ratios, host environment metadata, and bottleneck diagnostics
- `artifacts/bench_<timestamp>/host_guard.txt` — full pre-flight host guard report

## Overridable Variables

Pass overrides directly to `make`:

```bash
make bench \
  ANDROID_NDK_HOME="$HOME/Library/Android/sdk/ndk/26.3.11579264" \
  TRIALS=5 \
  WARMUP=10 \
  SAMPLE=20 \
  MAX_JITTER=2.0 \
  ROM="/sdcard/Download/psp_test/cube.elf" \
  BACKEND=gles

make demo-game PKG=com.shatteredpixel.shatteredpixeldungeon DURATION=45
make demo-ppsspp ROM=/sdcard/Download/psp_test/cube.elf DURATION=30
```

| Variable | Default | Description |
|---|---|---|
| `TRIALS` | `5` | Measurement trials per workload/variant in `make bench`. |
| `WARMUP` | `10` | Warmup seconds before sampling each app trial. |
| `SAMPLE` | `20` | Sampling duration in seconds per app trial. |
| `DURATION` | `30` | `screenrecord` / `simpleperf` duration for `demo-ppsspp` and `demo-game`. |
| `PKG` | `io.anuke.mindustry` | Android package name for `make demo-game`. |
| `ROM` | `/sdcard/Download/psp_test/cube.elf` | Guest ROM path for direct-boot PPSSPP runs. |
| `BACKEND` | `gles` | PPSSPP graphics backend (`gles` or `vulkan`). |
| `MAX_JITTER` | `2.0` | Maximum allowed pre-flight host/guest jitter `CV %`. |
| `ANDROID_NDK_HOME` | auto-detected | Path to Android NDK (r26+) for `make stress` and `make check-env`. |

## Interpreting the Bottleneck Classifier

On the final trial of each workload, `nandina_paper_bench.py` runs `simpleperf record --call-graph fp` and classifies top CPU hotspots into four buckets:

| Diagnosis | Bucket | Typical Hotspots | What It Means |
|---|---|---|---|
| **CPU-translation-bound** | Guest/Nandina DynaRec & dispatcher | `libnandina.so`, `translation_cache`, `[JIT]`, `ppsspp` | Guest execution or translation/dispatch overhead dominates CPU time. |
| **JNI-bound** | ART / JNI boundary & NativeBridge thunking | `libart.so`, `nativebridge`, `libberberis_proxy_*` | Frequent Java ↔ native transitions or proxy marshalling dominate. |
| **syscall-bound** | Guest Linux kernel / `futex` / `mmap` | `[kernel.kallsyms]`, `futex`, `do_page_fault`, `mprotect` | Heavy lock contention, page-fault SMC traps, or memory mapping syscalls. |
| **GPU-rasterization-bound** | Userspace Mesa / `virgl` / `llvmpipe` | `mesa`, `virgl`, `llvmpipe`, `renderengine`, `libhwui` | Software rendering (`llvmpipe`) or compositor/graphics driver saturation. |

## Maintenance

- `make clean`: removes temporary CMake build directories under `stress/` while preserving cached APKs/ROMs in `artifacts/`.
- `make distclean`: removes both temporary build directories and generated files inside `artifacts/`.
