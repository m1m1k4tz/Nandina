SHELL := /bin/bash

TRIALS     ?= 5
WARMUP     ?= 10
SAMPLE     ?= 20
DURATION   ?= 30
PKG        ?= io.anuke.mindustry
ROM        ?= /sdcard/Download/psp_test/cube.elf
BACKEND    ?= gles
MAX_JITTER ?= 2.0
OUT_DIR    ?= artifacts/bench_$(shell date +%Y%m%d_%H%M%S)

REPO_ROOT  ?= $(abspath ../..)
DOCKER_CTR ?= nandina-rv64-dev

.PHONY: help check-env preflight fetch setup hotspots stress demo-ppsspp demo-game bench clean distclean

help:
	@echo "Nandina Benchmarking & Showcase Suite"
	@echo ""
	@echo "Targets:"
	@echo "  make check-env     Verify macOS tools (adb, zipalign, apksigner, python3, cmake, ANDROID_NDK_HOME) and ADB target"
	@echo "  make preflight     Pin hypervisor to Apple Silicon P-cores, check jitter <= $(MAX_JITTER)%, and inspect guest GPU"
	@echo "  make fetch         Download official Mindustry, Shattered Pixel Dungeon, PPSSPP APKs & PSP ROM (no SDK tools needed)"
	@echo "  make setup         Download, repackage (arm64-v8a-only), install APKs, and push PSP benchmark ROM"
	@echo "  make hotspots      Run 8-kernel CLI hotspot suite (ARM64 via Nandina vs. native RV64) in QEMU"
	@echo "  make stress        Build and run arm64-v8a (translated) + riscv64 (native) nandina_stress binaries"
	@echo "  make demo-ppsspp   Capture PPSSPP direct-boot video + logcat + simpleperf ($(DURATION)s)"
	@echo "  make demo-game     Capture $(PKG) video + logcat + simpleperf ($(DURATION)s)"
	@echo "  make bench         Run preflight + headless multi-trial benchmark (results_raw.csv + results_summary.md)"
	@echo "  make clean         Remove temporary stress build outputs (preserves cached APKs/ROMs)"
	@echo "  make distclean     Remove temporary build outputs AND artifacts/"
	@echo ""
	@echo "Overridable variables:"
	@echo "  TRIALS=$(TRIALS)  WARMUP=$(WARMUP)  SAMPLE=$(SAMPLE)  DURATION=$(DURATION)"
	@echo "  PKG=$(PKG)  BACKEND=$(BACKEND)  MAX_JITTER=$(MAX_JITTER)"
	@echo "  ROM=$(ROM)"
	@echo "  ANDROID_NDK_HOME=$(or $(ANDROID_NDK_HOME),<unset>)"

check-env:
	@missing=0; \
	for tool in adb zipalign apksigner python3 cmake; do \
		if command -v "$$tool" >/dev/null 2>&1; then \
			echo "[OK] $$tool -> $$(command -v $$tool)"; \
		else \
			echo "[MISSING] $$tool not found on PATH"; \
			missing=1; \
		fi; \
	done; \
	ndk="$${ANDROID_NDK_HOME:-$${ANDROID_NDK_ROOT:-$${NDK_HOME:-}}}"; \
	if [ -z "$$ndk" ] && [ -d "$$HOME/Library/Android/sdk/ndk" ]; then \
		latest=$$(ls -1 "$$HOME/Library/Android/sdk/ndk" 2>/dev/null | sort -V | tail -n 1); \
		if [ -n "$$latest" ]; then ndk="$$HOME/Library/Android/sdk/ndk/$$latest"; fi; \
	fi; \
	if [ -n "$$ndk" ] && [ -f "$$ndk/build/cmake/android.toolchain.cmake" ]; then \
		echo "[OK] ANDROID_NDK_HOME -> $$ndk"; \
	else \
		echo "[MISSING] ANDROID_NDK_HOME (r26+) not found"; \
		missing=1; \
	fi; \
	if command -v adb >/dev/null 2>&1; then \
		if adb get-state >/dev/null 2>&1; then \
			echo "[OK] Active ADB device detected"; \
		else \
			echo "[MISSING] No active ADB device detected (check 'adb devices')"; \
			missing=1; \
		fi; \
	fi; \
	exit $$missing

preflight:
	python3 scripts/macos_host_guard.py --pin-host --max-jitter $(MAX_JITTER)
	./scripts/check_guest_gpu.sh

fetch:
	./scripts/prepare_showcase_apks.sh --download-only

setup:
	./scripts/prepare_showcase_apks.sh --install

hotspots:
	docker exec -w "$(REPO_ROOT)" "$(DOCKER_CTR)" bash -lc '\
		echo "=== Native RV64 (VLEN=128) ==="; \
		qemu-riscv64-static -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=128,zba=true,zbb=true,zicond=true,zfa=true,zvbb=true ./build-riscv64/bench_hotspots_riscv64 --checksum; \
		echo "=== ARM64 via Nandina (VLEN=128) ==="; \
		qemu-riscv64-static -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=128,zba=true,zbb=true,zicond=true,zfa=true,zvbb=true ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/bench_hotspots_arm64 --checksum; \
		echo "=== ARM64 via Nandina (VLEN=256) ==="; \
		qemu-riscv64-static -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=256,zba=true,zbb=true,zicond=true,zfa=true,zvbb=true ./build-riscv64/nandina_program_runner_arm64 ./build-riscv64/bench_hotspots_arm64 --checksum'

stress:
	./stress/build_and_run.sh

demo-ppsspp:
	python3 scripts/nandina_demo_runner.py \
		--package org.ppsspp.ppsspp \
		--rom-path "$(ROM)" \
		--ppsspp-backend "$(BACKEND)" \
		--duration "$(DURATION)" \
		--output-dir "artifacts/demo_ppsspp"

demo-game:
	python3 scripts/nandina_demo_runner.py \
		--package "$(PKG)" \
		--duration "$(DURATION)" \
		--output-dir "artifacts/demo_$(PKG)"

bench: preflight
	python3 scripts/nandina_paper_bench.py \
		--enforce-pcores \
		--require-virgl \
		--max-jitter "$(MAX_JITTER)" \
		--trials "$(TRIALS)" \
		--warmup "$(WARMUP)" \
		--sample "$(SAMPLE)" \
		--rom-path "$(ROM)" \
		--ppsspp-backend "$(BACKEND)" \
		--output-dir "$(OUT_DIR)"

clean:
	rm -rf stress/build stress/build-arm64-v8a stress/build-riscv64

distclean: clean
	rm -rf artifacts/*
	@touch artifacts/.gitignore
