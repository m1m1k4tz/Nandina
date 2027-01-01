# Project Nandina — AOSP `riscv64` Integration Kit

This directory provides everything needed to integrate **Project Nandina (`libnandina.so`)** into an AOSP 16 or RISE `riscv64` Android tree (e.g., **Cuttlefish `aosp_cf_riscv64_phone`** or **SpacemiT K1 / Banana Pi F3 / Muse Book**) so unmodified `arm64-v8a` APKs, JNI libraries, and NDK proxies build and run cleanly on `TARGET_ARCH=riscv64`.

## Contents

| File | Purpose |
|---|---|
| `apply_aosp_riscv64_native_bridge.py` | Idempotent Python 3 patcher & validator for `frameworks/libs/native_bridge_support`. Mirrors host-side `x86_64` proxy stanzas to `riscv64` (stripping x86-only flags/asm while leaving guest-side `native_bridge` modules untouched), widens portable `#if defined(__x86_64__)` proxy trampoline guards to include `defined(__riscv) && (__riscv_xlen == 64)`, enables `--host_arch riscv64` in `gen_vulkan.py`, and validates 100% of `PRODUCT_PACKAGES` in `enable_arm64_to_riscv64.mk`. |
| `local_manifest_nandina.xml` | Ready-to-drop `.repo/local_manifests/nandina.xml` swapping `frameworks/libs/binary_translation` to `m1m1k4tz/Nandina`. |

---

## 3-Step AOSP `riscv64` Bring-Up (Cuttlefish / SpacemiT)

### Step 1 — Sync Project Nandina into AOSP

```bash
mkdir -p .repo/local_manifests
cp /path/to/Nandina/aosp_patches/local_manifest_nandina.xml .repo/local_manifests/nandina.xml
repo sync -j"$(nproc)" frameworks/libs/binary_translation frameworks/libs/native_bridge_support
```

### Step 2 — Patch & Validate `frameworks/libs/native_bridge_support`

First preview with `--dry-run` (writes only to `/tmp/nbs_check`, never touches your checkout), then apply in-place:

```bash
# Dry-run + full Soong & PRODUCT_PACKAGES verification
python3 frameworks/libs/binary_translation/aosp_patches/apply_aosp_riscv64_native_bridge.py \
  --nbs-dir frameworks/libs/native_bridge_support \
  --work-dir /tmp/nbs_check \
  --dry-run

# Apply in-place (idempotent)
python3 frameworks/libs/binary_translation/aosp_patches/apply_aosp_riscv64_native_bridge.py \
  --nbs-dir frameworks/libs/native_bridge_support \
  --apply

# Re-verify zero pending changes and zero dangling modules
python3 frameworks/libs/binary_translation/aosp_patches/apply_aosp_riscv64_native_bridge.py \
  --nbs-dir frameworks/libs/native_bridge_support \
  --check
```

### Step 3 — Wire Product Board Config & Build

In your `riscv64` product `BoardConfig.mk` (e.g., `device/google/cuttlefish/shared/riscv64/BoardConfig.mk` or your SpacemiT K1 device tree):

```makefile
TARGET_ARCH := riscv64
TARGET_ARCH_VARIANT := riscv64
TARGET_CPU_ABI := riscv64

TARGET_NATIVE_BRIDGE_ARCH := arm64
TARGET_NATIVE_BRIDGE_ARCH_VARIANT := armv8-a
TARGET_NATIVE_BRIDGE_CPU_VARIANT := generic
TARGET_NATIVE_BRIDGE_ABI := arm64-v8a
```

In your product makefile (`device.mk` or `aosp_cf_riscv64_phone.mk`):

```makefile
$(call inherit-product, frameworks/libs/binary_translation/enable_arm64_to_riscv64.mk)
```

Build the NativeBridge stack (or a full system image):

```bash
source build/envsetup.sh
lunch aosp_cf_riscv64_phone-trunk_staging-userdebug
m berberis_all
# Or build the core NativeBridge + runner targets directly:
m libnandina nandina_program_runner_arm64
```

### Runtime Verification on Device / Cuttlefish

Once booted, confirm ART loaded `libnandina.so` and `binfmt_misc` registered ARM64 executables:

```bash
adb shell getprop ro.dalvik.vm.native.bridge     # -> libnandina.so
adb shell getprop ro.dalvik.vm.isa.arm64         # -> riscv64
adb shell ls -l /system/lib64/libnandina.so /system/lib64/arm64/libnative_bridge_vdso.so
adb shell cat /proc/sys/fs/binfmt_misc/arm64_dyn
```

---

## Dependency Boundary Audited by `apply_aosp_riscv64_native_bridge.py`

The validator verifies every cross-repo module boundary between `Nandina` (`frameworks/libs/binary_translation`) and `frameworks/libs/native_bridge_support`:

1. **Headers & Accessor**: `native_bridge_guest_state_headers`, `libnative_bridge_support_accessor_headers`, `native_bridge_guest_linker_headers`, `libnative_bridge_proxy_libEGL_headers`.
2. **22 Host NDK Proxy Libraries**: `native_bridge_proxy_libc_defaults`, `native_bridge_proxy_libm_defaults`, `gen_vulkan` (`--guest_arch arm64 --host_arch riscv64`), and all 20 `native_bridge_proxy_lib*_files` filegroups (`libEGL`, `libGLESv1_CM`, `libGLESv2`, `libGLESv3`, `libOpenMAXAL`, `libOpenSLES`, `libaaudio`, `libamidi`, `libandroid`, `libandroid_runtime`, `libbinder_ndk`, `libcamera2ndk`, `libjnigraphics`, `libmediandk`, `libnativehelper`, `libnativewindow`, `libneuralnetworks`, `libvulkan`, `libwebviewchromium_plat_support`).
3. **Guest Runtime & Stubs**: `native_bridge_stub_library_defaults`, `libnative_bridge_vdso`, `native_bridge_guest_app_process`, `native_bridge_guest_linker`, and all 20 `libnative_bridge_guest_*` stub libraries listed in `native_bridge_support.mk`.
4. **Linker & Init**: `prebuilt/system/etc/ld.config.arm64.txt` (`/system/${LIB}/arm64` namespaces) and `prebuilt/system/etc/init/berberis.rc` (`ro.dalvik.vm.isa.arm64=riscv64`).
5. **RV64 Guardrails**: Confirms zero `heavy_optimizer`, `backend`, or `-mcx16` leakage into any `riscv64` stanza or `libnandina`.
