#!/usr/bin/env python3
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

"""Project Nandina — AOSP frameworks/libs/native_bridge_support RV64 Host Patcher.

Idempotently patches an AOSP `frameworks/libs/native_bridge_support` checkout so
all 22 ARM64-guest NDK proxy libraries (`libvulkan`, `libEGL`, `libGLES*`,
`libc`, `libm`, `libandroid`, `libbinder_ndk`, etc.), headers, and `gen_vulkan`
build cleanly on `TARGET_ARCH=riscv64` with `TARGET_NATIVE_BRIDGE_ARCH=arm64`,
without regressing existing `x86_64` host rules.

Modes:
  --check      Inspect `--nbs-dir` without modifying it; exits non-zero if any
               RV64 host patch is missing or validation fails.
  --apply      Apply RV64 host patches in-place to `--nbs-dir` and run full
               Soong + `enable_arm64_to_riscv64.mk` package validation.
  --dry-run    Copy `--nbs-dir` into a temp/work directory (never mutating the
               source tree), apply patches, verify idempotency on a second pass,
               and run full cross-repo Soong + `PRODUCT_PACKAGES` validation.
  --self-test  Generate a synthetic AOSP `native_bridge_support` fixture in a
               work directory and run full `--dry-run` + idempotency + real
               Nandina cross-validation (used when `refs/native_bridge_support`
               is absent from a minimal checkout).
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NANDINA_REGION_START = "// region nandina"
NANDINA_REGION_END = "// endregion"

# x86-specific compiler flags that must never be copied into riscv64 stanzas.
X86_ONLY_FLAG_PREFIXES = (
    "-mcx16",
    "-msse",
    "-mavx",
    "-mno-avx",
    "-mno-sse",
    "-m64",
    "-m32",
    "-mpclmul",
    "-maes",
    "-mfma",
    "-mbmi",
    "-mpopcnt",
)

# Tokens inside a `#if defined(__x86_64__)` C/C++ block indicating x86-only
# inline assembly or hardware intrinsics that should NOT be auto-widened.
X86_ONLY_BODY_MARKERS = (
    "__asm__",
    "asm volatile",
    "asm(",
    "stmxcsr",
    "ldmxcsr",
    "REG_RIP",
    "REG_RSP",
    "REG_RAX",
    "xmmintrin.h",
    "emmintrin.h",
    "immintrin.h",
    "x86intrin.h",
    "__m128",
    "__m256",
)

# Standard AOSP platform libraries referenced via NATIVE_BRIDGE_ORIG_GUEST_LIBS
# in upstream `native_bridge_support.mk` (defined outside binary_translation and
# native_bridge_support, e.g., bionic/, external/, system/).
AOSP_PLATFORM_GUEST_LIBS: Set[str] = {
    "libandroidicu",
    "libbase",
    "libc",
    "libc++",
    "libclcore.bc",
    "libcompiler_rt",
    "libcrypto",
    "libcutils",
    "libdl",
    "libdl_android",
    "libicu",
    "libicui18n",
    "libicuuc",
    "liblog",
    "libm",
    "libsqlite",
    "libssl",
    "libstdc++",
    "libsync",
    "libutils",
    "libvndksupport",
    "libz",
}

# Standard AOSP external host libraries referenced by Nandina Android.bp files.
AOSP_EXTERNAL_HOST_MODULES: Set[str] = {
    "hwvulkan_headers",
    "jni_headers",
    "libEGL",
    "libGLESv1_CM",
    "libGLESv2",
    "libGLESv3",
    "libOpenMAXAL",
    "libOpenSLES",
    "libaaudio",
    "libamidi",
    "libandroid",
    "libandroid_runtime",
    "libbase",
    "libbinder_ndk",
    "libcamera2ndk",
    "libdl_android",
    "libgmock",
    "libjnigraphics",
    "liblog",
    "libmediandk",
    "libnativehelper",
    "libnativewindow",
    "libneuralnetworks",
    "libvulkan",
    "libwebviewchromium_plat_support",
    "libz",
    "libziparchive",
    "vulkan_headers",
    "vulkan_headers_registry",
}

# Every module that Nandina expects `frameworks/libs/native_bridge_support` to
# provide for an `arm64_to_riscv64` AOSP build.
REQUIRED_NBS_MODULES: Set[str] = {
    "gen_vulkan",
    "libnative_bridge_guest_libEGL",
    "libnative_bridge_guest_libGLESv1_CM",
    "libnative_bridge_guest_libGLESv2",
    "libnative_bridge_guest_libGLESv3",
    "libnative_bridge_guest_libOpenMAXAL",
    "libnative_bridge_guest_libOpenSLES",
    "libnative_bridge_guest_libaaudio",
    "libnative_bridge_guest_libamidi",
    "libnative_bridge_guest_libandroid",
    "libnative_bridge_guest_libandroid_runtime",
    "libnative_bridge_guest_libbinder_ndk",
    "libnative_bridge_guest_libc",
    "libnative_bridge_guest_libcamera2ndk",
    "libnative_bridge_guest_libjnigraphics",
    "libnative_bridge_guest_libmediandk",
    "libnative_bridge_guest_libnativehelper",
    "libnative_bridge_guest_libnativewindow",
    "libnative_bridge_guest_libneuralnetworks",
    "libnative_bridge_guest_libvulkan",
    "libnative_bridge_guest_libwebviewchromium_plat_support",
    "libnative_bridge_proxy_libEGL_headers",
    "libnative_bridge_support_accessor_headers",
    "libnative_bridge_vdso",
    "native_bridge_guest_app_process",
    "native_bridge_guest_linker",
    "native_bridge_guest_linker_headers",
    "native_bridge_guest_state_headers",
    "native_bridge_proxy_libEGL_files",
    "native_bridge_proxy_libGLESv1_CM_files",
    "native_bridge_proxy_libGLESv2_files",
    "native_bridge_proxy_libGLESv3_files",
    "native_bridge_proxy_libOpenMAXAL_files",
    "native_bridge_proxy_libOpenSLES_files",
    "native_bridge_proxy_libaaudio_files",
    "native_bridge_proxy_libamidi_files",
    "native_bridge_proxy_libandroid_files",
    "native_bridge_proxy_libandroid_runtime_files",
    "native_bridge_proxy_libbinder_ndk_files",
    "native_bridge_proxy_libc_defaults",
    "native_bridge_proxy_libcamera2ndk_api_checker_files",
    "native_bridge_proxy_libcamera2ndk_files",
    "native_bridge_proxy_libjnigraphics_files",
    "native_bridge_proxy_libmediandk_files",
    "native_bridge_proxy_libnativehelper_files",
    "native_bridge_proxy_libnativewindow_files",
    "native_bridge_proxy_libneuralnetworks_files",
    "native_bridge_proxy_libvulkan_checker",
    "native_bridge_proxy_libvulkan_files",
    "native_bridge_proxy_libwebviewchromium_plat_support_files",
    "native_bridge_stub_library_defaults",
}

EXCLUDED_WALK_DIRS: Set[str] = {
    ".git",
    ".spannercg",
    "build",
    "build-rv64",
    "node_modules",
    "refs",
}


# ---------------------------------------------------------------------------
# Comment- & String-Aware Soong Blueprint Parsing Helpers
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class PatchAction:
    path: str
    kind: str
    detail: str


def strip_bp_comments(text: str) -> Tuple[str, Optional[str]]:
    """Strip // and /* */ comments while preserving strings and newlines."""
    out: List[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        else:
            if c == '"':
                in_str = True
                out.append(c)
                i += 1
            elif text[i : i + 2] == "//":
                while i < n and text[i] != "\n":
                    out.append(" ")
                    i += 1
            elif text[i : i + 2] == "/*":
                end = text.find("*/", i + 2)
                if end == -1:
                    return "", "unterminated /* block comment"
                for ch in text[i : end + 2]:
                    out.append("\n" if ch == "\n" else " ")
                i = end + 2
            else:
                out.append(c)
                i += 1
    if in_str:
        return "", "unterminated string literal"
    return "".join(out), None


def find_matching_brace(text: str, open_idx: int) -> int:
    """Return index of '}' matching '{' at open_idx, ignoring strings/comments."""
    assert text[open_idx] == "{"
    depth = 0
    i = open_idx
    n = len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        else:
            if c == '"':
                in_str = True
                i += 1
            elif text[i : i + 2] == "//":
                nl = text.find("\n", i + 2)
                i = n if nl == -1 else nl + 1
            elif text[i : i + 2] == "/*":
                end = text.find("*/", i + 2)
                if end == -1:
                    return -1
                i = end + 2
            elif c == "{":
                depth += 1
                i += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
                i += 1
            else:
                i += 1
    return -1


def validate_bp_syntax(path: Path) -> List[str]:
    """Check balanced braces/brackets/parens, strings, and comments in Android.bp."""
    errors: List[str] = []
    text = path.read_text(encoding="utf-8")
    cleaned, err = strip_bp_comments(text)
    if err:
        errors.append(f"{path}: {err}")
        return errors

    stack: List[Tuple[str, int]] = []
    pairs = {"}": "{", "]": "[", ")": "("}
    line = 1
    in_str = False
    i = 0
    n = len(cleaned)
    while i < n:
        c = cleaned[i]
        if c == "\n":
            line += 1
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c in "{[(":
                stack.append((c, line))
            elif c in "}])":
                if not stack or stack[-1][0] != pairs[c]:
                    errors.append(f"{path}:{line}: unexpected '{c}'")
                    return errors
                stack.pop()
        i += 1

    if stack:
        ch, ln = stack[-1]
        errors.append(f"{path}:{ln}: unclosed '{ch}'")
    return errors


def iter_top_level_modules(text: str) -> List[Tuple[str, int, int, int]]:
    """Return list of (module_type, start_idx, open_brace_idx, close_brace_idx)."""
    cleaned, err = strip_bp_comments(text)
    if err:
        return []
    modules: List[Tuple[str, int, int, int]] = []
    i = 0
    n = len(cleaned)
    mod_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\{")
    while i < n:
        m = mod_re.search(cleaned, i)
        if not m:
            break
        open_idx = m.end() - 1
        close_idx = find_matching_brace(text, open_idx)
        if close_idx == -1:
            break
        modules.append((m.group(1), m.start(), open_idx, close_idx))
        i = close_idx + 1
    return modules


def extract_module_name(module_text: str) -> Optional[str]:
    cleaned, err = strip_bp_comments(module_text)
    if err:
        return None
    m = re.search(r'\bname\s*:\s*"([^"]+)"', cleaned)
    return m.group(1) if m else None


def find_direct_child_blocks(block_text: str) -> Dict[str, Tuple[int, int, int]]:
    """Find direct child `key: { ... }` blocks inside a `{ ... }` block.

    Returns mapping key -> (key_start_idx, open_brace_idx, close_brace_idx)
    relative to `block_text`.
    """
    assert block_text.startswith("{") and block_text.endswith("}")
    cleaned, err = strip_bp_comments(block_text)
    if err:
        return {}
    result: Dict[str, Tuple[int, int, int]] = {}
    i = 1
    n = len(cleaned) - 1
    key_re = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*:\s*\{")
    in_str = False
    while i < n:
        c = cleaned[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if c == "{":
            close = find_matching_brace(block_text, i)
            i = (close + 1) if close != -1 else n
            continue
        if c == "[":
            depth = 1
            i += 1
            s_in = False
            while i < n and depth > 0:
                cc = cleaned[i]
                if s_in:
                    if cc == "\\" and i + 1 < n:
                        i += 2
                        continue
                    if cc == '"':
                        s_in = False
                else:
                    if cc == '"':
                        s_in = True
                    elif cc == "[":
                        depth += 1
                    elif cc == "]":
                        depth -= 1
                i += 1
            continue
        m = key_re.match(cleaned, i)
        if m:
            open_idx = m.end() - 1
            close_idx = find_matching_brace(block_text, open_idx)
            if close_idx == -1:
                break
            result[m.group(1)] = (m.start(), open_idx, close_idx)
            i = close_idx + 1
            continue
        i += 1
    return result


# ---------------------------------------------------------------------------
# Patcher 1: native_bridge_support Android.bp RV64 Host Patching
# ---------------------------------------------------------------------------


def is_guest_only_module(mod_type: str, mod_name: str, mod_text: str) -> bool:
    """Return True if this Soong module builds for the guest (native_bridge) ABI.

    On guest-side modules, `arch: { arm64: ..., riscv64: ... }` selects the GUEST
    architecture, so we must NOT clone `x86_64` host blocks into `riscv64`.
    """
    if mod_type in ("ndk_translation_package", "prebuilt_etc"):
        return True
    if any(
        mod_name.startswith(prefix)
        for prefix in (
            "libnative_bridge_guest_",
            "native_bridge_guest_",
            "libnative_bridge_vdso",
            "native_bridge_vdso",
            "native_bridge_stub_library",
        )
    ):
        return True
    cleaned, _ = strip_bp_comments(mod_text)
    if re.search(r"\bnative_bridge_supported\s*:\s*true\b", cleaned):
        # Modules like `native_bridge_stub_library_defaults` or guest shims
        # with `native_bridge_supported: true` target guest arches.
        # Exception: header libs with `host_supported: true` or proxy libs.
        if "proxy" not in mod_name and "headers" not in mod_name:
            return True
    if re.search(r'"native_bridge_stub_library_defaults"', cleaned):
        return True
    return False


def _is_x86_only_token(val: str) -> bool:
    if any(val.startswith(pfx) for pfx in X86_ONLY_FLAG_PREFIXES):
        return True
    if re.search(r"_x86(_64)?\.[sS]$", val):
        return True
    return False


def sanitize_riscv64_cloned_block(block_body: str) -> str:
    """Sanitize a cloned `x86_64: { ... }` body for `riscv64` hosts."""
    out_lines: List[str] = []
    for line in block_body.splitlines():
        stripped = line.strip()
        # 1. Multi-line list entry on its own line: `"<val>",`
        m_str = re.match(r'^"([^"]+)",?$', stripped)
        if m_str and _is_x86_only_token(m_str.group(1)):
            continue
        # 2. Inline single-line list: `key: ["a", "-msse4.2", "b"],`
        m_inline = re.match(r'^(\s*[A-Za-z0-9_]+\s*:\s*\[)([^\]]*)(\],?\s*)$', line)
        if m_inline:
            items = re.findall(r'"([^"]*)"', m_inline.group(2))
            kept = [f'"{it}"' for it in items if not _is_x86_only_token(it)]
            if len(kept) != len(items):
                line = f"{m_inline.group(1)}{', '.join(kept)}{m_inline.group(3)}"
        out_lines.append(line)
    return "\n".join(out_lines)


def detect_indent(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    m = re.match(r"[ \t]*", text[line_start:pos])
    return m.group(0) if m else ""


def patch_android_bp_content(
    rel_path: str, text: str
) -> Tuple[str, List[PatchAction]]:
    """Patch a single `Android.bp` in `native_bridge_support` for RV64 hosts."""
    actions: List[PatchAction] = []
    modules = iter_top_level_modules(text)
    if not modules:
        return text, actions

    edits: List[Tuple[int, int, str, PatchAction]] = []

    for mod_type, _mstart, open_idx, close_idx in modules:
        if mod_type in ("package", "soong_config_module_type_import", "license"):
            continue
        mod_body = text[open_idx : close_idx + 1]
        mod_name = extract_module_name(mod_body) or f"<{mod_type}>"
        if is_guest_only_module(mod_type, mod_name, mod_body):
            continue

        children = find_direct_child_blocks(mod_body)

        # 1. Patch `arch: { ... }` on host-side modules.
        if "arch" in children:
            _ak, a_open, a_close = children["arch"]
            arch_body = mod_body[a_open : a_close + 1]
            arch_children = find_direct_child_blocks(arch_body)

            if "x86_64" in arch_children and "riscv64" not in arch_children:
                xk, x_open, x_close = arch_children["x86_64"]
                x86_inner = arch_body[x_open : x_close + 1]
                rv64_inner = sanitize_riscv64_cloned_block(x86_inner)
                indent = detect_indent(arch_body, xk)

                insert_abs = open_idx + a_open + x_close + 1
                # Skip trailing comma right after x86_64's '}' if present.
                if insert_abs < len(text) and text[insert_abs] == ",":
                    insert_abs += 1
                    comma_prefix = ""
                else:
                    comma_prefix = ","

                snippet = (
                    f"{comma_prefix}\n"
                    f"{indent}{NANDINA_REGION_START}\n"
                    f"{indent}riscv64: {rv64_inner},\n"
                    f"{indent}{NANDINA_REGION_END}"
                )
                edits.append(
                    (
                        insert_abs,
                        insert_abs,
                        snippet,
                        PatchAction(
                            rel_path,
                            "Android.bp:arch.riscv64",
                            f"Added riscv64 host stanza to {mod_name} (mirrored from x86_64)",
                        ),
                    )
                )
            elif "x86_64" in arch_children and "riscv64" in arch_children:
                # If riscv64 is explicitly disabled while x86_64 is enabled on a
                # host-side module, enable riscv64 mirroring x86_64.
                xk, x_open, x_close = arch_children["x86_64"]
                rk, r_open, r_close = arch_children["riscv64"]
                x86_clean, _ = strip_bp_comments(arch_body[x_open : x_close + 1])
                rv64_clean, _ = strip_bp_comments(arch_body[r_open : r_close + 1])
                x86_disabled = bool(re.search(r"\benabled\s*:\s*false\b", x86_clean))
                rv64_disabled = bool(re.search(r"\benabled\s*:\s*false\b", rv64_clean))
                if rv64_disabled and not x86_disabled:
                    rv64_inner = sanitize_riscv64_cloned_block(
                        arch_body[x_open : x_close + 1]
                    )
                    # Ensure `enabled: true` is present if top-level has `enabled: false`.
                    mod_clean, _ = strip_bp_comments(mod_body)
                    if re.search(r"\benabled\s*:\s*false\b", mod_clean) and not re.search(
                        r"\benabled\s*:\s*true\b", rv64_inner
                    ):
                        indent = detect_indent(arch_body, rk)
                        rv64_inner = "{\n" + f"{indent}    enabled: true," + rv64_inner[1:]
                    repl_start = open_idx + a_open + rk
                    repl_end = open_idx + a_open + r_close + 1
                    indent = detect_indent(arch_body, rk)
                    replacement = (
                        f"{NANDINA_REGION_START}\n"
                        f"{indent}riscv64: {rv64_inner}\n"
                        f"{indent}{NANDINA_REGION_END}"
                    )
                    edits.append(
                        (
                            repl_start,
                            repl_end,
                            replacement,
                            PatchAction(
                                rel_path,
                                "Android.bp:arch.riscv64.enable",
                                f"Replaced disabled riscv64 stanza in {mod_name}",
                            ),
                        )
                    )

        # 2. Patch `soong_config_variables: { translation_arch: { arm64_to_x86_64: ... } }`
        if "soong_config_variables" in children:
            _sk, s_open, s_close = children["soong_config_variables"]
            sc_body = mod_body[s_open : s_close + 1]
            sc_children = find_direct_child_blocks(sc_body)
            if "translation_arch" in sc_children:
                _tk, t_open, t_close = sc_children["translation_arch"]
                ta_body = sc_body[t_open : t_close + 1]
                ta_children = find_direct_child_blocks(ta_body)
                if (
                    "arm64_to_x86_64" in ta_children
                    and "arm64_to_riscv64" not in ta_children
                ):
                    ak2, a_open2, a_close2 = ta_children["arm64_to_x86_64"]
                    cloned = sanitize_riscv64_cloned_block(
                        ta_body[a_open2 : a_close2 + 1]
                    )
                    indent = detect_indent(ta_body, ak2)
                    insert_abs = open_idx + s_open + t_open + a_close2 + 1
                    if insert_abs < len(text) and text[insert_abs] == ",":
                        insert_abs += 1
                        comma_prefix = ""
                    else:
                        comma_prefix = ","
                    snippet = (
                        f"{comma_prefix}\n"
                        f"{indent}{NANDINA_REGION_START}\n"
                        f"{indent}arm64_to_riscv64: {cloned},\n"
                        f"{indent}{NANDINA_REGION_END}"
                    )
                    edits.append(
                        (
                            insert_abs,
                            insert_abs,
                            snippet,
                            PatchAction(
                                rel_path,
                                "Android.bp:translation_arch",
                                f"Added arm64_to_riscv64 soong_config branch in {mod_name}",
                            ),
                        )
                    )

    if not edits:
        return text, actions

    # Apply edits from bottom to top so offsets remain valid.
    edits.sort(key=lambda e: e[0], reverse=True)
    patched = text
    for start, end, repl, act in edits:
        patched = patched[:start] + repl + patched[end:]
        actions.append(act)
    actions.reverse()
    return patched, actions


# ---------------------------------------------------------------------------
# Patcher 2: C/C++ Proxy Trampoline `#if defined(__x86_64__)` Guards
# ---------------------------------------------------------------------------


def is_x86_only_preprocessor_block(lines: List[str], start_idx: int) -> bool:
    """Inspect lines inside a `#if ...` block up to matching `#else/#elif/#endif`."""
    depth = 0
    for j in range(start_idx + 1, len(lines)):
        s = lines[j].strip()
        if re.match(r"^#\s*if(def|ndef)?\b", s):
            depth += 1
        elif re.match(r"^#\s*endif\b", s):
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and re.match(r"^#\s*(else|elif)\b", s):
            break
        if any(marker in s for marker in X86_ONLY_BODY_MARKERS):
            return True
    return False


def should_scan_cpp_file(rel_path: str) -> bool:
    """Only widen host-arch `#if __x86_64__` guards in host proxy/accessor code."""
    parts = Path(rel_path).parts
    # Never alter guest-only stubs or unit tests with x86-only assumptions.
    if any(p in ("stubs", "stub", "vdso") for p in parts):
        return False
    if Path(rel_path).name.endswith("_test.cc"):
        return False
    # Target proxy trampolines, guest_state_accessor, and native_bridge helpers.
    if "proxy" in parts or "guest_state_accessor" in parts or "android_api" in parts:
        return True
    return False


def patch_cpp_content(rel_path: str, text: str) -> Tuple[str, List[PatchAction]]:
    """Widen portable `#if defined(__x86_64__)` host guards to include RV64."""
    actions: List[PatchAction] = []
    if not should_scan_cpp_file(rel_path):
        return text, actions

    lines = text.splitlines(keepends=True)
    new_lines: List[str] = []
    changed = False

    ifdef_re = re.compile(r"^(\s*#\s*)ifdef\s+__x86_64__(\s*(?://.*)?\r?\n?)$")
    if_defined_re = re.compile(r"^(\s*#\s*(?:if|elif)\b.*)$")

    for idx, line in enumerate(lines):
        if "__x86_64__" not in line or "__riscv" in line:
            new_lines.append(line)
            continue

        m_ifdef = ifdef_re.match(line)
        if m_ifdef:
            if is_x86_only_preprocessor_block(lines, idx):
                new_lines.append(line)
                continue
            nl = "\n" if line.endswith("\n") else ""
            tail = m_ifdef.group(2).rstrip("\r\n")
            new_line = (
                f"{m_ifdef.group(1)}if defined(__x86_64__) || "
                f"(defined(__riscv) && (__riscv_xlen == 64)){tail}{nl}"
            )
            new_lines.append(new_line)
            changed = True
            actions.append(
                PatchAction(
                    rel_path,
                    "cpp:host_guard",
                    f"Line {idx + 1}: widened #ifdef __x86_64__ to include riscv64 host",
                )
            )
            continue

        m_if = if_defined_re.match(line)
        if m_if and "defined(__x86_64__)" in line:
            # Skip negated guards like `!defined(__x86_64__)`.
            if "!defined(__x86_64__)" in line or "! defined(__x86_64__)" in line:
                new_lines.append(line)
                continue
            if is_x86_only_preprocessor_block(lines, idx):
                new_lines.append(line)
                continue
            new_line = line.replace(
                "defined(__x86_64__)",
                "(defined(__x86_64__) || (defined(__riscv) && (__riscv_xlen == 64)))",
                1,
            )
            new_lines.append(new_line)
            changed = True
            actions.append(
                PatchAction(
                    rel_path,
                    "cpp:host_guard",
                    f"Line {idx + 1}: widened defined(__x86_64__) to include riscv64 host",
                )
            )
            continue

        new_lines.append(line)

    return ("".join(new_lines) if changed else text), actions


# ---------------------------------------------------------------------------
# Patcher 3: `gen_vulkan.py` `--host_arch riscv64` Support
# ---------------------------------------------------------------------------


def patch_gen_vulkan_content(
    rel_path: str, text: str
) -> Tuple[str, List[PatchAction]]:
    """Ensure `gen_vulkan.py` accepts `--host_arch riscv64` cleanly."""
    actions: List[PatchAction] = []
    if "gen_vulkan" not in Path(rel_path).name or not rel_path.endswith(".py"):
        return text, actions

    patched = text

    # 1. Extend argparse choices or host_arch allowlists containing 'x86_64' but not 'riscv64'.
    def _extend_arch_list(m: re.Match[str]) -> str:
        full = m.group(0)
        if "riscv64" in full:
            return full
        quote = "'" if "'x86_64'" in full else '"'
        return full.replace(
            f"{quote}x86_64{quote}",
            f"{quote}x86_64{quote}, {quote}riscv64{quote}",
            1,
        )

    list_re = re.compile(
        r"(?:choices\s*=\s*|host_arch(?:es)?\s*(?:=|in)\s*)[\[\(][^\]\)]*['\"]x86_64['\"][^\]\)]*[\]\)]"
    )
    updated = list_re.sub(_extend_arch_list, patched)
    if updated != patched:
        patched = updated
        actions.append(
            PatchAction(
                rel_path,
                "gen_vulkan:host_arch",
                "Added 'riscv64' to gen_vulkan host_arch choices/allowlist",
            )
        )

    # 2. Extend explicit `host_arch == 'x86_64'` checks that don't mention riscv64.
    eq_re = re.compile(
        r"""\bhost_arch\s*==\s*(['"])x86_64\1(?!\s+or\s+host_arch\s*==\s*['"]riscv64['"])"""
    )

    def _extend_eq(m: re.Match[str]) -> str:
        q = m.group(1)
        return f"host_arch in ({q}x86_64{q}, {q}riscv64{q})"

    updated2 = eq_re.sub(_extend_eq, patched)
    if updated2 != patched:
        patched = updated2
        actions.append(
            PatchAction(
                rel_path,
                "gen_vulkan:host_arch_cmp",
                "Extended host_arch == 'x86_64' checks to include 'riscv64'",
            )
        )

    return patched, actions


# ---------------------------------------------------------------------------
# Cross-Repo Validation: Soong Syntax, Module Resolution, PRODUCT_PACKAGES
# ---------------------------------------------------------------------------


def collect_soong_modules(root_dir: Path) -> Tuple[Dict[str, Path], List[str]]:
    """Scan all Android.bp files under `root_dir`, validate syntax, collect names."""
    modules: Dict[str, Path] = {}
    errors: List[str] = []
    for cur_root, dirs, files in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_WALK_DIRS]
        if "Android.bp" not in files:
            continue
        bp_path = Path(cur_root) / "Android.bp"
        errors.extend(validate_bp_syntax(bp_path))
        text = bp_path.read_text(encoding="utf-8")
        cleaned, err = strip_bp_comments(text)
        if err:
            continue
        for m in re.finditer(r'\bname\s*:\s*"([^"]+)"', cleaned):
            modules[m.group(1)] = bp_path
    return modules, errors


def parse_makefile_vars(mk_path: Path) -> Dict[str, List[str]]:
    """Parse simple `VAR := ...` / `VAR += ...` assignments from an AOSP .mk file."""
    if not mk_path.exists():
        return {}
    raw_lines = mk_path.read_text(encoding="utf-8").splitlines()
    # Join backslash-continued lines.
    logical: List[str] = []
    buf = ""
    for line in raw_lines:
        stripped = line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if line.rstrip().endswith("\\"):
            buf += " " + line.rstrip()[:-1].strip()
        else:
            buf += " " + stripped
            logical.append(buf.strip())
            buf = ""
    if buf.strip():
        logical.append(buf.strip())

    vars_map: Dict[str, List[str]] = {}
    assign_re = re.compile(r"^([A-Za-z0-9_]+)\s*(:=|\+=|=)\s*(.*)$")
    for line in logical:
        m = assign_re.match(line)
        if not m:
            continue
        name, op, rhs = m.group(1), m.group(2), m.group(3)
        tokens = rhs.split()
        if op == "+=":
            vars_map.setdefault(name, []).extend(tokens)
        else:
            vars_map[name] = tokens
    return vars_map


def expand_mk_package_list(
    tokens: Sequence[str], env: Dict[str, List[str]], depth: int = 0
) -> List[str]:
    """Expand simple `$(VAR)`, `$(addsuffix ...)`, and `$(addprefix ...)` expressions."""
    if depth > 6:
        return list(tokens)
    joined = " ".join(tokens)

    addsuffix_re = re.compile(r"\$\(addsuffix\s+([^,\s]+)\s*,\s*([^()]*)\)")
    addprefix_re = re.compile(r"\$\(addprefix\s+([^,\s]+)\s*,\s*([^()]*)\)")
    var_re = re.compile(r"\$\(([A-Za-z0-9_]+)\)")

    for _ in range(32):
        changed = False
        m = var_re.search(joined)
        if m:
            var_name = m.group(1)
            expanded = expand_mk_package_list(env.get(var_name, []), env, depth + 1)
            joined = joined[: m.start()] + " ".join(expanded) + joined[m.end() :]
            changed = True
            continue
        m = addsuffix_re.search(joined)
        if m:
            suffix, items_str = m.group(1), m.group(2)
            expanded = [f"{item}{suffix}" for item in items_str.split() if item]
            joined = joined[: m.start()] + " ".join(expanded) + joined[m.end() :]
            changed = True
            continue
        m = addprefix_re.search(joined)
        if m:
            prefix, items_str = m.group(1), m.group(2)
            expanded = [f"{prefix}{item}" for item in items_str.split() if item]
            joined = joined[: m.start()] + " ".join(expanded) + joined[m.end() :]
            changed = True
            continue
        if not changed:
            break

    return [t for t in joined.split() if t and not t.startswith("$(")]


def normalize_package_to_module(pkg: str) -> str:
    """Strip AOSP Make variant suffixes (`.native_bridge`, `.bootstrap`)."""
    name = pkg
    if name.endswith(".native_bridge"):
        name = name[: -len(".native_bridge")]
    if name.endswith(".bootstrap"):
        name = name[: -len(".bootstrap")]
    return name


def validate_cross_repo(nandina_dir: Path, nbs_dir: Path) -> List[str]:
    """Validate Soong syntax, RV64 guardrails, and 100% PRODUCT_PACKAGES resolution."""
    errors: List[str] = []

    nandina_mods, nandina_bp_errs = collect_soong_modules(nandina_dir)
    nbs_mods, nbs_bp_errs = collect_soong_modules(nbs_dir)
    errors.extend(nandina_bp_errs)
    errors.extend(nbs_bp_errs)

    combined_mods = set(nandina_mods.keys()) | set(nbs_mods.keys())

    # 1. Verify Nandina's RV64 guardrails (zero heavy_optimizer/backend/-mcx16 on riscv64).
    root_bp = nandina_dir / "Android.bp"
    if not root_bp.exists():
        errors.append(f"Missing Nandina root Android.bp at {root_bp}")
    else:
        root_text = root_bp.read_text(encoding="utf-8")
        for _mt, _ms, o_idx, c_idx in iter_top_level_modules(root_text):
            m_body = root_text[o_idx : c_idx + 1]
            m_name = extract_module_name(m_body) or ""
            if m_name in ("libnandina", "berberis_all_arm64_to_riscv64_defaults"):
                clean_m, _ = strip_bp_comments(m_body)
                for bad in ("heavy_optimizer", "backend", "-mcx16"):
                    if bad in clean_m:
                        errors.append(f"Forbidden '{bad}' found in Nandina module '{m_name}'")

    # 2. Verify all required native_bridge_support modules exist in `nbs_dir`.
    missing_nbs = sorted(REQUIRED_NBS_MODULES - set(nbs_mods.keys()))
    for mod in missing_nbs:
        errors.append(f"Required native_bridge_support module missing: '{mod}'")

    # 3. Verify 100% resolution of PRODUCT_PACKAGES from enable_arm64_to_riscv64.mk.
    enable_mk = nandina_dir / "enable_arm64_to_riscv64.mk"
    config_mk = nandina_dir / "berberis_config.mk"
    nbs_mk = nbs_dir / "native_bridge_support.mk"

    for req_mk in (enable_mk, config_mk):
        if not req_mk.exists():
            errors.append(f"Missing required makefile: {req_mk}")

    if enable_mk.exists() and config_mk.exists():
        mk_env: Dict[str, List[str]] = {}
        for p in (nbs_mk, config_mk, enable_mk):
            if p.exists():
                for k, v in parse_makefile_vars(p).items():
                    if k in mk_env and k in ("PRODUCT_PACKAGES", "BERBERIS_PRODUCT_PACKAGES_ARM64_TO_RISCV64"):
                        mk_env[k].extend(v)
                    else:
                        mk_env[k] = list(v)

        enable_vars = parse_makefile_vars(enable_mk)
        raw_pkgs = enable_vars.get("PRODUCT_PACKAGES", [])
        if not raw_pkgs:
            errors.append("enable_arm64_to_riscv64.mk defines no PRODUCT_PACKAGES")
        resolved_pkgs = expand_mk_package_list(raw_pkgs, mk_env)
        if not resolved_pkgs:
            errors.append("Expanded PRODUCT_PACKAGES in enable_arm64_to_riscv64.mk is empty")

        for pkg in resolved_pkgs:
            base = normalize_package_to_module(pkg)
            if base in combined_mods or base in AOSP_PLATFORM_GUEST_LIBS:
                continue
            errors.append(
                f"Dangling PRODUCT_PACKAGES entry '{pkg}' (module '{base}' not found "
                f"in Nandina, native_bridge_support, or AOSP platform guest libs)"
            )

        # Verify critical properties in enable_arm64_to_riscv64.mk.
        en_txt = enable_mk.read_text(encoding="utf-8")
        for prop in (
            "ro.dalvik.vm.native.bridge=libnandina.so",
            "ro.dalvik.vm.isa.arm64=riscv64",
            "ro.enable.native.bridge.exec=1",
            "soong_config_set,berberis,translation_arch,arm64_to_riscv64",
        ):
            if prop not in en_txt:
                errors.append(f"enable_arm64_to_riscv64.mk missing '{prop}'")

    # 4. Verify Nandina ld.config.arm64.txt and berberis.rc.
    ld_cfg = nandina_dir / "prebuilt/system/etc/ld.config.arm64.txt"
    if not ld_cfg.exists() or "/system/${LIB}/arm64" not in ld_cfg.read_text(encoding="utf-8"):
        errors.append("prebuilt/system/etc/ld.config.arm64.txt missing /system/${LIB}/arm64 paths")

    rc_file = nandina_dir / "prebuilt/system/etc/init/berberis.rc"
    if not rc_file.exists() or "ro.dalvik.vm.isa.arm64=riscv64" not in rc_file.read_text(encoding="utf-8"):
        errors.append("prebuilt/system/etc/init/berberis.rc missing ro.dalvik.vm.isa.arm64=riscv64 registration")

    # 5. Verify all host-side proxy Android.bp modules in `nbs_dir` with `x86_64` now have `riscv64`.
    for cur_root, dirs, files in os.walk(nbs_dir):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_WALK_DIRS]
        if "Android.bp" not in files:
            continue
        bp_path = Path(cur_root) / "Android.bp"
        txt = bp_path.read_text(encoding="utf-8")
        for mod_type, _ms, o_idx, c_idx in iter_top_level_modules(txt):
            if mod_type in ("package", "soong_config_module_type_import", "license"):
                continue
            m_body = txt[o_idx : c_idx + 1]
            m_name = extract_module_name(m_body) or f"<{mod_type}>"
            if is_guest_only_module(mod_type, m_name, m_body):
                continue
            children = find_direct_child_blocks(m_body)
            if "arch" in children:
                _ak, a_open, a_close = children["arch"]
                arch_children = find_direct_child_blocks(m_body[a_open : a_close + 1])
                if "x86_64" in arch_children and "riscv64" not in arch_children:
                    errors.append(
                        f"{bp_path.relative_to(nbs_dir)}:{m_name} still missing riscv64 host stanza"
                    )

    return errors


# ---------------------------------------------------------------------------
# Tree Processing
# ---------------------------------------------------------------------------


def process_nbs_tree(nbs_dir: Path, apply_changes: bool) -> List[PatchAction]:
    """Scan `nbs_dir`, compute all RV64 host patches, and optionally write them."""
    all_actions: List[PatchAction] = []
    for cur_root, dirs, files in os.walk(nbs_dir):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_WALK_DIRS)
        for fname in sorted(files):
            fpath = Path(cur_root) / fname
            rel = str(fpath.relative_to(nbs_dir))

            if fname == "Android.bp":
                original = fpath.read_text(encoding="utf-8")
                updated, actions = patch_android_bp_content(rel, original)
            elif fname.endswith((".cc", ".cpp", ".h", ".hpp")):
                original = fpath.read_text(encoding="utf-8", errors="replace")
                updated, actions = patch_cpp_content(rel, original)
            elif fname.endswith(".py") and "gen_vulkan" in fname:
                original = fpath.read_text(encoding="utf-8")
                updated, actions = patch_gen_vulkan_content(rel, original)
            else:
                continue

            if actions:
                all_actions.extend(actions)
                if apply_changes and updated != original:
                    fpath.write_text(updated, encoding="utf-8")
    return all_actions


# ---------------------------------------------------------------------------
# Synthetic Self-Test Fixture (for standalone checkouts without refs/)
# ---------------------------------------------------------------------------


def create_synthetic_nbs_fixture(dest_dir: Path) -> None:
    """Create a realistic minimal AOSP native_bridge_support tree for self-testing."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True)

    # native_bridge_support.mk
    (dest_dir / "native_bridge_support.mk").write_text(
        """NATIVE_BRIDGE_ORIG_GUEST_LIBS := \\
    libandroidicu libbase libc++ libcompiler_rt libcrypto libcutils \\
    libdl.bootstrap libdl_android.bootstrap libicu libicui18n libicuuc \\
    liblog libm.bootstrap libsqlite libssl libstdc++ libsync libutils \\
    libvndksupport libz

NATIVE_BRIDGE_MODIFIED_GUEST_LIBS := \\
    libnative_bridge_guest_libEGL \\
    libnative_bridge_guest_libGLESv1_CM \\
    libnative_bridge_guest_libGLESv2 \\
    libnative_bridge_guest_libGLESv3 \\
    libnative_bridge_guest_libOpenMAXAL \\
    libnative_bridge_guest_libOpenSLES \\
    libnative_bridge_guest_libaaudio \\
    libnative_bridge_guest_libamidi \\
    libnative_bridge_guest_libandroid \\
    libnative_bridge_guest_libandroid_runtime \\
    libnative_bridge_guest_libbinder_ndk \\
    libnative_bridge_guest_libc \\
    libnative_bridge_guest_libcamera2ndk \\
    libnative_bridge_guest_libjnigraphics \\
    libnative_bridge_guest_libmediandk \\
    libnative_bridge_guest_libnativehelper \\
    libnative_bridge_guest_libnativewindow \\
    libnative_bridge_guest_libneuralnetworks \\
    libnative_bridge_guest_libvulkan \\
    libnative_bridge_guest_libwebviewchromium_plat_support

NATIVE_BRIDGE_PRODUCT_PACKAGES := \\
    libnative_bridge_vdso.native_bridge \\
    native_bridge_guest_app_process.native_bridge \\
    native_bridge_guest_linker.native_bridge \\
    $(addsuffix .native_bridge,$(NATIVE_BRIDGE_ORIG_GUEST_LIBS)) \\
    $(addsuffix .native_bridge,$(NATIVE_BRIDGE_MODIFIED_GUEST_LIBS))
""",
        encoding="utf-8",
    )

    # Root Android.bp
    (dest_dir / "Android.bp").write_text(
        """package {
    default_applicable_licenses: ["Android-Apache-2.0"],
}

cc_defaults {
    name: "native_bridge_stub_library_defaults",
    native_bridge_supported: true,
    enabled: false,
    target: {
        native_bridge: {
            enabled: true,
        },
    },
}

cc_library_headers {
    name: "native_bridge_guest_linker_headers",
    host_supported: true,
    export_include_dirs: ["android_api/linker/include"],
}

cc_library_headers {
    name: "native_bridge_guest_state_headers",
    host_supported: true,
    export_include_dirs: ["guest_state/include"],
}

cc_library_headers {
    name: "libnative_bridge_support_accessor_headers",
    host_supported: true,
    export_include_dirs: ["guest_state_accessor/include"],
}

cc_library_shared {
    name: "libnative_bridge_vdso",
    native_bridge_supported: true,
    arch: {
        arm64: {
            srcs: ["vdso/vdso_arm64.S"],
        },
    },
}

cc_binary {
    name: "native_bridge_guest_app_process",
    native_bridge_supported: true,
}

cc_binary {
    name: "native_bridge_guest_linker",
    native_bridge_supported: true,
}
""",
        encoding="utf-8",
    )

    # android_api/libc/Android.bp + proxy .cc with __x86_64__ guard
    libc_dir = dest_dir / "android_api/libc"
    (libc_dir / "proxy").mkdir(parents=True)
    (libc_dir / "Android.bp").write_text(
        """cc_defaults {
    name: "native_bridge_proxy_libc_defaults",
    arch: {
        x86_64: {
            srcs: ["proxy/libc_trampolines.cc"],
            cflags: ["-DNBS_PROXY_64", "-msse4.2"],
        },
    },
}

cc_library_shared {
    name: "libnative_bridge_guest_libc",
    defaults: ["native_bridge_stub_library_defaults"],
}
""",
        encoding="utf-8",
    )
    (libc_dir / "proxy/libc_trampolines.cc").write_text(
        """#if defined(__x86_64__)
#include "trampolines_arm64_to_x86_64-inl.h"
#endif
""",
        encoding="utf-8",
    )

    # android_api/libm/Android.bp
    libm_dir = dest_dir / "android_api/libm"
    (libm_dir / "proxy").mkdir(parents=True)
    (libm_dir / "Android.bp").write_text(
        """cc_defaults {
    name: "native_bridge_proxy_libm_defaults",
    arch: {
        x86_64: {
            srcs: ["proxy/libm_trampolines.cc"],
        },
    },
}
""",
        encoding="utf-8",
    )
    (libm_dir / "proxy/libm_trampolines.cc").write_text(
        """#ifdef __x86_64__
#include "trampolines_arm64_to_x86_64-inl.h"
#endif
""",
        encoding="utf-8",
    )

    # android_api/libvulkan/Android.bp + gen_vulkan.py
    vk_dir = dest_dir / "android_api/libvulkan"
    (vk_dir / "proxy").mkdir(parents=True)
    (vk_dir / "Android.bp").write_text(
        """python_binary_host {
    name: "gen_vulkan",
    main: "gen_vulkan.py",
    srcs: ["gen_vulkan.py"],
}

filegroup {
    name: "native_bridge_proxy_libvulkan_files",
    srcs: ["proxy/vulkan_trampolines.cc"],
}

filegroup {
    name: "native_bridge_proxy_libvulkan_checker",
    srcs: ["proxy/vulkan_checker.cc"],
}

cc_library_shared {
    name: "libnative_bridge_guest_libvulkan",
    defaults: ["native_bridge_stub_library_defaults"],
}
""",
        encoding="utf-8",
    )
    (vk_dir / "gen_vulkan.py").write_text(
        """import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--guest_arch', choices=['arm', 'arm64', 'riscv64'])
parser.add_argument('--host_arch', choices=['x86', 'x86_64'])
def is_64(host_arch):
    return host_arch == 'x86_64'
""",
        encoding="utf-8",
    )
    (vk_dir / "proxy/vulkan_trampolines.cc").write_text(
        """#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64) && defined(__x86_64__)
#include "vulkan_xml-inl.h"
#endif
""",
        encoding="utf-8",
    )

    # Remaining 18 NDK proxy libs
    other_libs = [
        "libEGL",
        "libGLESv1_CM",
        "libGLESv2",
        "libGLESv3",
        "libOpenMAXAL",
        "libOpenSLES",
        "libaaudio",
        "libamidi",
        "libandroid",
        "libandroid_runtime",
        "libbinder_ndk",
        "libcamera2ndk",
        "libjnigraphics",
        "libmediandk",
        "libnativehelper",
        "libnativewindow",
        "libneuralnetworks",
        "libwebviewchromium_plat_support",
    ]
    for lib in other_libs:
        ldir = dest_dir / "android_api" / lib
        (ldir / "proxy").mkdir(parents=True)
        extra = ""
        if lib == "libEGL":
            extra = """
cc_library_headers {
    name: "libnative_bridge_proxy_libEGL_headers",
    host_supported: true,
    export_include_dirs: ["proxy/include"],
}
"""
        elif lib == "libcamera2ndk":
            extra = """
filegroup {
    name: "native_bridge_proxy_libcamera2ndk_api_checker_files",
    srcs: ["proxy/camera2ndk_checker.cc"],
}
"""
        (ldir / "Android.bp").write_text(
            f"""filegroup {{
    name: "native_bridge_proxy_{lib}_files",
    srcs: ["proxy/{lib}_trampolines.cc"],
}}

cc_library_shared {{
    name: "libnative_bridge_guest_{lib}",
    defaults: ["native_bridge_stub_library_defaults"],
}}
{extra}""",
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def run_dry_run(nandina_dir: Path, src_nbs_dir: Path, work_dir: Path) -> int:
    """Copy `src_nbs_dir` to `work_dir`, patch, verify idempotency, and validate."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    shutil.copytree(
        src_nbs_dir,
        work_dir,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", "__pycache__"),
    )

    first_pass = process_nbs_tree(work_dir, apply_changes=True)
    print(f"[nandina-nbs] Pass 1 applied {len(first_pass)} RV64 patch action(s) in {work_dir}")
    for act in first_pass:
        print(f"  + [{act.kind}] {act.path}: {act.detail}")

    # Idempotency check: second pass MUST make zero changes.
    second_pass = process_nbs_tree(work_dir, apply_changes=True)
    if second_pass:
        print(
            f"ERROR: Idempotency check failed! Pass 2 still emitted {len(second_pass)} action(s):",
            file=sys.stderr,
        )
        for act in second_pass:
            print(f"  ! [{act.kind}] {act.path}: {act.detail}", file=sys.stderr)
        return 1

    errors = validate_cross_repo(nandina_dir, work_dir)
    if errors:
        print(f"ERROR: Cross-repo validation failed with {len(errors)} error(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(
        "[nandina-nbs] PASS: Idempotency verified, all Soong Android.bp files balanced, "
        "and 100% of enable_arm64_to_riscv64.mk PRODUCT_PACKAGES resolved."
    )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_nandina = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(
        description="Patch & validate AOSP frameworks/libs/native_bridge_support for Project Nandina (arm64 -> riscv64)."
    )
    parser.add_argument(
        "--nbs-dir",
        type=Path,
        default=None,
        help="Path to AOSP frameworks/libs/native_bridge_support checkout.",
    )
    parser.add_argument(
        "--nandina-dir",
        type=Path,
        default=default_nandina,
        help="Path to Project Nandina root (default: auto-detected from script location).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Working copy directory used by --dry-run / --self-test.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check whether --nbs-dir is already patched and passes validation (no writes).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Apply RV64 host patches in-place to --nbs-dir and run validation.",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Copy --nbs-dir to --work-dir (or temp dir), apply patches, verify idempotency, and validate without touching --nbs-dir.",
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run end-to-end --dry-run and validation against a synthetic AOSP native_bridge_support fixture.",
    )

    args = parser.parse_args(argv)
    nandina_dir = args.nandina_dir.resolve()

    if args.self_test:
        tmp_root = (
            args.work_dir.resolve()
            if args.work_dir
            else Path(tempfile.mkdtemp(prefix="nandina_nbs_selftest_"))
        )
        fixture_dir = tmp_root / "fixture_src"
        patched_dir = tmp_root / "patched_out"
        create_synthetic_nbs_fixture(fixture_dir)
        rc = run_dry_run(nandina_dir, fixture_dir, patched_dir)
        # Verify gen_vulkan.py and proxy C++ guards actually got patched.
        if rc == 0:
            vk_py = (patched_dir / "android_api/libvulkan/gen_vulkan.py").read_text(encoding="utf-8")
            libc_cc = (patched_dir / "android_api/libc/proxy/libc_trampolines.cc").read_text(encoding="utf-8")
            libc_bp = (patched_dir / "android_api/libc/Android.bp").read_text(encoding="utf-8")
            if "'riscv64'" not in vk_py:
                print("ERROR: self-test expected 'riscv64' in gen_vulkan.py", file=sys.stderr)
                return 1
            if "defined(__riscv)" not in libc_cc:
                print("ERROR: self-test expected defined(__riscv) in libc_trampolines.cc", file=sys.stderr)
                return 1
            if "riscv64:" not in libc_bp or "-msse4.2" in libc_bp.split("riscv64:", 1)[1]:
                print("ERROR: self-test expected sanitized riscv64 stanza in libc/Android.bp", file=sys.stderr)
                return 1
        return rc

    if args.nbs_dir is None:
        parser.error("--nbs-dir is required unless --self-test is specified")
    nbs_dir = args.nbs_dir.resolve()
    if not nbs_dir.is_dir():
        print(f"ERROR: --nbs-dir does not exist: {nbs_dir}", file=sys.stderr)
        return 2

    if args.dry_run:
        work_dir = (
            args.work_dir.resolve()
            if args.work_dir
            else Path(tempfile.mkdtemp(prefix="nandina_nbs_dryrun_")) / "nbs"
        )
        return run_dry_run(nandina_dir, nbs_dir, work_dir)

    if args.check:
        pending = process_nbs_tree(nbs_dir, apply_changes=False)
        errors = validate_cross_repo(nandina_dir, nbs_dir)
        if pending:
            print(f"[nandina-nbs] {len(pending)} pending RV64 patch(es) in {nbs_dir}:")
            for act in pending:
                print(f"  * [{act.kind}] {act.path}: {act.detail}")
        if errors:
            print(f"[nandina-nbs] {len(errors)} validation error(s):", file=sys.stderr)
            for e in errors:
                print(f"  - {e}", file=sys.stderr)
        if pending or errors:
            return 1
        print("[nandina-nbs] CHECK PASSED: native_bridge_support is RV64-ready and validated.")
        return 0

    if args.apply:
        applied = process_nbs_tree(nbs_dir, apply_changes=True)
        print(f"[nandina-nbs] Applied {len(applied)} RV64 patch action(s) to {nbs_dir}")
        for act in applied:
            print(f"  + [{act.kind}] {act.path}: {act.detail}")
        errors = validate_cross_repo(nandina_dir, nbs_dir)
        if errors:
            print(f"ERROR: Validation failed after --apply ({len(errors)} error(s)):", file=sys.stderr)
            for e in errors:
                print(f"  - {e}", file=sys.stderr)
            return 1
        print("[nandina-nbs] APPLY + VALIDATION PASSED.")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
