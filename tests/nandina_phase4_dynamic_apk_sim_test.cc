/*
 * Copyright (C) 2026 Project Nandina
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <elf.h>
#include <gtest/gtest.h>
#include <jni.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "berberis/base/config_globals.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/jni/jni_trampolines.h"
#include "berberis/native_bridge/jmethod_shorty.h"
#include "berberis/native_bridge/native_bridge.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/known_guest_function_wrapper.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/tiny_loader/loaded_elf_file.h"
#include "berberis/tiny_loader/tiny_loader.h"

#include "native_bridge/native_bridge.h"

extern "C" android::NativeBridgeCallbacks NativeBridgeItf;

namespace berberis {
namespace {

#ifndef R_AARCH64_ABS64
constexpr uint32_t R_AARCH64_ABS64 = 257U;
#endif
#ifndef R_AARCH64_GLOB_DAT
constexpr uint32_t R_AARCH64_GLOB_DAT = 1025U;
#endif
#ifndef R_AARCH64_JUMP_SLOT
constexpr uint32_t R_AARCH64_JUMP_SLOT = 1026U;
#endif
#ifndef R_AARCH64_RELATIVE
constexpr uint32_t R_AARCH64_RELATIVE = 1027U;
#endif

constexpr uintptr_t kExpectedCallbackMid = 0x4242U;

struct DynamicApkMockContext {
  JNINativeInterface native_iface{};
  JNIEnv host_env{};
  JNIInvokeInterface invoke_iface{};
  JavaVM host_vm{};

  jobject expected_thiz = reinterpret_cast<jobject>(uintptr_t{0xBEEF0001U});
  jclass expected_clazz = reinterpret_cast<jclass>(uintptr_t{0xBEEF0002U});
  jmethodID expected_mid = reinterpret_cast<jmethodID>(kExpectedCallbackMid);

  int get_env_calls = 0;
  int find_class_calls = 0;
  std::string observed_class_name;
  int register_natives_calls = 0;
  int get_version_calls = 0;
  int call_int_method_a_calls = 0;
  int get_method_shorty_calls = 0;

  int host_proxy_fma_calls = 0;
  double observed_fma_a = 0.0;
  double observed_fma_b = 0.0;
  double observed_fma_c = 0.0;

  JNIEnv* observed_call_int_env = nullptr;
  jobject observed_call_int_obj = nullptr;
  jmethodID observed_call_int_mid = nullptr;
  jint observed_cb_factor = 0;
  jdouble observed_cb_fma = 0.0;

  void* neon_trampoline = nullptr;
  void* proxy_fma_trampoline = nullptr;
  GuestAddr neon_guest_pc = kNullGuestAddr;
  GuestAddr proxy_fma_guest_pc = kNullGuestAddr;
};

// Keep the mock dispatch tables in static storage so cached shadow JNIEnv
// wrappers never reference expired stack frames across tests.
DynamicApkMockContext g_apk_ctx;

extern "C" double HostProxyFma(double a, double b, double c) {
  ++g_apk_ctx.host_proxy_fma_calls;
  g_apk_ctx.observed_fma_a = a;
  g_apk_ctx.observed_fma_b = b;
  g_apk_ctx.observed_fma_c = c;
  return std::fma(a, b, c);
}

jint ApkMockGetVersion(JNIEnv* env) {
  if (env == &g_apk_ctx.host_env) {
    ++g_apk_ctx.get_version_calls;
  }
  return JNI_VERSION_1_6;
}

jclass ApkMockFindClass(JNIEnv* env, const char* name) {
  if (env != &g_apk_ctx.host_env || name == nullptr) {
    return nullptr;
  }
  ++g_apk_ctx.find_class_calls;
  g_apk_ctx.observed_class_name = name;
  return g_apk_ctx.expected_clazz;
}

jint ApkMockCallIntMethodVPlaceholder(JNIEnv* /* env */,
                                      jobject /* obj */,
                                      jmethodID /* mid */,
                                      va_list /* args */) {
  return -7777;
}

jint ApkMockCallIntMethodA(JNIEnv* env, jobject obj, jmethodID mid, const jvalue* args) {
  ++g_apk_ctx.call_int_method_a_calls;
  g_apk_ctx.observed_call_int_env = env;
  g_apk_ctx.observed_call_int_obj = obj;
  g_apk_ctx.observed_call_int_mid = mid;
  g_apk_ctx.observed_cb_factor = args[0].i;
  g_apk_ctx.observed_cb_fma = args[1].d;
  return args[0].i * 100 + static_cast<jint>(args[1].d * 4.0);
}

jint ApkMockRegisterNatives(JNIEnv* env,
                            jclass clazz,
                            const JNINativeMethod* methods,
                            jint nMethods) {
  ++g_apk_ctx.register_natives_calls;
  if (env != &g_apk_ctx.host_env || clazz != g_apk_ctx.expected_clazz || methods == nullptr ||
      nMethods != 2) {
    return JNI_ERR;
  }

  for (jint i = 0; i < nMethods; ++i) {
    if (methods[i].name == nullptr || methods[i].signature == nullptr ||
        methods[i].fnPtr == nullptr) {
      return JNI_ERR;
    }
    if (!NativeBridgeItf.isNativeBridgeFunctionPointer(methods[i].fnPtr)) {
      return JNI_ERR;
    }
    if (std::strcmp(methods[i].name, "nativeNeonDotAndScale") == 0) {
      g_apk_ctx.neon_guest_pc = ToGuestAddr(methods[i].fnPtr);
      g_apk_ctx.neon_trampoline = NativeBridgeItf.getTrampolineForFunctionPointer(
          methods[i].fnPtr, "IIF", 3, android::kJNICallTypeRegular);
    } else if (std::strcmp(methods[i].name, "nativeHostProxyFmaAndCallback") == 0) {
      g_apk_ctx.proxy_fma_guest_pc = ToGuestAddr(methods[i].fnPtr);
      g_apk_ctx.proxy_fma_trampoline = NativeBridgeItf.getTrampolineForFunctionPointer(
          methods[i].fnPtr, "IIDDD", 5, android::kJNICallTypeRegular);
    } else {
      return JNI_ERR;
    }
  }

  return (g_apk_ctx.neon_trampoline != nullptr && g_apk_ctx.proxy_fma_trampoline != nullptr)
             ? JNI_OK
             : JNI_ERR;
}

jint ApkMockGetJavaVM(JNIEnv* env, JavaVM** out_vm) {
  if (env != &g_apk_ctx.host_env || out_vm == nullptr) {
    return JNI_ERR;
  }
  *out_vm = &g_apk_ctx.host_vm;
  return JNI_OK;
}

jint ApkMockDestroyJavaVM(JavaVM* /* vm */) {
  return JNI_OK;
}

jint ApkMockAttachCurrentThread(JavaVM* /* vm */, JNIEnv** p_env, void* /* args */) {
  if (p_env != nullptr) {
    *p_env = &g_apk_ctx.host_env;
  }
  return JNI_OK;
}

jint ApkMockDetachCurrentThread(JavaVM* /* vm */) {
  return JNI_OK;
}

jint ApkMockGetEnv(JavaVM* vm, void** env, jint version) {
  ++g_apk_ctx.get_env_calls;
  if (vm != &g_apk_ctx.host_vm || version != JNI_VERSION_1_6 || env == nullptr) {
    return JNI_EVERSION;
  }
  *env = &g_apk_ctx.host_env;
  return JNI_OK;
}

jint ApkMockAttachCurrentThreadAsDaemon(JavaVM* /* vm */, JNIEnv** p_env, void* /* args */) {
  if (p_env != nullptr) {
    *p_env = &g_apk_ctx.host_env;
  }
  return JNI_OK;
}

const char* ApkMockGetMethodShorty(JNIEnv* env, jmethodID mid) {
  ++g_apk_ctx.get_method_shorty_calls;
  if (env == &g_apk_ctx.host_env && mid == g_apk_ctx.expected_mid) {
    return "IID";
  }
  return nullptr;
}

void ResetApkMockContext() {
  g_apk_ctx = DynamicApkMockContext{};
  g_apk_ctx.native_iface.GetVersion = &ApkMockGetVersion;
  g_apk_ctx.native_iface.FindClass = &ApkMockFindClass;
  g_apk_ctx.native_iface.CallIntMethodV = &ApkMockCallIntMethodVPlaceholder;
  g_apk_ctx.native_iface.CallIntMethodA = &ApkMockCallIntMethodA;
  g_apk_ctx.native_iface.RegisterNatives = &ApkMockRegisterNatives;
  g_apk_ctx.native_iface.GetJavaVM = &ApkMockGetJavaVM;
  g_apk_ctx.host_env.functions = &g_apk_ctx.native_iface;

  g_apk_ctx.invoke_iface.DestroyJavaVM = &ApkMockDestroyJavaVM;
  g_apk_ctx.invoke_iface.AttachCurrentThread = &ApkMockAttachCurrentThread;
  g_apk_ctx.invoke_iface.DetachCurrentThread = &ApkMockDetachCurrentThread;
  g_apk_ctx.invoke_iface.GetEnv = &ApkMockGetEnv;
  g_apk_ctx.invoke_iface.AttachCurrentThreadAsDaemon = &ApkMockAttachCurrentThreadAsDaemon;
  g_apk_ctx.host_vm.functions = &g_apk_ctx.invoke_iface;
}

struct RelocStats {
  size_t relative_applied = 0;
  size_t host_proxy_resolved = 0;
  size_t local_sym_resolved = 0;
};

bool MakeAddressWritable(uintptr_t addr, size_t page_size) {
  uintptr_t page_start = addr & ~(page_size - 1U);
  return mprotect(reinterpret_cast<void*>(page_start), page_size, PROT_READ | PROT_WRITE) == 0;
}

bool ApplyAArch64RelaTable(uintptr_t load_bias,
                           const Elf64_Rela* rela_table,
                           size_t rela_bytes,
                           size_t rela_ent_size,
                           const Elf64_Sym* symtab,
                           const char* strtab,
                           size_t page_size,
                           RelocStats* stats,
                           std::string* error_msg) {
  if (rela_table == nullptr || rela_bytes == 0) {
    return true;
  }
  const size_t entry_size = (rela_ent_size != 0) ? rela_ent_size : sizeof(Elf64_Rela);
  const auto* base = reinterpret_cast<const uint8_t*>(rela_table);

  for (size_t offset = 0; offset < rela_bytes; offset += entry_size) {
    const auto* rela = reinterpret_cast<const Elf64_Rela*>(base + offset);
    const uint32_t r_type = static_cast<uint32_t>(ELF64_R_TYPE(rela->r_info));
    const uint32_t r_sym = static_cast<uint32_t>(ELF64_R_SYM(rela->r_info));
    const uintptr_t target_addr = load_bias + static_cast<uintptr_t>(rela->r_offset);

    if (!MakeAddressWritable(target_addr, page_size)) {
      *error_msg = "mprotect failed for relocation slot";
      return false;
    }

    auto* slot = reinterpret_cast<uint64_t*>(target_addr);
    switch (r_type) {
      case R_AARCH64_RELATIVE: {
        *slot = static_cast<uint64_t>(static_cast<int64_t>(load_bias) + rela->r_addend);
        ++stats->relative_applied;
        break;
      }
      case R_AARCH64_ABS64:
      case R_AARCH64_GLOB_DAT:
      case R_AARCH64_JUMP_SLOT: {
        if (symtab == nullptr || strtab == nullptr) {
          *error_msg = "missing DT_SYMTAB or DT_STRTAB for symbolic relocation";
          return false;
        }
        const Elf64_Sym& sym = symtab[r_sym];
        const char* sym_name = strtab + sym.st_name;
        if (sym.st_shndx != SHN_UNDEF) {
          *slot = static_cast<uint64_t>(static_cast<int64_t>(load_bias + sym.st_value) +
                                        rela->r_addend);
          ++stats->local_sym_resolved;
        } else if (std::strcmp(sym_name, "nandina_host_proxy_fma") == 0) {
          const GuestAddr proxy_addr = ToGuestAddr(reinterpret_cast<void*>(&HostProxyFma));
          *slot = static_cast<uint64_t>(static_cast<int64_t>(proxy_addr) + rela->r_addend);
          ++stats->host_proxy_resolved;
        } else {
          *error_msg = std::string("unresolved external guest symbol: ") + sym_name;
          return false;
        }
        break;
      }
      default: {
        *error_msg = "unsupported AArch64 relocation type: " + std::to_string(r_type);
        return false;
      }
    }
  }
  return true;
}

bool IsInterpreterOnlyEnv() {
  const char* mode = GetTranslationModeConfig();
  if (mode == nullptr) {
    return false;
  }
  return std::strcmp(mode, "interpreter") == 0 || std::strcmp(mode, "interpret-only") == 0;
}

TEST(NandinaPhase4DynamicApkSimTest, LoadsArm64SharedLibraryRunsJniOnLoadNeonAndHostProxyFma) {
#if !defined(NANDINA_TEST_GUEST_JNI_SO_PATH)
  GTEST_SKIP() << "NANDINA_TEST_GUEST_JNI_SO_PATH is not configured";
#else
  InitBerberis();
  InitializeJNI();
  ResetJavaVMForTesting();
  ResetApkMockContext();

  static const android::NativeBridgeRuntimeCallbacks kApkRuntimeCallbacks = {
      .getMethodShorty = &ApkMockGetMethodShorty,
      .getNativeMethodCount = nullptr,
      .getNativeMethods = nullptr,
  };
  SetNativeBridgeRuntimeCallbacksForTesting(&kApkRuntimeCallbacks);

  // Register the host proxy trampoline before resolving guest GOT/PLT entries.
  WrapHostFunction(&HostProxyFma, "nandina_host_proxy_fma");

  // 1. Load the cross-compiled freestanding ARM64 ET_DYN .so via TinyLoader.
  LoadedElfFile elf;
  std::string load_error;
  ASSERT_TRUE(TinyLoader::LoadFromFile(NANDINA_TEST_GUEST_JNI_SO_PATH, &elf, &load_error))
      << "TinyLoader::LoadFromFile(" << NANDINA_TEST_GUEST_JNI_SO_PATH
      << ") failed: " << load_error;
  ASSERT_TRUE(elf.is_loaded());
  ASSERT_EQ(elf.e_type(), ET_DYN);
  ASSERT_NE(elf.dynamic(), nullptr);

  const size_t page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  const uintptr_t load_bias = static_cast<uintptr_t>(elf.load_bias());

  // Track executable PT_LOAD ranges and overall mapped address span for cleanup.
  struct ExecRange {
    GuestAddr start;
    size_t size;
  };
  std::vector<ExecRange> exec_ranges;
  uintptr_t map_min = ~uintptr_t{0};
  uintptr_t map_max = 0;

  const ElfPhdr* phdrs = elf.phdr_table();
  for (size_t i = 0; i < elf.phdr_count(); ++i) {
    if (phdrs[i].p_type != PT_LOAD) {
      continue;
    }
    const uintptr_t seg_start = (load_bias + phdrs[i].p_vaddr) & ~(page_size - 1U);
    const uintptr_t seg_end =
        (load_bias + phdrs[i].p_vaddr + phdrs[i].p_memsz + page_size - 1U) & ~(page_size - 1U);
    if (seg_start < map_min) {
      map_min = seg_start;
    }
    if (seg_end > map_max) {
      map_max = seg_end;
    }
    if ((phdrs[i].p_flags & PF_X) != 0U) {
      const size_t seg_size = seg_end - seg_start;
      GuestMapShadow::GetInstance()->SetExecutable(static_cast<GuestAddr>(seg_start), seg_size);
      exec_ranges.push_back({static_cast<GuestAddr>(seg_start), seg_size});
    }
  }
  ASSERT_FALSE(exec_ranges.empty());

  // 2. Parse PT_DYNAMIC and apply AArch64 DT_RELA + DT_JMPREL relocations.
  const Elf64_Sym* symtab = nullptr;
  const char* strtab = nullptr;
  const Elf64_Rela* rela_table = nullptr;
  size_t rela_size = 0;
  size_t rela_ent = sizeof(Elf64_Rela);
  const Elf64_Rela* jmprel_table = nullptr;
  size_t jmprel_size = 0;

  for (const ElfDyn* dyn = elf.dynamic(); dyn->d_tag != DT_NULL; ++dyn) {
    switch (dyn->d_tag) {
      case DT_SYMTAB:
        symtab = reinterpret_cast<const Elf64_Sym*>(load_bias + dyn->d_un.d_ptr);
        break;
      case DT_STRTAB:
        strtab = reinterpret_cast<const char*>(load_bias + dyn->d_un.d_ptr);
        break;
      case DT_RELA:
        rela_table = reinterpret_cast<const Elf64_Rela*>(load_bias + dyn->d_un.d_ptr);
        break;
      case DT_RELASZ:
        rela_size = static_cast<size_t>(dyn->d_un.d_val);
        break;
      case DT_RELAENT:
        rela_ent = static_cast<size_t>(dyn->d_un.d_val);
        break;
      case DT_JMPREL:
        jmprel_table = reinterpret_cast<const Elf64_Rela*>(load_bias + dyn->d_un.d_ptr);
        break;
      case DT_PLTRELSZ:
        jmprel_size = static_cast<size_t>(dyn->d_un.d_val);
        break;
      default:
        break;
    }
  }

  RelocStats reloc_stats{};
  std::string reloc_error;
  ASSERT_TRUE(ApplyAArch64RelaTable(
      load_bias, rela_table, rela_size, rela_ent, symtab, strtab, page_size, &reloc_stats,
      &reloc_error))
      << reloc_error;
  ASSERT_TRUE(ApplyAArch64RelaTable(
      load_bias, jmprel_table, jmprel_size, sizeof(Elf64_Rela), symtab, strtab, page_size,
      &reloc_stats, &reloc_error))
      << reloc_error;

  EXPECT_GT(reloc_stats.relative_applied, 0U)
      << "Expected R_AARCH64_RELATIVE relocations in dynamic guest .so";
  EXPECT_GE(reloc_stats.host_proxy_resolved, 1U)
      << "Expected R_AARCH64_JUMP_SLOT/GLOB_DAT relocation for nandina_host_proxy_fma";

  // 3. Look up exported guest JNI_OnLoad and invoke it through libnandina.so's
  //    registered JNI_OnLoad wrapper (same path as NativeBridgeItf.getTrampoline).
  void* jni_on_load_sym = elf.FindSymbol("JNI_OnLoad");
  ASSERT_NE(jni_on_load_sym, nullptr);
  EXPECT_TRUE(NativeBridgeItf.isNativeBridgeFunctionPointer(jni_on_load_sym));

  HostCode wrapped_jni_on_load = WrapKnownGuestFunction(ToGuestAddr(jni_on_load_sym), "JNI_OnLoad");
  ASSERT_NE(wrapped_jni_on_load, nullptr);

  using JniOnLoadFn = jint (*)(JavaVM*, void*);
  auto jni_on_load_fn = reinterpret_cast<JniOnLoadFn>(const_cast<void*>(wrapped_jni_on_load));
  const jint onload_rc = jni_on_load_fn(&g_apk_ctx.host_vm, nullptr);
  EXPECT_EQ(onload_rc, JNI_VERSION_1_6);

  EXPECT_EQ(g_apk_ctx.get_env_calls, 1);
  EXPECT_EQ(g_apk_ctx.find_class_calls, 1);
  EXPECT_EQ(g_apk_ctx.observed_class_name, "com/nandina/DynamicApkSim");
  EXPECT_EQ(g_apk_ctx.register_natives_calls, 1);
  ASSERT_NE(g_apk_ctx.neon_trampoline, nullptr);
  ASSERT_NE(g_apk_ctx.proxy_fma_trampoline, nullptr);

  // 4. Execute registered 128-bit NEON vector math method (verified under both
  //    NANDINA_RVV=1 and NANDINA_RVV=0 in CI).
  struct ScopedJitThreshold {
    ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
    ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
  } jit_threshold_guard;

  using NeonMethodFn = jint (*)(JNIEnv*, jobject, jint, jfloat);
  auto neon_fn = reinterpret_cast<NeonMethodFn>(g_apk_ctx.neon_trampoline);

  // seed=10, scale=2.0f:
  //   int lanes: 10*3 + 11*4 + 12*5 + 13*6 = 30 + 44 + 60 + 78 = 212
  //   fp lanes:  (20+1) + (22+2) + (24+3) + (26+4) = 21 + 24 + 27 + 30 = 102
  //   total = 314
  EXPECT_EQ(neon_fn(&g_apk_ctx.host_env, g_apk_ctx.expected_thiz, 10, 2.0f), 314);

  // seed=4, scale=0.5f:
  //   int lanes: 4*3 + 5*4 + 6*5 + 7*6 = 12 + 20 + 30 + 42 = 104
  //   fp lanes:  (2+1) + (2.5+2) + (3+3) + (3.5+4) = 3 + 4.5 + 6 + 7.5 = 21
  //   total = 125
  EXPECT_EQ(neon_fn(&g_apk_ctx.host_env, g_apk_ctx.expected_thiz, 4, 0.5f), 125);

  // 5. Execute registered method that invokes the dynamically relocated host
  //    proxy trampoline (nandina_host_proxy_fma) AND calls back into JNIEnv via
  //    compiler-generated AAPCS64 CallIntMethodV.
  using ProxyFmaMethodFn = jint (*)(JNIEnv*, jobject, jint, jdouble, jdouble, jdouble);
  auto proxy_fma_fn = reinterpret_cast<ProxyFmaMethodFn>(g_apk_ctx.proxy_fma_trampoline);

  const jint factor = 7;
  const jdouble x = 3.5;
  const jdouble y = 4.0;
  const jdouble z = 1.25;
  const double expected_fma = std::fma(x, y, z);  // 15.25
  const jint expected_cb = factor * 100 + static_cast<jint>(expected_fma * 4.0);  // 761
  const jint expected_total = JNI_VERSION_1_6 + expected_cb + static_cast<jint>(expected_fma * 4.0);

  const jint actual_total =
      proxy_fma_fn(&g_apk_ctx.host_env, g_apk_ctx.expected_thiz, factor, x, y, z);
  EXPECT_EQ(actual_total, expected_total);

  EXPECT_EQ(g_apk_ctx.host_proxy_fma_calls, 1);
  EXPECT_DOUBLE_EQ(g_apk_ctx.observed_fma_a, x);
  EXPECT_DOUBLE_EQ(g_apk_ctx.observed_fma_b, y);
  EXPECT_DOUBLE_EQ(g_apk_ctx.observed_fma_c, z);

  EXPECT_EQ(g_apk_ctx.get_version_calls, 1);
  EXPECT_EQ(g_apk_ctx.get_method_shorty_calls, 1);
  EXPECT_EQ(g_apk_ctx.call_int_method_a_calls, 1);
  EXPECT_EQ(g_apk_ctx.observed_call_int_env, &g_apk_ctx.host_env);
  EXPECT_EQ(g_apk_ctx.observed_call_int_obj, g_apk_ctx.expected_thiz);
  EXPECT_EQ(g_apk_ctx.observed_call_int_mid, g_apk_ctx.expected_mid);
  EXPECT_EQ(g_apk_ctx.observed_cb_factor, factor);
  EXPECT_DOUBLE_EQ(g_apk_ctx.observed_cb_fma, expected_fma);

  // Confirm that guest methods compiled through lite_translator when not in
  // interpreter-only mode.
  if (!IsInterpreterOnlyEnv()) {
    const HostCodeAddr neon_code =
        TranslationCache::GetInstance()->GetHostCodePtr(g_apk_ctx.neon_guest_pc)->load();
    EXPECT_NE(neon_code, kEntryNotTranslated);
    EXPECT_NE(neon_code, kEntryInterpret);

    const HostCodeAddr proxy_code =
        TranslationCache::GetInstance()->GetHostCodePtr(g_apk_ctx.proxy_fma_guest_pc)->load();
    EXPECT_NE(proxy_code, kEntryNotTranslated);
    EXPECT_NE(proxy_code, kEntryInterpret);
  }

  // 6. Clean up translation cache, executable shadow pages, and ELF mapping.
  for (const ExecRange& range : exec_ranges) {
    TranslationCache::GetInstance()->InvalidateGuestRange(range.start, range.start + range.size);
    GuestMapShadow::GetInstance()->ClearExecutable(range.start, range.size);
  }
  if (map_max > map_min) {
    munmap(reinterpret_cast<void*>(map_min), map_max - map_min);
  }
  SetNativeBridgeRuntimeCallbacksForTesting(nullptr);
  ResetJavaVMForTesting();
#endif
}

}  // namespace
}  // namespace berberis
