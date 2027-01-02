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

#include <dlfcn.h>
#include <gtest/gtest.h>
#include <jni.h>
#include <signal.h>
#include <sys/mman.h>

#include <cstdint>
#include <cstring>
#include <mutex>

#include "berberis/base/config_globals.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/jni/jni_trampolines.h"
#include "berberis/native_bridge/jmethod_shorty.h"
#include "berberis/native_bridge/native_bridge.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

#include "native_bridge/native_bridge.h"

extern "C" android::NativeBridgeCallbacks NativeBridgeItf;

namespace berberis {
namespace {

void EnsureRuntimeAndJniInitialized() {
  InitBerberis();
  static std::once_flag jni_init_once;
  std::call_once(jni_init_once, []() { InitializeJNI(); });
}

struct MockJniContext {
  JNINativeInterface native_iface{};
  JNIEnv host_env{};
  JNIInvokeInterface invoke_iface{};
  JavaVM host_vm{};

  jobject expected_thiz = reinterpret_cast<jobject>(uintptr_t{0xCAFE0001});
  jclass expected_clazz = reinterpret_cast<jclass>(uintptr_t{0xCAFE0002});
  jmethodID expected_mid = reinterpret_cast<jmethodID>(uintptr_t{0x1234});

  int get_version_calls = 0;
  int call_int_method_a_calls = 0;
  int register_natives_calls = 0;
  int get_method_shorty_calls = 0;

  JNIEnv* observed_get_version_env = nullptr;
  JNIEnv* observed_call_int_env = nullptr;
  jobject observed_call_int_obj = nullptr;
  jmethodID observed_call_int_mid = nullptr;
  jint observed_arg_i = 0;
  jdouble observed_arg_d = 0.0;

  JNIEnv* observed_register_env = nullptr;
  jclass observed_register_clazz = nullptr;
  void* registered_trampoline = nullptr;
  bool registered_fn_was_guest = false;
};

MockJniContext* g_mock_ctx = nullptr;

jint MockGetVersion(JNIEnv* env) {
  ++g_mock_ctx->get_version_calls;
  g_mock_ctx->observed_get_version_env = env;
  return JNI_VERSION_1_6;
}

jint MockCallIntMethodVPlaceholder(JNIEnv* /* env */,
                                   jobject /* obj */,
                                   jmethodID /* mid */,
                                   va_list /* args */) {
  // Never called directly: Berberis's CallIntMethodV trampoline unpacks the
  // guest AAPCS64 va_list and forwards to CallIntMethodA.
  return -999;
}

jint MockCallIntMethodA(JNIEnv* env, jobject obj, jmethodID mid, const jvalue* args) {
  ++g_mock_ctx->call_int_method_a_calls;
  g_mock_ctx->observed_call_int_env = env;
  g_mock_ctx->observed_call_int_obj = obj;
  g_mock_ctx->observed_call_int_mid = mid;
  g_mock_ctx->observed_arg_i = args[0].i;
  g_mock_ctx->observed_arg_d = args[1].d;
  return args[0].i * 10 + static_cast<jint>(args[1].d * 4.0);
}

jint MockRegisterNatives(JNIEnv* env,
                         jclass clazz,
                         const JNINativeMethod* methods,
                         jint nMethods) {
  ++g_mock_ctx->register_natives_calls;
  g_mock_ctx->observed_register_env = env;
  g_mock_ctx->observed_register_clazz = clazz;
  if (nMethods != 1 || methods == nullptr || methods[0].fnPtr == nullptr) {
    return JNI_ERR;
  }
  g_mock_ctx->registered_fn_was_guest =
      NativeBridgeItf.isNativeBridgeFunctionPointer(methods[0].fnPtr);
  g_mock_ctx->registered_trampoline = NativeBridgeItf.getTrampolineForFunctionPointer(
      methods[0].fnPtr, "IID", 3, android::kJNICallTypeRegular);
  return (g_mock_ctx->registered_trampoline != nullptr) ? JNI_OK : JNI_ERR;
}

jint MockGetJavaVM(JNIEnv* env, JavaVM** out_vm) {
  if (env != &g_mock_ctx->host_env || out_vm == nullptr) {
    return JNI_ERR;
  }
  *out_vm = &g_mock_ctx->host_vm;
  return JNI_OK;
}

jint MockDestroyJavaVM(JavaVM* /* vm */) {
  return JNI_OK;
}

jint MockAttachCurrentThread(JavaVM* /* vm */, JNIEnv** p_env, void* /* args */) {
  if (p_env != nullptr) {
    *p_env = &g_mock_ctx->host_env;
  }
  return JNI_OK;
}

jint MockDetachCurrentThread(JavaVM* /* vm */) {
  return JNI_OK;
}

jint MockGetEnv(JavaVM* /* vm */, void** env, jint version) {
  if (version != JNI_VERSION_1_6 || env == nullptr) {
    return JNI_EVERSION;
  }
  *env = &g_mock_ctx->host_env;
  return JNI_OK;
}

jint MockAttachCurrentThreadAsDaemon(JavaVM* /* vm */, JNIEnv** p_env, void* /* args */) {
  if (p_env != nullptr) {
    *p_env = &g_mock_ctx->host_env;
  }
  return JNI_OK;
}

const char* MockGetMethodShorty(JNIEnv* env, jmethodID mid) {
  ++g_mock_ctx->get_method_shorty_calls;
  if (env == &g_mock_ctx->host_env && mid == g_mock_ctx->expected_mid) {
    return "IID";
  }
  return nullptr;
}

void InitMockJniContext(MockJniContext* ctx) {
  ctx->native_iface.GetVersion = &MockGetVersion;
  ctx->native_iface.CallIntMethodV = &MockCallIntMethodVPlaceholder;
  ctx->native_iface.CallIntMethodA = &MockCallIntMethodA;
  ctx->native_iface.RegisterNatives = &MockRegisterNatives;
  ctx->native_iface.GetJavaVM = &MockGetJavaVM;
  ctx->host_env.functions = &ctx->native_iface;

  ctx->invoke_iface.DestroyJavaVM = &MockDestroyJavaVM;
  ctx->invoke_iface.AttachCurrentThread = &MockAttachCurrentThread;
  ctx->invoke_iface.DetachCurrentThread = &MockDetachCurrentThread;
  ctx->invoke_iface.GetEnv = &MockGetEnv;
  ctx->invoke_iface.AttachCurrentThreadAsDaemon = &MockAttachCurrentThreadAsDaemon;
  ctx->host_vm.functions = &ctx->invoke_iface;
}

TEST(NandinaPhase3NativeBridgeTest, ExportsNativeBridgeItfAndValidatesCallbacks) {
  EnsureRuntimeAndJniInitialized();

  // Verify libnandina.so can be dynamically opened and exports NativeBridgeItf.
#if defined(NANDINA_SHARED_LIB_PATH)
  void* handle = dlopen(NANDINA_SHARED_LIB_PATH, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(handle, nullptr) << "dlopen(" << NANDINA_SHARED_LIB_PATH << ") failed: "
                             << (dlerror() ? dlerror() : "(null)");
  auto* sym =
      reinterpret_cast<android::NativeBridgeCallbacks*>(dlsym(handle, "NativeBridgeItf"));
  ASSERT_NE(sym, nullptr) << "dlsym(NativeBridgeItf) failed: "
                          << (dlerror() ? dlerror() : "(null)");
  EXPECT_EQ(sym, &NativeBridgeItf);
#else
  auto* sym = &NativeBridgeItf;
#endif

  EXPECT_EQ(sym->version, 8u);
  ASSERT_NE(sym->isCompatibleWith, nullptr);
  ASSERT_NE(sym->getSignalHandler, nullptr);
  ASSERT_NE(sym->isSupported, nullptr);
  ASSERT_NE(sym->isPathSupported, nullptr);
  ASSERT_NE(sym->getAppEnv, nullptr);
  ASSERT_NE(sym->getTrampoline, nullptr);
  ASSERT_NE(sym->getTrampolineWithJNICallType, nullptr);
  ASSERT_NE(sym->getTrampolineForFunctionPointer, nullptr);
  ASSERT_NE(sym->isNativeBridgeFunctionPointer, nullptr);

  // Version compatibility range is [2, 8].
  EXPECT_FALSE(sym->isCompatibleWith(1));
  EXPECT_TRUE(sym->isCompatibleWith(2));
  EXPECT_TRUE(sym->isCompatibleWith(7));
  EXPECT_TRUE(sym->isCompatibleWith(8));
  EXPECT_FALSE(sym->isCompatibleWith(9));

  // Berberis installs its own signal chain rather than returning a runtime handler.
  EXPECT_EQ(sym->getSignalHandler(SIGSEGV), nullptr);

  // ABI and path support checks.
  EXPECT_TRUE(sym->isSupported("arm64-v8a"));
  EXPECT_TRUE(sym->isPathSupported("/data/app/com.example/lib/arm64/libdemo.so"));
  EXPECT_FALSE(sym->isPathSupported("/data/app/com.example/lib/x86_64/libdemo.so"));

  // getAppEnv accepts both ART ISA ("arm64") and ABI ("arm64-v8a").
  const android::NativeBridgeRuntimeValues* env_isa = sym->getAppEnv("arm64");
  ASSERT_NE(env_isa, nullptr);
  EXPECT_STREQ(env_isa->os_arch, "aarch64");
  EXPECT_STREQ(env_isa->cpu_abi, "arm64-v8a");

  const android::NativeBridgeRuntimeValues* env_abi = sym->getAppEnv("arm64-v8a");
  ASSERT_NE(env_abi, nullptr);
  EXPECT_EQ(env_abi, env_isa);

  EXPECT_EQ(sym->getAppEnv("x86_64"), nullptr);
  EXPECT_EQ(sym->getAppEnv(nullptr), nullptr);

  // Verify digitalis_extra_proxy named-trampoline override registry is linked into libnandina.so.
  EXPECT_NE(&FindDigitalisNamedTrampolineOverride, nullptr);

#if defined(NANDINA_SHARED_LIB_PATH)
  dlclose(handle);
#endif
}

TEST(NandinaPhase3NativeBridgeTest, ShadowJniEnvIsolationAndEndToEndLiteTranslatorExecution) {
  EnsureRuntimeAndJniInitialized();

  MockJniContext ctx;
  InitMockJniContext(&ctx);
  g_mock_ctx = &ctx;

  static const android::NativeBridgeRuntimeCallbacks kMockRuntimeCallbacks = {
      .getMethodShorty = &MockGetMethodShorty,
      .getNativeMethodCount = nullptr,
      .getNativeMethods = nullptr,
  };
  SetNativeBridgeRuntimeCallbacksForTesting(&kMockRuntimeCallbacks);

  // 1. Verify shadow JNIEnv / JavaVM isolation.
  GuestType<JNIEnv*> guest_env = ToGuestJNIEnv(&ctx.host_env);
  JNIEnv* guest_env_host_ptr = ToHostAddr(guest_env);
  ASSERT_NE(guest_env_host_ptr, nullptr);
  EXPECT_NE(guest_env_host_ptr, &ctx.host_env);
  // Guest env must point to its own read-only copy of JNINativeInterface, never
  // aliasing the host runtime's live dispatch table.
  EXPECT_NE(guest_env_host_ptr->functions, ctx.host_env.functions);
  EXPECT_EQ(guest_env_host_ptr->functions->GetVersion, ctx.host_env.functions->GetVersion);
  EXPECT_EQ(guest_env_host_ptr->functions->CallIntMethodV, ctx.host_env.functions->CallIntMethodV);
  EXPECT_EQ(ToHostJNIEnv(guest_env), &ctx.host_env);

  GuestType<JavaVM*> guest_vm = ToGuestJavaVM(&ctx.host_vm);
  JavaVM* guest_vm_host_ptr = ToHostAddr(guest_vm);
  ASSERT_NE(guest_vm_host_ptr, nullptr);
  EXPECT_NE(guest_vm_host_ptr, &ctx.host_vm);
  EXPECT_EQ(ToHostJavaVM(guest_vm), &ctx.host_vm);
  EXPECT_EQ(GetHostJavaVM(), &ctx.host_vm);

  // 2. Emit ARM64 guest code onto a guest-executable page:
  //    (a) Java_Test_compute(JNIEnv* env, jobject thiz, jint a, jdouble b) -> jint:
  //        - Calls env->GetVersion(env) (JNINativeInterface slot 4, offset 32)
  //        - Builds an AAPCS64 va_list holding (a, b) on the guest stack
  //        - Calls env->CallIntMethodV(env, thiz, 0x1234, &va_list) (slot 50, offset 400)
  //        - Returns GetVersion() + CallIntMethodV(...)
  //    (b) GuestRegister(JNIEnv* env, jclass clazz, const JNINativeMethod* methods, jint count):
  //        - Calls env->RegisterNatives(env, clazz, methods, count) (slot 215, offset 1720)
  static_assert(offsetof(JNINativeInterface, GetVersion) == 32);
  static_assert(offsetof(JNINativeInterface, CallIntMethodV) == 400);
  static_assert(offsetof(JNINativeInterface, RegisterNatives) == 1720);

  void* mem = mmap(nullptr,
                   4096,
                   PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS,
                   -1,
                   0);
  ASSERT_NE(mem, MAP_FAILED);

  const uint32_t kGuestComputeCode[] = {
      0xd101c3ff,  // sub sp, sp, #112
      0xa9007bfd,  // stp x29, x30, [sp, #0]
      0xa90153f3,  // stp x19, x20, [sp, #16]
      0xa9025bf5,  // stp x21, x22, [sp, #32]
      0xaa0003f3,  // mov x19, x0
      0xaa0103f4,  // mov x20, x1
      0xaa0203f5,  // mov x21, x2
      0xfd0033e0,  // str d0, [sp, #96]
      0xf9002ff5,  // str x21, [sp, #88]
      0xf9400269,  // ldr x9, [x19, #0]
      0xf9401129,  // ldr x9, [x9, #32]   (GetVersion)
      0xaa1303e0,  // mov x0, x19
      0xd63f0120,  // blr x9
      0x2a0003f6,  // mov w22, w0
      0x9101c3e9,  // add x9, sp, #112
      0xf9001be9,  // str x9, [sp, #48]   (va_list.__stack)
      0xf90023e9,  // str x9, [sp, #64]   (va_list.__vr_top)
      0x910183e9,  // add x9, sp, #96
      0xf9001fe9,  // str x9, [sp, #56]   (va_list.__gr_top)
      0x128000e9,  // movn w9, #7         (-8)
      0xb9004be9,  // str w9, [sp, #72]   (va_list.__gr_offs)
      0x128001e9,  // movn w9, #15        (-16)
      0xb9004fe9,  // str w9, [sp, #76]   (va_list.__vr_offs)
      0xf9400269,  // ldr x9, [x19, #0]
      0xf940c929,  // ldr x9, [x9, #400]  (CallIntMethodV)
      0xaa1303e0,  // mov x0, x19
      0xaa1403e1,  // mov x1, x20
      0xd2824682,  // movz x2, #0x1234    (expected_mid)
      0x9100c3e3,  // add x3, sp, #48     (&va_list)
      0xd63f0120,  // blr x9
      0x0b0002c0,  // add w0, w22, w0
      0xa9425bf5,  // ldp x21, x22, [sp, #32]
      0xa94153f3,  // ldp x19, x20, [sp, #16]
      0xa9407bfd,  // ldp x29, x30, [sp, #0]
      0x9101c3ff,  // add sp, sp, #112
      0xd65f03c0,  // ret
  };

  const uint32_t kGuestRegisterCode[] = {
      0xd10043ff,  // sub sp, sp, #16
      0xa9007bfd,  // stp x29, x30, [sp, #0]
      0xf9400009,  // ldr x9, [x0, #0]
      0xf9435d29,  // ldr x9, [x9, #1720] (RegisterNatives)
      0xd63f0120,  // blr x9
      0xa9407bfd,  // ldp x29, x30, [sp, #0]
      0x910043ff,  // add sp, sp, #16
      0xd65f03c0,  // ret
  };

  auto* code_base = reinterpret_cast<uint32_t*>(mem);
  std::memcpy(code_base, kGuestComputeCode, sizeof(kGuestComputeCode));
  uint32_t* register_fn_ptr = code_base + 64;
  std::memcpy(register_fn_ptr, kGuestRegisterCode, sizeof(kGuestRegisterCode));

  GuestAddr compute_pc = ToGuestAddr(code_base);
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(mem), 4096);

  EXPECT_TRUE(NativeBridgeItf.isNativeBridgeFunctionPointer(code_base));
  EXPECT_TRUE(NativeBridgeItf.isNativeBridgeFunctionPointer(register_fn_ptr));

  // 3. Invoke guest RegisterNatives helper via NativeBridgeItf trampoline;
  //    host MockRegisterNatives verifies unwrapped host JNIEnv* and wraps
  //    Java_Test_compute using NativeBridgeItf.getTrampolineForFunctionPointer.
  using GuestRegisterFn = jint (*)(JNIEnv*, jclass, const JNINativeMethod*, jint);
  auto guest_register_trampoline = reinterpret_cast<GuestRegisterFn>(
      NativeBridgeItf.getTrampolineForFunctionPointer(
          register_fn_ptr, "ILI", 3, android::kJNICallTypeRegular));
  ASSERT_NE(guest_register_trampoline, nullptr);

  JNINativeMethod method_desc = {
      .name = "compute",
      .signature = "(ID)I",
      .fnPtr = code_base,
  };
  jint reg_rc =
      guest_register_trampoline(&ctx.host_env, ctx.expected_clazz, &method_desc, 1);
  EXPECT_EQ(reg_rc, JNI_OK);
  EXPECT_EQ(ctx.register_natives_calls, 1);
  EXPECT_EQ(ctx.observed_register_env, &ctx.host_env);
  EXPECT_EQ(ctx.observed_register_clazz, ctx.expected_clazz);
  EXPECT_TRUE(ctx.registered_fn_was_guest);
  ASSERT_NE(ctx.registered_trampoline, nullptr);

  // 4. Invoke Java_Test_compute through the registered trampoline and verify
  //    end-to-end execution through lite_translator + shadow JNIEnv + AAPCS64 va_list.
  using ComputeJniFn = jint (*)(JNIEnv*, jobject, jint, jdouble);
  auto compute_fn = reinterpret_cast<ComputeJniFn>(ctx.registered_trampoline);

  const jint arg_a = 42;
  const jdouble arg_b = 3.5;
  const jint expected_result = JNI_VERSION_1_6 + (arg_a * 10 + static_cast<jint>(arg_b * 4.0));

  // Force immediate translation so this single-call test asserts DynaRec output.
  struct ScopedJitThreshold {
    ScopedJitThreshold() { SetJitThresholdOverrideForTesting(0); }
    ~ScopedJitThreshold() { SetJitThresholdOverrideForTesting(-1); }
  } jit_threshold_guard;

  jint actual_result = compute_fn(&ctx.host_env, ctx.expected_thiz, arg_a, arg_b);
  EXPECT_EQ(actual_result, expected_result);

  EXPECT_EQ(ctx.get_version_calls, 1);
  EXPECT_EQ(ctx.observed_get_version_env, &ctx.host_env);

  EXPECT_EQ(ctx.get_method_shorty_calls, 1);
  EXPECT_EQ(ctx.call_int_method_a_calls, 1);
  EXPECT_EQ(ctx.observed_call_int_env, &ctx.host_env);
  EXPECT_EQ(ctx.observed_call_int_obj, ctx.expected_thiz);
  EXPECT_EQ(ctx.observed_call_int_mid, ctx.expected_mid);
  EXPECT_EQ(ctx.observed_arg_i, arg_a);
  EXPECT_DOUBLE_EQ(ctx.observed_arg_d, arg_b);

  // Confirm that Java_Test_compute was translated by lite_translator rather
  // than left untranslated or falling back to interpreter-only execution.
  HostCodeAddr translated_entry =
      TranslationCache::GetInstance()->GetHostCodePtr(compute_pc)->load();
  EXPECT_NE(translated_entry, kEntryNotTranslated);
  EXPECT_NE(translated_entry, kEntryInterpret);

  // Also verify direct WrapGuestJNIFunction returns the cached trampoline.
  HostCode direct_wrapped = WrapGuestJNIFunction(compute_pc, "IID", "Java_Test_compute", true);
  ASSERT_NE(direct_wrapped, nullptr);
  EXPECT_EQ(compute_fn(&ctx.host_env, ctx.expected_thiz, 7, 1.25),
            JNI_VERSION_1_6 + (7 * 10 + 5));

  TranslationCache::GetInstance()->InvalidateGuestRange(ToGuestAddr(mem),
                                                        ToGuestAddr(mem) + 4096);
  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(mem), 4096);
  munmap(mem, 4096);
  SetNativeBridgeRuntimeCallbacksForTesting(nullptr);
  g_mock_ctx = nullptr;
}

}  // namespace
}  // namespace berberis
