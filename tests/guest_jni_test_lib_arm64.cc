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

// Freestanding AArch64 (arm64-v8a) dynamic shared library (.so) used by
// tests/nandina_phase4_dynamic_apk_sim_test.cc to prove end-to-end APK-style
// NativeBridge execution on riscv64:
//   - Real ELF ET_DYN relocations (R_AARCH64_RELATIVE + R_AARCH64_JUMP_SLOT /
//     R_AARCH64_GLOB_DAT)
//   - Imported unresolved host proxy symbol (nandina_host_proxy_fma)
//   - Exported JNI_OnLoad -> JavaVM::GetEnv -> JNIEnv::FindClass ->
//     JNIEnv::RegisterNatives
//   - 128-bit AArch64 NEON integer + floating-point SIMD math
//   - Compiler-generated AAPCS64 variadic CallIntMethodV callback into JNIEnv
//
// Compiled with:
//   -O2 -shared -fPIC -nostdlib -fno-exceptions -fno-rtti -fno-builtin
// Zero dependency on Android /system/bin/linker64 or guest libc.so.

#include <arm_neon.h>
#include <jni.h>
#include <stdarg.h>
#include <stdint.h>

extern "C" {
// Intentionally unresolved external symbol in this guest .so. The test loader
// resolves its R_AARCH64_JUMP_SLOT / R_AARCH64_GLOB_DAT GOT entry to a
// berberis::WrapHostFunction trampoline on the riscv64 host.
double nandina_host_proxy_fma(double a, double b, double c);
}

namespace {

constexpr uintptr_t kCallbackMethodIdValue = 0x4242U;

__attribute__((noinline)) jint InvokeCallIntMethodVariadic(JNIEnv* env,
                                                           jobject obj,
                                                           jmethodID mid,
                                                           ...) {
  va_list ap;
  va_start(ap, mid);
  jint result = env->CallIntMethodV(obj, mid, ap);
  va_end(ap);
  return result;
}

jint NativeNeonDotAndScale(JNIEnv* env, jobject thiz, jint seed, jfloat scale) {
  (void)env;
  (void)thiz;

  const uint32_t s = static_cast<uint32_t>(seed);

  // Build 128-bit NEON vectors via lane sets to avoid any implicit memcpy
  // libcalls under -nostdlib.
  uint32x4_t a = vdupq_n_u32(s);
  a = vsetq_lane_u32(s + 1U, a, 1);
  a = vsetq_lane_u32(s + 2U, a, 2);
  a = vsetq_lane_u32(s + 3U, a, 3);

  uint32x4_t b = vdupq_n_u32(2U);
  b = vsetq_lane_u32(3U, b, 1);
  b = vsetq_lane_u32(4U, b, 2);
  b = vsetq_lane_u32(5U, b, 3);

  // Integer 128-bit NEON multiply + add: lane k = (s + k) * (k + 2) + (s + k).
  uint32x4_t prod = vmulq_u32(a, b);
  uint32x4_t shifted = vaddq_u32(prod, a);

  const uint32_t int_sum = vgetq_lane_u32(shifted, 0) + vgetq_lane_u32(shifted, 1) +
                           vgetq_lane_u32(shifted, 2) + vgetq_lane_u32(shifted, 3);

  // Floating-point 128-bit NEON convert + fused multiply-add.
  float32x4_t fa = vcvtq_f32_u32(a);
  float32x4_t fb = vdupq_n_f32(scale);
  float32x4_t fc = vdupq_n_f32(1.0f);
  fc = vsetq_lane_f32(2.0f, fc, 1);
  fc = vsetq_lane_f32(3.0f, fc, 2);
  fc = vsetq_lane_f32(4.0f, fc, 3);

  float32x4_t fma_vec = vfmaq_f32(fc, fa, fb);
  const float float_sum = vgetq_lane_f32(fma_vec, 0) + vgetq_lane_f32(fma_vec, 1) +
                          vgetq_lane_f32(fma_vec, 2) + vgetq_lane_f32(fma_vec, 3);

  return static_cast<jint>(int_sum) + static_cast<jint>(float_sum);
}

jint NativeHostProxyFmaAndCallback(JNIEnv* env,
                                   jobject thiz,
                                   jint factor,
                                   jdouble x,
                                   jdouble y,
                                   jdouble z) {
  // 1. Call imported host proxy trampoline via AArch64 PLT/GOT relocation.
  const double fma_val = nandina_host_proxy_fma(x, y, z);

  // 2. Call shadow JNIEnv::GetVersion().
  const jint version = env->GetVersion();

  // 3. Call back into JNIEnv::CallIntMethodV using real compiler-generated
  //    AAPCS64 va_list marshalling with (jint, jdouble).
  const jmethodID mid = reinterpret_cast<jmethodID>(kCallbackMethodIdValue);
  const jint callback_res = InvokeCallIntMethodVariadic(env, thiz, mid, factor, fma_val);

  return version + callback_res + static_cast<jint>(fma_val * 4.0);
}

// File-scope static table exercises R_AARCH64_RELATIVE relocations in .rela.dyn
// without requiring C++ local-static guard helpers (__cxa_guard_acquire).
const JNINativeMethod kNativeMethods[2] = {
    {
        "nativeNeonDotAndScale",
        "(IF)I",
        reinterpret_cast<void*>(&NativeNeonDotAndScale),
    },
    {
        "nativeHostProxyFmaAndCallback",
        "(IDDD)I",
        reinterpret_cast<void*>(&NativeHostProxyFmaAndCallback),
    },
};

}  // namespace

extern "C" __attribute__((visibility("default"))) jint JNI_OnLoad(JavaVM* vm, void* reserved) {
  (void)reserved;
  if (vm == nullptr) {
    return JNI_ERR;
  }

  void* raw_env = nullptr;
  if (vm->GetEnv(&raw_env, JNI_VERSION_1_6) != JNI_OK || raw_env == nullptr) {
    return JNI_ERR;
  }
  JNIEnv* env = static_cast<JNIEnv*>(raw_env);

  jclass clazz = env->FindClass("com/nandina/DynamicApkSim");
  if (clazz == nullptr) {
    return JNI_ERR;
  }

  if (env->RegisterNatives(clazz, kNativeMethods, 2) != JNI_OK) {
    return JNI_ERR;
  }

  return JNI_VERSION_1_6;
}
