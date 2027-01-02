// Minimal AOSP private/bionic_tls.h shim for standalone NDK r27c Bionic
// builds (added via -idirafter so AOSP Soong uses the real Bionic header).
#ifndef NANDINA_SHIM_PRIVATE_BIONIC_TLS_H_
#define NANDINA_SHIM_PRIVATE_BIONIC_TLS_H_

#include <stddef.h>

// Exact RISC-V64 Variant I TLS slot indices from AOSP
// bionic/libc/platform/bionic/tls_defines.h (tp points one past TCB end).
#if defined(__riscv)
#ifndef TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE
#define TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE (-10)
#endif
#ifndef TLS_SLOT_BIONIC_TLS
#define TLS_SLOT_BIONIC_TLS (-9)
#endif
#ifndef TLS_SLOT_DTV
#define TLS_SLOT_DTV (-8)
#endif
#ifndef TLS_SLOT_THREAD_ID
#define TLS_SLOT_THREAD_ID (-7)
#endif
#endif

struct libgen_buffers {
  char data[8192];
};

struct bionic_tls {
  void* padding[8];
  libgen_buffers* libgen_buffers_ptr;
};

#endif  // NANDINA_SHIM_PRIVATE_BIONIC_TLS_H_
