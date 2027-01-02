// Minimal AOSP platform/bionic/reserved_signals.h shim for standalone NDK r27c
// Bionic builds (added via -idirafter so AOSP Soong uses the real Bionic header).
#ifndef NANDINA_SHIM_PLATFORM_BIONIC_RESERVED_SIGNALS_H_
#define NANDINA_SHIM_PLATFORM_BIONIC_RESERVED_SIGNALS_H_

#include <signal.h>

#ifndef __SIGRTMIN
#define __SIGRTMIN 32
#endif

#ifndef BIONIC_SIGNAL_PROFILER
#define BIONIC_SIGNAL_PROFILER (__SIGRTMIN + 5)
#endif

#endif  // NANDINA_SHIM_PLATFORM_BIONIC_RESERVED_SIGNALS_H_
