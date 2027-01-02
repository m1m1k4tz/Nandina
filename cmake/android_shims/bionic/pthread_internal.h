// Minimal AOSP bionic/pthread_internal.h shim for standalone NDK r27c Bionic
// builds (added via -idirafter so AOSP Soong uses the real Bionic header).
#ifndef NANDINA_SHIM_BIONIC_PTHREAD_INTERNAL_H_
#define NANDINA_SHIM_BIONIC_PTHREAD_INTERNAL_H_

#include <sys/types.h>

struct bionic_tls;

// Minimal view used only by guest_thread.cc's optional glibc-host parking path.
struct pthread_internal_t {
  pthread_internal_t* next;
  pthread_internal_t* prev;
  pid_t tid;
  bionic_tls* bionic_tls;
};

#endif  // NANDINA_SHIM_BIONIC_PTHREAD_INTERNAL_H_
