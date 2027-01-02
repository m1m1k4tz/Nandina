// Minimal AOSP private/bionic_constants.h shim for standalone NDK r27c Bionic
// builds (added via -idirafter so AOSP Soong uses the real Bionic header).
#ifndef NANDINA_SHIM_PRIVATE_BIONIC_CONSTANTS_H_
#define NANDINA_SHIM_PRIVATE_BIONIC_CONSTANTS_H_

// Exact ShadowCallStack constants from AOSP bionic/libc/private/bionic_constants.h.
#ifndef SCS_SIZE
#define SCS_SIZE (8 * 1024)
#endif
#ifndef SCS_GUARD_REGION_SIZE
#define SCS_GUARD_REGION_SIZE (16 * 1024 * 1024)
#endif

#endif  // NANDINA_SHIM_PRIVATE_BIONIC_CONSTANTS_H_
