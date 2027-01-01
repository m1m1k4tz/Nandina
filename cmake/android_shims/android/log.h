#pragma once

#include <cstdarg>
#include <cstdio>
#include <cutils/log.h>

inline int __android_log_print(int prio, const char* tag, const char* fmt, ...) {
  (void)prio;
  (void)tag;
  (void)fmt;
  return 0;
}
