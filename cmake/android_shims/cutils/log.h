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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_CUTILS_LOG_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_CUTILS_LOG_H_

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#if defined(__BIONIC__)
#include <android/log.h>
#define android_printLog(prio, tag, ...) __android_log_print((prio), (tag), __VA_ARGS__)
#else
enum android_LogPriority {
  ANDROID_LOG_UNKNOWN = 0,
  ANDROID_LOG_DEFAULT,
  ANDROID_LOG_VERBOSE,
  ANDROID_LOG_DEBUG,
  ANDROID_LOG_INFO,
  ANDROID_LOG_WARN,
  ANDROID_LOG_ERROR,
  ANDROID_LOG_FATAL,
  ANDROID_LOG_SILENT,
};

inline int android_printLog(int prio, const char* tag, const char* fmt, ...) {
  if (prio >= ANDROID_LOG_WARN) {
    std::fprintf(stderr, "[%s] ", tag ? tag : "nandina");
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fputc('\n', stderr);
  }
  return 0;
}
#endif

#ifndef LOG_TAG
#define LOG_TAG nullptr
#endif

#ifndef LOG_PRI
#define LOG_PRI(priority, tag, ...) android_printLog(priority, tag, __VA_ARGS__)
#endif

#define ALOGV(...) LOG_PRI(ANDROID_LOG_VERBOSE, LOG_TAG, __VA_ARGS__)
#define ALOGD(...) LOG_PRI(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#define ALOGI(...) LOG_PRI(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) LOG_PRI(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define ALOGE(...) LOG_PRI(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#define LOG_ALWAYS_FATAL(...)                                                  \
  do {                                                                         \
    std::fprintf(stderr, "FATAL [%s]: ", LOG_TAG ? LOG_TAG : "nandina");       \
    std::fprintf(stderr, __VA_ARGS__);                                         \
    std::fputc('\n', stderr);                                                  \
    std::abort();                                                              \
  } while (0)

#define LOG_ALWAYS_FATAL_IF(cond, ...)                                         \
  do {                                                                         \
    if (__builtin_expect(static_cast<bool>(cond), 0)) {                        \
      LOG_ALWAYS_FATAL(__VA_ARGS__);                                           \
    }                                                                          \
  } while (0)

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_CUTILS_LOG_H_
