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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_BASE_STRINGPRINTF_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_BASE_STRINGPRINTF_H_

#include <cstdarg>
#include <cstdio>
#include <string>

namespace android::base {

inline void StringAppendV(std::string* dst, const char* format, va_list ap) {
  va_list ap_copy;
  va_copy(ap_copy, ap);
  int len = std::vsnprintf(nullptr, 0, format, ap_copy);
  va_end(ap_copy);
  if (len <= 0) {
    return;
  }
  size_t old_size = dst->size();
  dst->resize(old_size + static_cast<size_t>(len));
  std::vsnprintf(dst->data() + old_size, static_cast<size_t>(len) + 1, format, ap);
}

inline std::string StringPrintf(const char* fmt, ...) {
  std::string result;
  va_list ap;
  va_start(ap, fmt);
  StringAppendV(&result, fmt, ap);
  va_end(ap);
  return result;
}

inline void StringAppendF(std::string* dst, const char* format, ...) {
  va_list ap;
  va_start(ap, format);
  StringAppendV(dst, format, ap);
  va_end(ap);
}

}  // namespace android::base

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_BASE_STRINGPRINTF_H_
