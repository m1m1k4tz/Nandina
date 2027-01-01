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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_FDSAN_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_FDSAN_H_

enum android_fdsan_error_level {
  ANDROID_FDSAN_ERROR_LEVEL_DISABLED = 0,
  ANDROID_FDSAN_ERROR_LEVEL_WARN_ONCE = 1,
  ANDROID_FDSAN_ERROR_LEVEL_WARN_ALWAYS = 2,
  ANDROID_FDSAN_ERROR_LEVEL_FATAL = 3,
};

inline enum android_fdsan_error_level android_fdsan_set_error_level(
    enum android_fdsan_error_level new_level) {
  return new_level;
}

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_FDSAN_H_
