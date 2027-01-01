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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_SYS_SYSTEM_PROPERTIES_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_SYS_SYSTEM_PROPERTIES_H_

#include <cstdint>

#define PROP_NAME_MAX 32
#define PROP_VALUE_MAX 92

struct prop_info;

inline int __system_property_get(const char*, char* value) {
  if (value) {
    value[0] = '\0';
  }
  return 0;
}

inline const prop_info* __system_property_find(const char*) {
  return nullptr;
}

inline void __system_property_read_callback(
    const prop_info*,
    void (*)(void*, const char*, const char*, uint32_t),
    void*) {}

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_SYS_SYSTEM_PROPERTIES_H_
