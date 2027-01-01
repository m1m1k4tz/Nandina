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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_ZIPARCHIVE_ZIP_ARCHIVE_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_ZIPARCHIVE_ZIP_ARCHIVE_H_

#include <cstdint>
#include <string_view>

// Standalone host-Linux stub for AOSP libziparchive. On Android (Bionic/Soong),
// the real system/libziparchive header and library are linked instead.
typedef void* ZipArchiveHandle;

struct ZipEntry {
  uint32_t uncompressed_length = 0;
};

inline int32_t OpenArchive(const char* /* fileName */, ZipArchiveHandle* handle) {
  if (handle != nullptr) {
    *handle = nullptr;
  }
  return -1;
}

inline int32_t FindEntry(const ZipArchiveHandle /* archive */,
                         std::string_view /* entryName */,
                         ZipEntry* /* data */) {
  return -1;
}

inline int32_t ExtractEntryToFile(ZipArchiveHandle /* archive */,
                                  ZipEntry* /* entry */,
                                  int /* fd */) {
  return -1;
}

inline void CloseArchive(ZipArchiveHandle /* archive */) {}

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_ZIPARCHIVE_ZIP_ARCHIVE_H_
