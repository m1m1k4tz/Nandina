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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_PROCINFO_PROCESS_MAP_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_PROCINFO_PROCESS_MAP_H_

#include <sys/mman.h>
#include <sys/types.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace android {
namespace procinfo {

// Standalone host-Linux implementation of AOSP libprocinfo's ReadMapFile().
template <typename Callback>
inline bool ReadMapFile(const char* map_file, Callback callback) {
  FILE* fp = std::fopen(map_file, "r");
  if (fp == nullptr) {
    return false;
  }

  char line[1024];
  while (std::fgets(line, sizeof(line), fp) != nullptr) {
    unsigned long long start = 0;
    unsigned long long end = 0;
    unsigned long long pgoff = 0;
    unsigned long long inode = 0;
    unsigned int dev_major = 0;
    unsigned int dev_minor = 0;
    char perms[8] = {};
    int name_pos = 0;

    int matched = std::sscanf(line,
                              "%llx-%llx %7s %llx %x:%x %llu %n",
                              &start,
                              &end,
                              perms,
                              &pgoff,
                              &dev_major,
                              &dev_minor,
                              &inode,
                              &name_pos);
    if (matched < 7) {
      continue;
    }

    uint16_t flags = 0;
    if (perms[0] == 'r') flags |= PROT_READ;
    if (perms[1] == 'w') flags |= PROT_WRITE;
    if (perms[2] == 'x') flags |= PROT_EXEC;
    bool is_shared = (perms[3] == 's');

    const char* name = "";
    if (name_pos > 0) {
      char* p = line + name_pos;
      size_t len = std::strlen(p);
      while (len > 0 && (p[len - 1] == '\n' || p[len - 1] == '\r')) {
        p[--len] = '\0';
      }
      name = p;
    }

    callback(static_cast<uint64_t>(start),
             static_cast<uint64_t>(end),
             flags,
             static_cast<uint64_t>(pgoff),
             static_cast<ino_t>(inode),
             name,
             is_shared);
  }

  std::fclose(fp);
  return true;
}

}  // namespace procinfo
}  // namespace android

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_PROCINFO_PROCESS_MAP_H_
