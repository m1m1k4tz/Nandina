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

#ifndef NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_BASE_FILE_H_
#define NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_BASE_FILE_H_

#include <fcntl.h>
#include <limits.h>
#include <unistd.h>

#include <cstdlib>
#include <string>

namespace android::base {

inline bool ReadFileToString(const std::string& path, std::string* content, bool = false) {
  content->clear();
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    return false;
  }
  char buf[4096];
  ssize_t n;
  while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
    content->append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return n == 0;
}

inline bool Realpath(const std::string& path, std::string* result) {
  char resolved[PATH_MAX];
  if (!::realpath(path.c_str(), resolved)) {
    return false;
  }
  *result = resolved;
  return true;
}

inline std::string Dirname(const std::string& path) {
  auto pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return ".";
  }
  if (pos == 0) {
    return "/";
  }
  return path.substr(0, pos);
}

inline std::string Basename(const std::string& path) {
  auto pos = path.find_last_of('/');
  if (pos == std::string::npos) {
    return path;
  }
  return path.substr(pos + 1);
}

inline std::string GetExecutablePath() {
  char buf[PATH_MAX];
  ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) {
    return "";
  }
  buf[n] = '\0';
  return std::string(buf);
}

inline std::string GetExecutableDirectory() {
  return Dirname(GetExecutablePath());
}

}  // namespace android::base

#endif  // NANDINA_CMAKE_ANDROID_SHIMS_ANDROID_BASE_FILE_H_
