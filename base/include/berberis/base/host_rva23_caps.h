/*
 * Copyright (C) 2026 The Android Open Source Project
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

#ifndef BERBERIS_BASE_HOST_RVA23_CAPS_H_
#define BERBERIS_BASE_HOST_RVA23_CAPS_H_

#include <cstdint>

namespace berberis {

// Compatibility facade over berberis::device_arch_info::Riscv64Capabilities
// (see device_arch_info/include/berberis/device_arch_info/riscv64/capabilities.h).
// New code should gate directly on device_arch_info::GetRiscv64Capabilities().
struct Rva23Caps {
  bool zicond = false;
  bool zfa = false;
  bool zvbb = false;
  bool zalasr = false;
  bool zvkned = false;
  bool zvknhb = false;
  bool zvbc = false;

  [[nodiscard]] constexpr uint32_t ToBitmask() const {
    uint32_t mask = 0;
    if (zicond) mask |= (1u << 0);
    if (zfa) mask |= (1u << 1);
    if (zvbb) mask |= (1u << 2);
    if (zalasr) mask |= (1u << 3);
    if (zvkned) mask |= (1u << 4);
    if (zvknhb) mask |= (1u << 5);
    if (zvbc) mask |= (1u << 6);
    return mask;
  }
};

[[nodiscard]] const Rva23Caps& HostRva23Caps();
[[nodiscard]] Rva23Caps ProbeHostRva23Caps();
void RefreshHostRva23CapsForTesting();

}  // namespace berberis

#endif  // BERBERIS_BASE_HOST_RVA23_CAPS_H_
