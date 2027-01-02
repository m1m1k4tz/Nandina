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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_REGISTER_CACHE_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_REGISTER_CACHE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "berberis/assembler/rv64i.h"
#include "berberis/base/checks.h"
#include "berberis/guest_state/guest_state_arch.h"

namespace berberis {

// Single-pass RV64 register manager for ARM64 -> RV64 lite translation.
//
// Locked RV64 register map (see AGENTS.md):
//   fp (s0)        : ThreadState* (pinned across regions)
//   s1             : Cached guest TPIDR_EL0 (write-through on MSR TPIDR_EL0)
//   s8, s9, s10    : Dedicated register-held deferred ("lazy") NZCV state (op, lhs, rhs)
//   s11            : Guest insn_addr handoff register across regions
//   t6             : Assembler / dispatch / recovery scratch
//   t0..t5         : Fixed 6-register scratch pool (never evicted/allocated to cache)
//   a0..a7, s2..s7 : 14-register LRU cache for ARM64 X0..X30 and SP (guest idx 31)
class Rv64RegisterCache {
 public:
  using Asm = rv64::Assembler;
  using HostReg = Asm::Register;

  static constexpr HostReg kStateReg = Asm::fp;
  static constexpr HostReg kTpidrReg = Asm::s1;
  static constexpr HostReg kLazyFlagOpReg = Asm::s8;
  static constexpr HostReg kLazyFlagLhsReg = Asm::s9;
  static constexpr HostReg kLazyFlagRhsReg = Asm::s10;
  static constexpr HostReg kInsnAddrReg = Asm::s11;
  static constexpr HostReg kScratchReg = Asm::t6;

  static constexpr uint8_t kGuestSpIndex = 31;
  static constexpr uint8_t kNumGuestSlots = 32;  // 0..30 = X0..X30, 31 = SP
  static constexpr size_t kNumTempRegs = 6;
  static constexpr size_t kBaseCacheRegs = 14;
  static constexpr size_t kNumCacheRegs = 16;  // 14 base + 2 flag-idle (s9, s10)

  struct SavedEntry {
    uint8_t guest_idx;
    HostReg host_reg;
    bool dirty;
  };

  Rv64RegisterCache(Asm* as, bool enable_reg_mapping)
      : as_(as), enable_reg_mapping_(enable_reg_mapping) {
    ResetState();
  }

  static int32_t GuestSlotOffset(uint8_t guest_idx) {
    CHECK_LT(guest_idx, kNumGuestSlots);
    if (guest_idx == kGuestSpIndex) {
      return static_cast<int32_t>(offsetof(ThreadState, cpu.sp));
    }
    return static_cast<int32_t>(offsetof(ThreadState, cpu.x) +
                                static_cast<size_t>(guest_idx) * sizeof(uint64_t));
  }

  bool reg_mapping_enabled() const { return enable_reg_mapping_; }

  // Scratch pool management (t0..t5).
  HostReg AllocTemp() {
    for (size_t i = 0; i < kNumTempRegs; ++i) {
      if ((temp_in_use_mask_ & (1u << i)) == 0) {
        temp_in_use_mask_ |= (1u << i);
        temp_zext32_mask_ &= ~(1u << i);
        return kTempRegs[i];
      }
    }
    FATAL("RV64 6-register scratch pool exhausted");
  }

  void FreeTemp(HostReg reg) {
    for (size_t i = 0; i < kNumTempRegs; ++i) {
      if (kTempRegs[i] == reg) {
        temp_in_use_mask_ &= ~(1u << i);
        temp_zext32_mask_ &= ~(1u << i);
        return;
      }
    }
  }

  bool IsTemp(HostReg reg) const {
    for (size_t i = 0; i < kNumTempRegs; ++i) {
      if (kTempRegs[i] == reg) {
        return true;
      }
    }
    return false;
  }

  void ResetTemps() {
    temp_in_use_mask_ = 0;
    temp_zext32_mask_ = 0;
  }

  void MarkHostRegZext32(HostReg reg) {
    for (size_t i = 0; i < kNumTempRegs; ++i) {
      if (kTempRegs[i] == reg) {
        temp_zext32_mask_ |= (1u << i);
        return;
      }
    }
    if (!enable_reg_mapping_) {
      return;
    }
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (kCacheRegs[i] == reg && entries_[i].guest_idx != kInvalidGuest) {
        entries_[i].zext32 = true;
        return;
      }
    }
  }

  void ClearHostRegZext32(HostReg reg) {
    for (size_t i = 0; i < kNumTempRegs; ++i) {
      if (kTempRegs[i] == reg) {
        temp_zext32_mask_ &= ~(1u << i);
        return;
      }
    }
    if (!enable_reg_mapping_) {
      return;
    }
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (kCacheRegs[i] == reg && entries_[i].guest_idx != kInvalidGuest) {
        entries_[i].zext32 = false;
        return;
      }
    }
  }

  bool IsHostRegZext32(HostReg reg) const {
    if (reg == Asm::zero) {
      return true;
    }
    for (size_t i = 0; i < kNumTempRegs; ++i) {
      if (kTempRegs[i] == reg) {
        return (temp_zext32_mask_ & (1u << i)) != 0;
      }
    }
    if (!enable_reg_mapping_) {
      return false;
    }
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (kCacheRegs[i] == reg && entries_[i].guest_idx != kInvalidGuest) {
        return entries_[i].zext32;
      }
    }
    return false;
  }

  bool IsGuestCached(uint8_t guest_idx) const {
    return enable_reg_mapping_ && FindCacheSlot(guest_idx) >= 0;
  }

  // Returns a host register holding guest X0..X30 or SP (idx 31).
  // When reg mapping is disabled, loads into a scratch temp register.
  HostReg GetForRead(uint8_t guest_idx) {
    CHECK_LT(guest_idx, kNumGuestSlots);
    if (!enable_reg_mapping_) {
      HostReg tmp = AllocTemp();
      as_->Ld(tmp, {.base = kStateReg, .disp = GuestSlotOffset(guest_idx)});
      return tmp;
    }
    int slot = FindCacheSlot(guest_idx);
    if (slot >= 0) {
      entries_[slot].last_use = ++clock_;
      return kCacheRegs[slot];
    }
    int victim = AllocCacheSlot();
    entries_[victim].guest_idx = guest_idx;
    entries_[victim].dirty = false;
    entries_[victim].zext32 = false;
    entries_[victim].last_use = ++clock_;
    as_->Ld(kCacheRegs[victim], {.base = kStateReg, .disp = GuestSlotOffset(guest_idx)});
    return kCacheRegs[victim];
  }

  // Writes `value` into guest X0..X30 or SP (idx 31).
  void SetGuestReg(uint8_t guest_idx, HostReg value) {
    CHECK_LT(guest_idx, kNumGuestSlots);
    if (!enable_reg_mapping_) {
      as_->Sd(value, {.base = kStateReg, .disp = GuestSlotOffset(guest_idx)});
      return;
    }
    const bool zext = IsHostRegZext32(value);
    int slot = FindCacheSlot(guest_idx);
    if (slot < 0) {
      slot = AllocCacheSlot();
      entries_[slot].guest_idx = guest_idx;
    }
    entries_[slot].dirty = true;
    entries_[slot].zext32 = zext;
    entries_[slot].last_use = ++clock_;
    HostReg dst = kCacheRegs[slot];
    if (dst != value) {
      as_->Mv(dst, value);
    }
  }

  // Returns a cached host register for writing directly (avoids loading old value).
  HostReg AcquireForWrite(uint8_t guest_idx) {
    CHECK_LT(guest_idx, kNumGuestSlots);
    CHECK(enable_reg_mapping_);
    int slot = FindCacheSlot(guest_idx);
    if (slot < 0) {
      slot = AllocCacheSlot();
      entries_[slot].guest_idx = guest_idx;
    }
    entries_[slot].dirty = true;
    entries_[slot].zext32 = false;
    entries_[slot].last_use = ++clock_;
    return kCacheRegs[slot];
  }

  // Write back all dirty cached guest registers without evicting them.
  void FlushDirty() {
    if (!enable_reg_mapping_) {
      return;
    }
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (entries_[i].guest_idx != kInvalidGuest && entries_[i].dirty) {
        as_->Sd(kCacheRegs[i], {.base = kStateReg, .disp = GuestSlotOffset(entries_[i].guest_idx)});
        entries_[i].dirty = false;
      }
    }
  }

  // Write back all dirty cached guest registers and invalidate the cache.
  void FlushAll() {
    FlushDirty();
    InvalidateAll();
  }

  void SetAllowFlagSlots(bool allow) {
    if (!allow) {
      FlushAndDisableFlagSlots();
    } else {
      allow_flag_regs_ = true;
    }
  }

  // Flushes and invalidates the 2 flag-idle cache slots (s9, s10) so lazy NZCV
  // evaluation can safely use kLazyFlagLhsReg / kLazyFlagRhsReg.
  void FlushAndDisableFlagSlots() {
    if (enable_reg_mapping_) {
      for (size_t i = kBaseCacheRegs; i < kNumCacheRegs; ++i) {
        if (entries_[i].guest_idx != kInvalidGuest) {
          if (entries_[i].dirty) {
            as_->Sd(kCacheRegs[i],
                    {.base = kStateReg, .disp = GuestSlotOffset(entries_[i].guest_idx)});
          }
          entries_[i].guest_idx = kInvalidGuest;
          entries_[i].dirty = false;
          entries_[i].zext32 = false;
          entries_[i].last_use = 0;
        }
      }
    }
    allow_flag_regs_ = false;
  }

  void InvalidateAll() {
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      entries_[i].guest_idx = kInvalidGuest;
      entries_[i].dirty = false;
      entries_[i].zext32 = false;
      entries_[i].last_use = 0;
    }
    clock_ = 0;
    eviction_count_ = 0;
  }

  // Snapshot helpers for out-of-line slowpaths (e.g. FP NaN / non-default FPCR fallback)
  // that must flush dirty guest GPRs before calling the C++ interpreter and reload
  // currently mapped GPRs before jumping back to the hot path, WITHOUT disturbing
  // the compiler's live cache state on the hot fallthrough path.
  std::vector<SavedEntry> CaptureMappedEntries() const {
    std::vector<SavedEntry> result;
    if (!enable_reg_mapping_) {
      return result;
    }
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (entries_[i].guest_idx != kInvalidGuest) {
        result.push_back({entries_[i].guest_idx, kCacheRegs[i], entries_[i].dirty});
      }
    }
    return result;
  }

  void EmitFlushEntries(const std::vector<SavedEntry>& entries) {
    for (const auto& e : entries) {
      if (e.dirty) {
        as_->Sd(e.host_reg, {.base = kStateReg, .disp = GuestSlotOffset(e.guest_idx)});
      }
    }
  }

  void EmitReloadEntries(const std::vector<SavedEntry>& entries) {
    for (const auto& e : entries) {
      as_->Ld(e.host_reg, {.base = kStateReg, .disp = GuestSlotOffset(e.guest_idx)});
    }
  }

  // Marks all currently mapped cache entries clean.
  void MarkAllMappedClean() {
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      entries_[i].dirty = false;
    }
  }

  // Marks all currently mapped cache entries dirty (used at loop headers so
  // side-exits, traps, and loop exits always flush loop-carried mutations).
  void MarkAllMappedDirty() {
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (entries_[i].guest_idx != kInvalidGuest) {
        entries_[i].dirty = true;
      }
    }
  }

  // Returns true if every entry in `loop_entry` is still mapped to the exact
  // same host register (allowing zero-spill in-region self-loop back-edges).
  bool MatchesLoopEntry(const std::vector<SavedEntry>& loop_entry) const {
    if (!enable_reg_mapping_ || loop_entry.empty()) {
      return false;
    }
    for (const auto& e : loop_entry) {
      int slot = FindCacheSlot(e.guest_idx);
      if (slot < 0 || kCacheRegs[slot] != e.host_reg) {
        return false;
      }
    }
    return true;
  }

  // Flushes any dirty cached register NOT in `loop_entry`.
  void FlushExtrasOutsideLoopEntry(const std::vector<SavedEntry>& loop_entry) {
    if (!enable_reg_mapping_) {
      return;
    }
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (entries_[i].guest_idx == kInvalidGuest || !entries_[i].dirty) {
        continue;
      }
      bool in_entry = false;
      for (const auto& e : loop_entry) {
        if (e.guest_idx == entries_[i].guest_idx) {
          in_entry = true;
          break;
        }
      }
      if (!in_entry) {
        as_->Sd(kCacheRegs[i], {.base = kStateReg, .disp = GuestSlotOffset(entries_[i].guest_idx)});
        entries_[i].dirty = false;
      }
    }
  }

 private:
  static constexpr uint8_t kInvalidGuest = 0xff;

  struct CacheEntry {
    uint8_t guest_idx = kInvalidGuest;
    bool dirty = false;
    bool zext32 = false;
    uint32_t last_use = 0;
  };

  static constexpr std::array<HostReg, kNumTempRegs> kTempRegs = {
      Asm::t0, Asm::t1, Asm::t2, Asm::t3, Asm::t4, Asm::t5,
  };

  static constexpr std::array<HostReg, kNumCacheRegs> kCacheRegs = {
      Asm::a0, Asm::a1, Asm::a2, Asm::a3, Asm::a4, Asm::a5, Asm::a6, Asm::a7,
      Asm::s2, Asm::s3, Asm::s4, Asm::s5, Asm::s6, Asm::s7, Asm::s9, Asm::s10,
  };

  void ResetState() {
    temp_in_use_mask_ = 0;
    allow_flag_regs_ = false;
    InvalidateAll();
  }

  int FindCacheSlot(uint8_t guest_idx) const {
    for (size_t i = 0; i < kNumCacheRegs; ++i) {
      if (entries_[i].guest_idx == guest_idx) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  int AllocCacheSlot() {
    const size_t limit = allow_flag_regs_ ? kNumCacheRegs : kBaseCacheRegs;
    // Prefer an empty slot first.
    for (size_t i = 0; i < limit; ++i) {
      if (entries_[i].guest_idx == kInvalidGuest) {
        return static_cast<int>(i);
      }
    }
    // Evict a victim slot, spilling if dirty.
    // Normal mode uses pure LRU (optimal for working sets <= limit).
    // When repeated evictions indicate a cyclic working set slightly larger than
    // limit (e.g. ChaCha20's 16 live words + counter), switch to MRU-minus-4.
    ++eviction_count_;
    size_t victim = 0;
    if (eviction_count_ >= 8 && clock_ > 4) {
      uint32_t max_safe_use = 0;
      bool found = false;
      for (size_t i = 0; i < limit; ++i) {
        if (entries_[i].last_use + 4 <= clock_) {
          if (!found || entries_[i].last_use > max_safe_use) {
            max_safe_use = entries_[i].last_use;
            victim = i;
            found = true;
          }
        }
      }
      if (!found) {
        uint32_t best_use = entries_[0].last_use;
        for (size_t i = 1; i < limit; ++i) {
          if (entries_[i].last_use < best_use) {
            best_use = entries_[i].last_use;
            victim = i;
          }
        }
      }
    } else {
      uint32_t best_use = entries_[0].last_use;
      for (size_t i = 1; i < limit; ++i) {
        if (entries_[i].last_use < best_use) {
          best_use = entries_[i].last_use;
          victim = i;
        }
      }
    }
    if (entries_[victim].dirty) {
      as_->Sd(kCacheRegs[victim],
              {.base = kStateReg, .disp = GuestSlotOffset(entries_[victim].guest_idx)});
    }
    entries_[victim].guest_idx = kInvalidGuest;
    entries_[victim].dirty = false;
    entries_[victim].zext32 = false;
    entries_[victim].last_use = 0;
    return static_cast<int>(victim);
  }

  Asm* as_;
  bool enable_reg_mapping_;
  bool allow_flag_regs_ = false;
  uint32_t temp_in_use_mask_ = 0;
  uint32_t temp_zext32_mask_ = 0;
  uint32_t clock_ = 0;
  uint32_t eviction_count_ = 0;
  std::array<CacheEntry, kNumCacheRegs> entries_{};
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_REGISTER_CACHE_H_
