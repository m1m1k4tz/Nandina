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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_FREG_CACHE_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_FREG_CACHE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "berberis/assembler/rv64i.h"
#include "berberis/base/checks.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "lite_translator/arm64_to_riscv64/register_cache.h"

namespace berberis {

// Region-local 12-slot LRU scalar FP register cache over callee-saved RV64
// floating-point registers fs0..fs11 (preserved by runtime_library_riscv64.cc).
//
// Invariants:
// - Disjoint from translator FP temps ft0..ft2.
// - Each cached slot holds either a 32-bit float (is_double=false) or 64-bit
//   double (is_double=true) corresponding to the low 32/64 bits of
//   ThreadState::cpu.v[guest_v]. When flushed back to ThreadState::cpu.v, upper
//   bits are zero-extended per ARM64 scalar FP write semantics.
// - Zero instructions emitted on FlushAll()/FlushReg() when no slots are dirty.
class Rv64FpRegCache {
 public:
  using Asm = rv64::Assembler;
  using FpReg = Asm::FpRegister;

  static constexpr size_t kNumCacheFRegs = 12;
  static constexpr uint8_t kInvalidGuestV = 0xff;

  struct SavedFEntry {
    uint8_t guest_v;
    uint8_t slot;
    bool is_double;
    bool dirty;
  };

  Rv64FpRegCache(Asm* as, bool enabled) : as_(as), enabled_(enabled) {
    InvalidateAll();
  }

  bool enabled() const { return enabled_; }
  bool has_dirty() const { return dirty_mask_ != 0; }
  bool has_mapped() const { return mapped_mask_ != 0; }

  static int32_t SimdRegOffset(uint8_t vreg) {
    CHECK_LT(vreg, 32);
    return static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                static_cast<size_t>(vreg) * sizeof(__uint128_t));
  }

  static FpReg SlotFpReg(size_t slot) {
    CHECK_LT(slot, kNumCacheFRegs);
    return kCacheFRegs[slot];
  }

  int FindSlot(uint8_t guest_v) const {
    if (!enabled_ || mapped_mask_ == 0) {
      return -1;
    }
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      if (entries_[i].guest_v == guest_v) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  // Returns true and outputs `out_reg` if `guest_v` is already cached with matching width.
  bool TryGetCached(uint8_t guest_v, bool is_double, FpReg* out_reg) {
    int slot = FindSlot(guest_v);
    if (slot >= 0 && entries_[slot].is_double == is_double) {
      entries_[slot].last_use = ++clock_;
      *out_reg = kCacheFRegs[slot];
      return true;
    }
    return false;
  }

  FpReg GetForRead(uint8_t guest_v,
                   bool is_double,
                   uint8_t pin0 = kInvalidGuestV,
                   uint8_t pin1 = kInvalidGuestV,
                   uint8_t pin2 = kInvalidGuestV) {
    CHECK(enabled_);
    int slot = FindSlot(guest_v);
    if (slot >= 0) {
      if (entries_[slot].is_double == is_double) {
        entries_[slot].last_use = ++clock_;
        return kCacheFRegs[slot];
      }
      // Width mismatch (e.g. S then D on same Vn): flush if dirty and reload.
      FlushSlot(static_cast<size_t>(slot));
      entries_[slot].is_double = is_double;
      entries_[slot].dirty = false;
      entries_[slot].last_use = ++clock_;
      EmitLoad(kCacheFRegs[slot], guest_v, is_double);
      return kCacheFRegs[slot];
    }
    size_t victim = AllocSlot(pin0, pin1, pin2);
    entries_[victim].guest_v = guest_v;
    entries_[victim].is_double = is_double;
    entries_[victim].dirty = false;
    entries_[victim].last_use = ++clock_;
    mapped_mask_ |= static_cast<uint16_t>(1u << victim);
    dirty_mask_ &= static_cast<uint16_t>(~(1u << victim));
    EmitLoad(kCacheFRegs[victim], guest_v, is_double);
    return kCacheFRegs[victim];
  }

  FpReg AcquireForWrite(uint8_t guest_v,
                        bool is_double,
                        uint8_t pin0 = kInvalidGuestV,
                        uint8_t pin1 = kInvalidGuestV,
                        uint8_t pin2 = kInvalidGuestV) {
    CHECK(enabled_);
    int slot = FindSlot(guest_v);
    size_t s = (slot >= 0) ? static_cast<size_t>(slot) : AllocSlot(pin0, pin1, pin2);
    entries_[s].guest_v = guest_v;
    entries_[s].is_double = is_double;
    entries_[s].dirty = true;
    entries_[s].last_use = ++clock_;
    mapped_mask_ |= static_cast<uint16_t>(1u << s);
    dirty_mask_ |= static_cast<uint16_t>(1u << s);
    return kCacheFRegs[s];
  }

  // Reserves a slot for `guest_v` BEFORE AddDeferredFallback() without marking
  // it dirty yet (if already mapped with a different width, flushes first).
  FpReg ReserveForWrite(uint8_t guest_v,
                        bool is_double,
                        uint8_t pin0 = kInvalidGuestV,
                        uint8_t pin1 = kInvalidGuestV,
                        uint8_t pin2 = kInvalidGuestV) {
    CHECK(enabled_);
    int slot = FindSlot(guest_v);
    if (slot >= 0) {
      if (entries_[slot].is_double != is_double) {
        FlushSlot(static_cast<size_t>(slot));
        entries_[slot].is_double = is_double;
      }
      entries_[slot].last_use = ++clock_;
      return kCacheFRegs[slot];
    }
    size_t s = AllocSlot(pin0, pin1, pin2);
    entries_[s].guest_v = guest_v;
    entries_[s].is_double = is_double;
    entries_[s].dirty = false;
    entries_[s].last_use = ++clock_;
    mapped_mask_ |= static_cast<uint16_t>(1u << s);
    dirty_mask_ &= static_cast<uint16_t>(~(1u << s));
    return kCacheFRegs[s];
  }

  void MarkDirty(uint8_t guest_v) {
    int slot = FindSlot(guest_v);
    if (slot >= 0) {
      entries_[slot].dirty = true;
      dirty_mask_ |= static_cast<uint16_t>(1u << slot);
    }
  }

  void FlushReg(uint8_t guest_v) {
    int slot = FindSlot(guest_v);
    if (slot < 0 || !entries_[slot].dirty) {
      return;
    }
    FlushSlot(static_cast<size_t>(slot));
  }

  void InvalidateReg(uint8_t guest_v) {
    int slot = FindSlot(guest_v);
    if (slot < 0) {
      return;
    }
    entries_[slot].guest_v = kInvalidGuestV;
    entries_[slot].dirty = false;
    entries_[slot].last_use = 0;
    mapped_mask_ &= static_cast<uint16_t>(~(1u << slot));
    dirty_mask_ &= static_cast<uint16_t>(~(1u << slot));
  }

  void FlushDirty() {
    if (!enabled_ || dirty_mask_ == 0) {
      return;
    }
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      if (entries_[i].guest_v != kInvalidGuestV && entries_[i].dirty) {
        FlushSlot(i);
      }
    }
  }

  bool MatchesLoopEntry(const std::vector<SavedFEntry>& loop_entry) const {
    if (!enabled_ || loop_entry.empty()) {
      return false;
    }
    for (const auto& e : loop_entry) {
      int slot = FindSlot(e.guest_v);
      if (slot < 0 || static_cast<uint8_t>(slot) != e.slot ||
          entries_[slot].is_double != e.is_double) {
        return false;
      }
    }
    return true;
  }

  // Flushes any dirty cached scalar FP register NOT in `loop_entry`.
  void FlushExtrasOutsideLoopEntry(const std::vector<SavedFEntry>& loop_entry) {
    if (!enabled_ || dirty_mask_ == 0) {
      return;
    }
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      if (entries_[i].guest_v == kInvalidGuestV || !entries_[i].dirty) {
        continue;
      }
      bool in_entry = false;
      for (const auto& e : loop_entry) {
        if (e.guest_v == entries_[i].guest_v) {
          in_entry = true;
          break;
        }
      }
      if (!in_entry) {
        FlushSlot(i);
      }
    }
  }

  void FlushAll() {
    FlushDirty();
    InvalidateAll();
  }

  void InvalidateAll() {
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      entries_[i].guest_v = kInvalidGuestV;
      entries_[i].is_double = false;
      entries_[i].dirty = false;
      entries_[i].last_use = 0;
    }
    mapped_mask_ = 0;
    dirty_mask_ = 0;
    clock_ = 0;
  }

  std::vector<SavedFEntry> CaptureMappedEntries() const {
    std::vector<SavedFEntry> out;
    if (!enabled_ || mapped_mask_ == 0) {
      return out;
    }
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      if (entries_[i].guest_v != kInvalidGuestV) {
        out.push_back(
            {entries_[i].guest_v, static_cast<uint8_t>(i), entries_[i].is_double, entries_[i].dirty});
      }
    }
    return out;
  }

  void EmitFlushEntries(const std::vector<SavedFEntry>& entries) {
    for (const auto& e : entries) {
      if (e.dirty) {
        EmitStore(kCacheFRegs[e.slot], e.guest_v, e.is_double);
      }
    }
  }

  void EmitReloadEntries(const std::vector<SavedFEntry>& entries) {
    for (const auto& e : entries) {
      EmitLoad(kCacheFRegs[e.slot], e.guest_v, e.is_double);
    }
  }

 private:
  struct FCacheEntry {
    uint8_t guest_v = kInvalidGuestV;
    bool is_double = false;
    bool dirty = false;
    uint32_t last_use = 0;
  };

  static constexpr std::array<FpReg, kNumCacheFRegs> kCacheFRegs = {
      Asm::fs0, Asm::fs1, Asm::fs2, Asm::fs3, Asm::fs4, Asm::fs5,
      Asm::fs6, Asm::fs7, Asm::fs8, Asm::fs9, Asm::fs10, Asm::fs11,
  };

  void EmitLoad(FpReg fd, uint8_t guest_v, bool is_double) {
    int32_t off = SimdRegOffset(guest_v);
    if (is_double) {
      as_->Fld(fd, {.base = Rv64RegisterCache::kStateReg, .disp = off});
    } else {
      as_->Flw(fd, {.base = Rv64RegisterCache::kStateReg, .disp = off});
    }
  }

  void EmitStore(FpReg fs, uint8_t guest_v, bool is_double) {
    int32_t off = SimdRegOffset(guest_v);
    if (is_double) {
      as_->Fsd(fs, {.base = Rv64RegisterCache::kStateReg, .disp = off});
      as_->Sd(as_->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 8});
    } else {
      as_->Fsw(fs, {.base = Rv64RegisterCache::kStateReg, .disp = off});
      as_->Sw(as_->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 4});
      as_->Sd(as_->zero, {.base = Rv64RegisterCache::kStateReg, .disp = off + 8});
    }
  }

  void FlushSlot(size_t slot) {
    if (entries_[slot].guest_v != kInvalidGuestV && entries_[slot].dirty) {
      EmitStore(kCacheFRegs[slot], entries_[slot].guest_v, entries_[slot].is_double);
      entries_[slot].dirty = false;
      dirty_mask_ &= static_cast<uint16_t>(~(1u << slot));
    }
  }

  size_t AllocSlot(uint8_t pin0, uint8_t pin1, uint8_t pin2) {
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      if (entries_[i].guest_v == kInvalidGuestV) {
        return i;
      }
    }
    size_t lru = 0;
    uint32_t best_use = UINT32_MAX;
    for (size_t i = 0; i < kNumCacheFRegs; ++i) {
      if (entries_[i].guest_v == pin0 || entries_[i].guest_v == pin1 ||
          entries_[i].guest_v == pin2) {
        continue;
      }
      if (entries_[i].last_use < best_use) {
        best_use = entries_[i].last_use;
        lru = i;
      }
    }
    FlushSlot(lru);
    entries_[lru].guest_v = kInvalidGuestV;
    entries_[lru].is_double = false;
    entries_[lru].dirty = false;
    entries_[lru].last_use = 0;
    mapped_mask_ &= static_cast<uint16_t>(~(1u << lru));
    dirty_mask_ &= static_cast<uint16_t>(~(1u << lru));
    return lru;
  }

  Asm* as_;
  bool enabled_;
  uint16_t mapped_mask_ = 0;
  uint16_t dirty_mask_ = 0;
  uint32_t clock_ = 0;
  std::array<FCacheEntry, kNumCacheFRegs> entries_{};
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_FREG_CACHE_H_
