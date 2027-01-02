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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_VREG_CACHE_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_VREG_CACHE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "berberis/assembler/rv64i.h"
#include "berberis/base/checks.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "lite_translator/arm64_to_riscv64/register_cache.h"

namespace berberis {

// Region-local 16-slot LRU vector register cache over RVV registers v16..v31.
//
// Invariants:
// - Disjoint from translator scratch vector registers v0..v7.
// - Every cached slot v16+i ALWAYS holds the exact 128-bit contents of
//   ThreadState::cpu.v[guest_v], loaded/stored with exact 16-byte transfers
//   so it is 100% VLEN-agnostic (VLEN=128, 256, 512+).
// - Zero instructions emitted on FlushAll()/FlushReg() when no slots are dirty.
class Rv64VectorCache {
 public:
  using Asm = rv64::Assembler;
  using VReg = Asm::VRegister;

  static constexpr size_t kNumCacheVRegs = 16;
  static constexpr uint8_t kInvalidGuestV = 0xff;

  struct SavedVEntry {
    uint8_t guest_v;
    uint8_t slot;
    bool dirty;
  };

  Rv64VectorCache(Asm* as, bool enabled) : as_(as), enabled_(enabled) {
    InvalidateAll();
  }

  bool enabled() const { return enabled_; }
  bool has_dirty() const { return dirty_mask_ != 0; }
  bool has_mapped() const { return mapped_mask_ != 0; }

  // Region-local RVV vtype/vl tracking to eliminate redundant vsetivli stalls.
  void EnsureVtype(uint8_t vl, Asm::Vsew sew, Asm::Vlmul lmul = Asm::Vlmul::kM1) {
    if (vtype_valid_ && cur_vl_ == vl && cur_sew_ == sew && cur_lmul_ == lmul) {
      return;
    }
    as_->Vsetivli(as_->zero, vl, sew, lmul);
    vtype_valid_ = true;
    cur_vl_ = vl;
    cur_sew_ = sew;
    cur_lmul_ = lmul;
  }

  void InvalidateVtype() { vtype_valid_ = false; }
  bool has_vtype() const { return vtype_valid_; }
  uint8_t cur_vl() const { return cur_vl_; }
  Asm::Vsew cur_sew() const { return cur_sew_; }
  Asm::Vlmul cur_lmul() const { return cur_lmul_; }

  static int32_t SimdRegOffset(uint8_t vreg) {
    CHECK_LT(vreg, 32);
    return static_cast<int32_t>(offsetof(ThreadState, cpu.v) +
                                static_cast<size_t>(vreg) * sizeof(__uint128_t));
  }

  static VReg SlotVReg(size_t slot) {
    CHECK_LT(slot, kNumCacheVRegs);
    return kCacheVRegs[slot];
  }

  int FindSlot(uint8_t guest_v) const {
    if (!enabled_ || mapped_mask_ == 0) {
      return -1;
    }
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      if (entries_[i].guest_v == guest_v) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  // Loads guest_v into a cached v16..v31 register using the caller's active
  // 128-bit RVV vtype/vl (vl * (8 << elem_size_log2) == 128, LMUL=m1).
  // `preserve_v0/v1`: optional guest_v indices that must NOT be evicted.
  VReg GetForRead128(uint8_t guest_v,
                     uint8_t elem_size_log2,
                     uint8_t pin0 = kInvalidGuestV,
                     uint8_t pin1 = kInvalidGuestV) {
    CHECK(enabled_);
    int slot = FindSlot(guest_v);
    if (slot >= 0) {
      entries_[slot].last_use = ++clock_;
      return kCacheVRegs[slot];
    }
    size_t victim = AllocSlot128(elem_size_log2, pin0, pin1);
    entries_[victim].guest_v = guest_v;
    entries_[victim].dirty = false;
    entries_[victim].last_use = ++clock_;
    mapped_mask_ |= static_cast<uint16_t>(1u << victim);
    dirty_mask_ &= static_cast<uint16_t>(~(1u << victim));
    EmitVle(kCacheVRegs[victim], guest_v, elem_size_log2);
    return kCacheVRegs[victim];
  }

  // Acquires a cached v16..v31 register for a full 128-bit overwrite under the
  // caller's active 128-bit RVV vtype/vl (no load emitted on miss).
  VReg AcquireForWrite128(uint8_t guest_v,
                          uint8_t elem_size_log2,
                          uint8_t pin0 = kInvalidGuestV,
                          uint8_t pin1 = kInvalidGuestV) {
    CHECK(enabled_);
    int slot = FindSlot(guest_v);
    size_t s = (slot >= 0) ? static_cast<size_t>(slot)
                           : AllocSlot128(elem_size_log2, pin0, pin1);
    entries_[s].guest_v = guest_v;
    entries_[s].dirty = true;
    entries_[s].last_use = ++clock_;
    mapped_mask_ |= static_cast<uint16_t>(1u << s);
    dirty_mask_ |= static_cast<uint16_t>(1u << s);
    return kCacheVRegs[s];
  }

  // Reserves a cache slot for `guest_v` BEFORE AddDeferredFallback() without
  // marking it dirty yet (preserving any existing dirty bit if already mapped).
  // Call MarkSlotDirty(guest_v) on the hot commit path after NaN/FPCR checks.
  VReg ReserveForWrite128(uint8_t guest_v,
                          uint8_t elem_size_log2,
                          uint8_t pin0 = kInvalidGuestV,
                          uint8_t pin1 = kInvalidGuestV) {
    CHECK(enabled_);
    int slot = FindSlot(guest_v);
    if (slot >= 0) {
      entries_[slot].last_use = ++clock_;
      return kCacheVRegs[slot];
    }
    size_t s = AllocSlot128(elem_size_log2, pin0, pin1);
    entries_[s].guest_v = guest_v;
    entries_[s].dirty = false;
    entries_[s].last_use = ++clock_;
    mapped_mask_ |= static_cast<uint16_t>(1u << s);
    dirty_mask_ &= static_cast<uint16_t>(~(1u << s));
    return kCacheVRegs[s];
  }

  void MarkDirty(uint8_t guest_v) {
    int slot = FindSlot(guest_v);
    if (slot >= 0) {
      entries_[slot].dirty = true;
      dirty_mask_ |= static_cast<uint16_t>(1u << slot);
    }
  }

  // Flushes a single guest_v to ThreadState::cpu.v if cached & dirty.
  // Clobbers vtype/vl (sets e64, vl=2) ONLY if a store is actually emitted.
  void FlushReg(uint8_t guest_v) {
    int slot = FindSlot(guest_v);
    if (slot < 0 || !entries_[slot].dirty) {
      return;
    }
    EnsureVtype(2, Asm::Vsew::kE64);
    EmitVse(kCacheVRegs[slot], guest_v, /*elem_size_log2=*/3);
    entries_[slot].dirty = false;
    dirty_mask_ &= static_cast<uint16_t>(~(1u << slot));
  }

  // Drops guest_v from the cache without writing back (caller is overwriting it
  // in ThreadState::cpu.v directly).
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

  // Flushes all dirty cached vector registers to ThreadState::cpu.v without
  // invalidating them. Emits zero instructions when dirty_mask_ == 0.
  void FlushDirty() {
    if (!enabled_ || dirty_mask_ == 0) {
      return;
    }
    EnsureVtype(2, Asm::Vsew::kE64);
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      if (entries_[i].guest_v != kInvalidGuestV && entries_[i].dirty) {
        EmitVse(kCacheVRegs[i], entries_[i].guest_v, /*elem_size_log2=*/3);
        entries_[i].dirty = false;
      }
    }
    dirty_mask_ = 0;
  }

  bool MatchesLoopEntry(const std::vector<SavedVEntry>& loop_entry) const {
    if (!enabled_ || loop_entry.empty()) {
      return false;
    }
    for (const auto& e : loop_entry) {
      int slot = FindSlot(e.guest_v);
      if (slot < 0 || static_cast<uint8_t>(slot) != e.slot) {
        return false;
      }
    }
    return true;
  }

  // Flushes any dirty cached vector register NOT in `loop_entry` and NOT in
  // `dead_at_header_mask` (registers proven overwritten before read at the loop header).
  void FlushExtrasOutsideLoopEntry(const std::vector<SavedVEntry>& loop_entry,
                                   uint32_t dead_at_header_mask = 0) {
    if (!enabled_ || dirty_mask_ == 0) {
      return;
    }
    bool need_vtype = true;
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      if (entries_[i].guest_v == kInvalidGuestV || !entries_[i].dirty) {
        continue;
      }
      if ((dead_at_header_mask & (1u << entries_[i].guest_v)) != 0) {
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
        if (need_vtype) {
          EnsureVtype(2, Asm::Vsew::kE64);
          need_vtype = false;
        }
        EmitVse(kCacheVRegs[i], entries_[i].guest_v, /*elem_size_log2=*/3);
        entries_[i].dirty = false;
        dirty_mask_ &= static_cast<uint16_t>(~(1u << i));
      }
    }
  }

  void FlushAll() {
    FlushDirty();
    InvalidateAll();
  }

  void InvalidateAll() {
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      entries_[i].guest_v = kInvalidGuestV;
      entries_[i].dirty = false;
      entries_[i].last_use = 0;
    }
    mapped_mask_ = 0;
    dirty_mask_ = 0;
    clock_ = 0;
    vtype_valid_ = false;
  }

  std::vector<SavedVEntry> CaptureMappedEntries() const {
    std::vector<SavedVEntry> out;
    if (!enabled_ || mapped_mask_ == 0) {
      return out;
    }
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      if (entries_[i].guest_v != kInvalidGuestV) {
        out.push_back({entries_[i].guest_v, static_cast<uint8_t>(i), entries_[i].dirty});
      }
    }
    return out;
  }

  void EmitFlushEntries(const std::vector<SavedVEntry>& entries) {
    bool any_dirty = false;
    for (const auto& e : entries) {
      if (e.dirty) {
        any_dirty = true;
        break;
      }
    }
    if (!any_dirty) {
      return;
    }
    as_->Vsetivli(as_->zero, 2, Asm::Vsew::kE64);
    for (const auto& e : entries) {
      if (e.dirty) {
        EmitVse(kCacheVRegs[e.slot], e.guest_v, /*elem_size_log2=*/3);
      }
    }
  }

  void EmitReloadEntries(const std::vector<SavedVEntry>& entries) {
    if (entries.empty()) {
      return;
    }
    as_->Vsetivli(as_->zero, 2, Asm::Vsew::kE64);
    for (const auto& e : entries) {
      EmitVle(kCacheVRegs[e.slot], e.guest_v, /*elem_size_log2=*/3);
    }
  }

 private:
  struct VCacheEntry {
    uint8_t guest_v = kInvalidGuestV;
    bool dirty = false;
    uint32_t last_use = 0;
  };

  static constexpr std::array<VReg, kNumCacheVRegs> kCacheVRegs = {
      Asm::v16, Asm::v17, Asm::v18, Asm::v19, Asm::v20, Asm::v21, Asm::v22, Asm::v23,
      Asm::v24, Asm::v25, Asm::v26, Asm::v27, Asm::v28, Asm::v29, Asm::v30, Asm::v31,
  };

  void EmitVle(VReg vd, uint8_t guest_v, uint8_t elem_size_log2) {
    as_->Addi(Rv64RegisterCache::kScratchReg,
              Rv64RegisterCache::kStateReg,
              SimdRegOffset(guest_v));
    switch (elem_size_log2) {
      case 0: as_->Vle8V(vd, Rv64RegisterCache::kScratchReg); break;
      case 1: as_->Vle16V(vd, Rv64RegisterCache::kScratchReg); break;
      case 2: as_->Vle32V(vd, Rv64RegisterCache::kScratchReg); break;
      default: as_->Vle64V(vd, Rv64RegisterCache::kScratchReg); break;
    }
  }

  void EmitVse(VReg vs, uint8_t guest_v, uint8_t elem_size_log2) {
    as_->Addi(Rv64RegisterCache::kScratchReg,
              Rv64RegisterCache::kStateReg,
              SimdRegOffset(guest_v));
    switch (elem_size_log2) {
      case 0: as_->Vse8V(vs, Rv64RegisterCache::kScratchReg); break;
      case 1: as_->Vse16V(vs, Rv64RegisterCache::kScratchReg); break;
      case 2: as_->Vse32V(vs, Rv64RegisterCache::kScratchReg); break;
      default: as_->Vse64V(vs, Rv64RegisterCache::kScratchReg); break;
    }
  }

  size_t AllocSlot128(uint8_t elem_size_log2, uint8_t pin0, uint8_t pin1) {
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      if (entries_[i].guest_v == kInvalidGuestV) {
        return i;
      }
    }
    size_t lru = 0;
    uint32_t best_use = UINT32_MAX;
    for (size_t i = 0; i < kNumCacheVRegs; ++i) {
      if (entries_[i].guest_v == pin0 || entries_[i].guest_v == pin1) {
        continue;
      }
      if (entries_[i].last_use < best_use) {
        best_use = entries_[i].last_use;
        lru = i;
      }
    }
    if (entries_[lru].dirty) {
      EmitVse(kCacheVRegs[lru], entries_[lru].guest_v, elem_size_log2);
    }
    entries_[lru].guest_v = kInvalidGuestV;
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
  bool vtype_valid_ = false;
  uint8_t cur_vl_ = 0;
  Asm::Vsew cur_sew_ = Asm::Vsew::kE8;
  Asm::Vlmul cur_lmul_ = Asm::Vlmul::kM1;
  std::array<VCacheEntry, kNumCacheVRegs> entries_{};
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_RISCV64_VREG_CACHE_H_
