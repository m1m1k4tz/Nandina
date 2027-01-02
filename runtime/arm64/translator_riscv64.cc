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

#include "translator.h"

#include <cstring>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/boot_profiler.h"
#include "berberis/base/checks.h"
#include "berberis/base/config_globals.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/speculative_smc.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/disk_translation_cache.h"
#include "berberis/runtime/tier2_worker.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/indirect_branch_pic.h"
#include "berberis/runtime_primitives/recovery_code.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

namespace {

bool UseInterpreterOnlyMode() {
  if (const char* mode = GetTranslationModeConfig()) {
    if (std::strcmp(mode, "interpret-only") == 0 || std::strcmp(mode, "interpreter") == 0) {
      return true;
    }
    if (std::strcmp(mode, "lite") == 0 || std::strcmp(mode, "lite-only") == 0) {
      return false;
    }
  }
  return false;
}

}  // namespace

void InitTranslatorArch() {
  ClaimHostFaultSignals();
}

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_InterpretSingleInsn(
    ThreadState* state) {
  InterpretInsn(state);
}

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleNotTranslated(
    ThreadState* state) {
  SpeculativeSmcTracker::GetInstance()->DrainGlobalPendingInvalidations();
  SyncShadowReturnStack(state);
  GuestAddr pc = state->cpu.insn_addr;
  TranslationCache* cache = TranslationCache::GetInstance();
  BootProfiler* profiler = BootProfiler::GetInstance();
  profiler->MaybeFlushOnBootCompleted();

  const uint32_t jit_threshold = GetColdStartJitThreshold(profiler->IsBootCompleted());
  GuestCodeEntry* entry = cache->AddAndLockForTranslation(pc, jit_threshold);
  if (!entry) {
    // Below cold-start threshold: execute this basic block in the fast
    // interpreter path so one-shot .init_array / JNI_OnLoad code avoids
    // invoking the RV64 DynaRec compiler.
    if (cache->GetHostCodePtr(pc)->load() == kEntryNotTranslated) {
      profiler->AddColdInterpBlock();
      ScopedBootTimer interp_timer(BootProfiler::Metric::kInterpExec);
      constexpr int kMaxColdStraightLineInsns = 64;
      for (int i = 0; i < kMaxColdStraightLineInsns; ++i) {
        const GuestAddr cur_pc = state->cpu.insn_addr;
        if (cur_pc == 0 || ArePendingSignalsPresent(*state)) {
          break;
        }
        InterpretInsn(state);
        const GuestAddr next_pc = state->cpu.insn_addr;
        if (next_pc != cur_pc + 4) {
          break;
        }
        if (cache->GetHostCodePtr(next_pc)->load() != kEntryNotTranslated) {
          break;
        }
      }
    }
    return;
  }

  GuestMapShadow* guest_map_shadow = GuestMapShadow::GetInstance();
  auto [is_executable, first_insn_size] = IsPcExecutable(pc, guest_map_shadow);
  if (!is_executable) {
    cache->SetTranslatedAndUnlock(
        pc, entry, first_insn_size, GuestCodeEntry::Kind::kSpecialHandler, {kEntryNoExec, 0});
    return;
  }

  if (UseInterpreterOnlyMode()) {
    cache->SetTranslatedAndUnlock(
        pc, entry, first_insn_size, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
    return;
  }

  ScopedBootTimer compile_timer(BootProfiler::Metric::kDynarecCompile);
  MachineCode machine_code;
  LiteTranslateParams params;
  params.enable_reg_mapping = !IsConfigFlagSet(kDisableRegMap);
  params.allow_in_region_loops = true;

  DiskTranslationCache* disk_cache = DiskTranslationCache::GetInstance();
  uint32_t guest_size = 0;
  bool loaded_tier2 = false;
  const bool loaded_from_disk =
      disk_cache->TryLoad(pc, params.enable_reg_mapping, params.allow_dispatch, &machine_code,
                          &guest_size, &loaded_tier2);
  if (!loaded_from_disk) {
    Tier2Worker* tier2 = Tier2Worker::GetInstance();
    if (tier2->IsEnabled()) {
      params.enable_self_profiling = true;
      params.counter_location = nullptr;  // Use relocatable indexed counter table.
      params.counter_threshold = tier2->GetHotnessThreshold();
    }
    auto [success, stop_pc] = TryLiteTranslateRegion(pc, &machine_code, params);
    if (!success || stop_pc <= pc) {
      cache->SetTranslatedAndUnlock(
          pc, entry, first_insn_size, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
      return;
    }
    guest_size = static_cast<uint32_t>(stop_pc - pc);
    profiler->AddJitCompiledBlock();
    disk_cache->Store(pc, guest_size, params.enable_reg_mapping, params.allow_dispatch,
                      machine_code, /*is_tier2=*/false);
  }

  HostCodeAddr host_code = GetDefaultCodePoolInstance()->Add(&machine_code);
  if (host_code == kNullHostCodeAddr) {
    cache->SetTranslatedAndUnlock(
        pc, entry, first_insn_size, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
    return;
  }

  cache->SetTranslatedAndUnlock(
      pc,
      entry,
      guest_size,
      loaded_tier2 ? GuestCodeEntry::Kind::kHeavyOptimized : GuestCodeEntry::Kind::kLiteTranslated,
      HostCodePiece{host_code, machine_code.install_size()});
  SpeculativeSmcTracker::GetInstance()->ProtectTranslatedRange(pc, pc + guest_size);
}

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleInterpret(
    ThreadState* state) {
  ScopedBootTimer interp_timer(BootProfiler::Metric::kInterpExec);
  InterpretBatch(state, 500, TranslationCache::GetInstance());
}

extern "C" __attribute__((used, __visibility__("hidden"))) const void* berberis_GetDispatchAddress(
    ThreadState* state) {
  CHECK(state);
  if (ArePendingSignalsPresent(*state)) {
    return AsHostCode(kEntryExitGeneratedCode);
  }
  return AsHostCode(TranslationCache::GetInstance()->GetHostCodePtr(state->cpu.insn_addr)->load());
}

extern "C" __attribute__((used, __visibility__("hidden"))) void
berberis_HandleLiteCounterThresholdReached(ThreadState* state) {
  if (!state) {
    return;
  }
  Tier2Worker::GetInstance()->Enqueue(state->cpu.insn_addr);
}

}  // namespace berberis
