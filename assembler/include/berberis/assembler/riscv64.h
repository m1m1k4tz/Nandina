/*
 * Copyright (C) 2024 The Android Open Source Project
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

// Assembler to produce RV64 instructions (no ABI version). Somewhat influenced by V8 assembler.

#ifndef BERBERIS_ASSEMBLER_RISCV64_H_
#define BERBERIS_ASSEMBLER_RISCV64_H_

#include <bit>          // std::countr_zero
#include <type_traits>  // std::is_same

#include "berberis/assembler/riscv.h"

namespace berberis::riscv64 {

class Assembler : public riscv::Assembler<Assembler> {
 public:
  using BaseAssembler = riscv::Assembler<Assembler>;
  using FinalAssembler = Assembler;

  explicit Assembler(MachineCode* code) : BaseAssembler(code) {}

  using ShiftImmediate = BaseAssembler::Shift64Immediate;

  // Don't use templates here to enable implicit conversions.
#define BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(IntType)                                \
  static constexpr std::optional<ShiftImmediate> MakeShiftImmediate(IntType value) { \
    return BaseAssembler::MakeShift64Immediate(value);                               \
  }
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(int8_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(uint8_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(int16_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(uint16_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(int32_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(uint32_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(int64_t)
  BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE(uint64_t)
#undef BERBERIS_DEFINE_MAKE_SHIFT_IMMEDIATE

  friend BaseAssembler;

// Instructions.
#include "berberis/assembler/gen_assembler_riscv64-inl.h"  // NOLINT generated file!

  // Alias matching Zba mnemonic naming alongside generated AddUW.
  constexpr void AddUw(Register rd, Register rs1, Register rs2) { AddUW(rd, rs1, rs2); }

  // RV64A 64-bit atomic memory instructions (LR.D / SC.D / AMO*.D).
  constexpr void LrD(Register rd, Register rs1, BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x1000'302f, rd, rs1, zero, ord);
  }
  constexpr void LdAq(Register rd, Register rs1, BaseAssembler::AqRl ord = BaseAssembler::AqRl::kAq) {
    BaseAssembler::EmitAtomicInstruction(0x3000'302f, rd, rs1, zero, ord);
  }
  constexpr void SdRl(Register rs2, Register rs1, BaseAssembler::AqRl ord = BaseAssembler::AqRl::kRl) {
    BaseAssembler::EmitAtomicInstruction(0x3800'302f, zero, rs1, rs2, ord);
  }
  constexpr void ScD(Register rd,
                     Register rs2,
                     Register rs1,
                     BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x1800'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmoswapD(Register rd,
                          Register rs2,
                          Register rs1,
                          BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x0800'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmoaddD(Register rd,
                         Register rs2,
                         Register rs1,
                         BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x0000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmoxorD(Register rd,
                         Register rs2,
                         Register rs1,
                         BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x2000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmoandD(Register rd,
                         Register rs2,
                         Register rs1,
                         BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x6000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmoorD(Register rd,
                        Register rs2,
                        Register rs1,
                        BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x4000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmominD(Register rd,
                         Register rs2,
                         Register rs1,
                         BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0x8000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmomaxD(Register rd,
                         Register rs2,
                         Register rs1,
                         BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0xa000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmominuD(Register rd,
                          Register rs2,
                          Register rs1,
                          BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0xc000'302f, rd, rs1, rs2, ord);
  }
  constexpr void AmomaxuD(Register rd,
                          Register rs2,
                          Register rs1,
                          BaseAssembler::AqRl ord = BaseAssembler::AqRl::kNone) {
    BaseAssembler::EmitAtomicInstruction(0xe000'302f, rd, rs1, rs2, ord);
  }

 private:
  Assembler() = delete;
  Assembler(const Assembler&) = delete;
  Assembler(Assembler&&) = delete;
  void operator=(const Assembler&) = delete;
  void operator=(Assembler&&) = delete;
  constexpr void Li32(Register dest, int32_t imm32);
};

constexpr inline void Assembler::Ld(Register arg0, const Label& label) {
  jumps_.push_back(Jump{&label, pc(), false});
  // First issue auipc to load top 20 bits of difference between pc and target address
  EmitUTypeInstruction<uint32_t{0x0000'0017}>(arg0, UImmediate{0});
  // The low 12 bite of difference will be encoded in the Ld instruction
  EmitITypeInstruction<uint32_t{0x0000'3003}>(arg0, Operand<Register, IImmediate>{.base = arg0});
}

// It's needed to unhide 32bit immediate version.
constexpr inline void Assembler::Li32(Register dest, int32_t imm32) {
  BaseAssembler::Li(dest, imm32);
};

constexpr inline void Assembler::Li(Register dest, int64_t imm64) {
  int32_t imm32 = static_cast<int32_t>(imm64);
  // On RV64, LUI sign-extends bit 31. Values in [0x7fff'f800, 0x7fff'ffff] wrap the
  // upper 20 bits to 0x8000'0000 in Li32(), which sign-extends to 0xffff'ffff'8000'0000!
  // Route those through the 64-bit path instead so bit 31..63 stay zero.
  if (static_cast<int64_t>(imm32) == imm64 && imm64 < 0x7fff'f800LL) {
    Li32(dest, imm32);
  } else {
    // Perform calculations on unsigned type to avoid undefined behavior.
    uint64_t uimm = static_cast<uint64_t>(imm64);
    if (imm64 & 0xfff) {
      // Since bottom 12bits are loaded via a 12-bit signed immediate, we need to transfer the sign
      // bit to the top part.
      int64_t top = (uimm + ((uimm & (1ULL << 11)) << 1)) & 0xffff'ffff'ffff'f000;
      // Sign extends the bottom 12 bits.
      struct {
        int64_t data : 12;
      } bottom = {imm64};
      Li(dest, top);
      Addi(dest, dest, static_cast<IImmediate>(bottom.data));
    } else {
      uint8_t zeros = std::countr_zero(uimm);
      Li(dest, imm64 >> zeros);
      Slli(dest, dest, static_cast<Shift64Immediate>(zeros));
    }
  }
}

constexpr inline void Assembler::Lwu(Register arg0, const Label& label) {
  jumps_.push_back(Jump{&label, pc(), false});
  // First issue auipc to load top 20 bits of difference between pc and target address
  EmitUTypeInstruction<uint32_t{0x0000'0017}>(arg0, UImmediate{0});
  // The low 12 bite of difference will be encoded in the Lwu instruction
  EmitITypeInstruction<uint32_t{0x0000'6003}>(arg0, Operand<Register, IImmediate>{.base = arg0});
}

constexpr inline void Assembler::Sd(Register arg0, const Label& label, Register arg2) {
  jumps_.push_back(Jump{&label, pc(), false});
  // First issue auipc to load top 20 bits of difference between pc and target address
  EmitUTypeInstruction<uint32_t{0x0000'0017}>(arg2, UImmediate{0});
  // The low 12 bite of difference will be encoded in the Sd instruction
  EmitSTypeInstruction<uint32_t{0x0000'3023}>(arg0, Operand<Register, SImmediate>{.base = arg2});
}

constexpr inline void Assembler::SextW(Register arg0, Register arg1) {
  Addiw(arg0, arg1, 0);
}

constexpr inline void Assembler::ZextW(Register arg0, Register arg1) {
  AddUW(arg0, arg1, zero);
}

constexpr inline void Assembler::Negw(Register arg0, Register arg1) {
  Subw(arg0, zero, arg1);
}

}  // namespace berberis::riscv64

#endif  // BERBERIS_ASSEMBLER_RISCV64_H_
