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

#include "gtest/gtest.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/rv64i.h"
#include "berberis/base/host_rva23_caps.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_arch.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis {

namespace {

uint32_t ReadWord(const MachineCode& mc, size_t index) {
  uint32_t word = 0;
  std::memcpy(&word, mc.AddrAs<uint32_t>(static_cast<uint32_t>(index * 4)), sizeof(word));
  return word;
}

TEST(Phase6CryptoAsmTest, EncodeZvknedInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.VaesdmVV(as.v1, as.v2);
  as.VaesdmVS(as.v1, as.v2);
  as.VaesdfVV(as.v1, as.v2);
  as.VaesdfVS(as.v1, as.v2);
  as.VaesemVV(as.v1, as.v2);
  as.VaesemVS(as.v1, as.v2);
  as.VaesefVV(as.v1, as.v2);
  as.VaesefVS(as.v1, as.v2);
  as.VaeszVS(as.v1, as.v2);
  as.Vaeskf1VI(as.v1, as.v2, 5);
  as.Vaeskf2VI(as.v1, as.v2, 9);
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 44u);
  EXPECT_EQ(ReadWord(mc, 0), 0xa22020f7u);
  EXPECT_EQ(ReadWord(mc, 1), 0xa62020f7u);
  EXPECT_EQ(ReadWord(mc, 2), 0xa220a0f7u);
  EXPECT_EQ(ReadWord(mc, 3), 0xa620a0f7u);
  EXPECT_EQ(ReadWord(mc, 4), 0xa22120f7u);
  EXPECT_EQ(ReadWord(mc, 5), 0xa62120f7u);
  EXPECT_EQ(ReadWord(mc, 6), 0xa221a0f7u);
  EXPECT_EQ(ReadWord(mc, 7), 0xa621a0f7u);
  EXPECT_EQ(ReadWord(mc, 8), 0xa623a0f7u);
  EXPECT_EQ(ReadWord(mc, 9), 0x8a22a0f7u);
  EXPECT_EQ(ReadWord(mc, 10), 0xaa24a0f7u);
}

TEST(Phase6CryptoAsmTest, EncodeZvknhbInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.Vsha2msVV(as.v1, as.v2, as.v3);
  as.Vsha2chVV(as.v1, as.v2, as.v3);
  as.Vsha2clVV(as.v1, as.v2, as.v3);
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 12u);
  EXPECT_EQ(ReadWord(mc, 0), 0xb621a0f7u);
  EXPECT_EQ(ReadWord(mc, 1), 0xba21a0f7u);
  EXPECT_EQ(ReadWord(mc, 2), 0xbe21a0f7u);
}

TEST(Phase6CryptoAsmTest, EncodeZvbcInstructions) {
  MachineCode mc;
  rv64::Assembler as(&mc);

  as.VclmulVV(as.v1, as.v2, as.v3);
  as.VclmulVX(as.v1, as.v2, as.a0);
  as.VclmulhVV(as.v1, as.v2, as.v3);
  as.VclmulhVX(as.v1, as.v2, as.a0);
  as.Finalize();

  ASSERT_EQ(mc.install_size(), 16u);
  EXPECT_EQ(ReadWord(mc, 0), 0x3221a0d7u);
  EXPECT_EQ(ReadWord(mc, 1), 0x322560d7u);
  EXPECT_EQ(ReadWord(mc, 2), 0x3621a0d7u);
  EXPECT_EQ(ReadWord(mc, 3), 0x362560d7u);
}

#if defined(__riscv) && (__riscv_xlen == 64)

constexpr uint32_t kArm64Ret = 0xd65f03c0u;

constexpr uint32_t EncAese(uint8_t rd, uint8_t rn) {
  return 0x4e284800u | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncAesd(uint8_t rd, uint8_t rn) {
  return 0x4e285800u | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncAesmc(uint8_t rd, uint8_t rn) {
  return 0x4e286800u | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncAesimc(uint8_t rd, uint8_t rn) {
  return 0x4e287800u | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSimdEor16B(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0x6e201c00u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSimdAdd4S(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0x4ea08400u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSimdOrr16B(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0x4ea01c00u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncPmull(bool q, uint8_t size, uint8_t rd, uint8_t rn, uint8_t rm) {
  // 0 Q 0 01110 size 1 Rm 1110 00 Rn Rd
  return (uint32_t{q} << 30) | 0x0e20e000u | (uint32_t{size & 3u} << 22) |
         (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSha256H(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0x5e004000u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSha256H2(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0x5e005000u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSha256Su0(uint8_t rd, uint8_t rn) {
  return 0x5e282800u | (uint32_t{rn} << 5) | rd;
}
constexpr uint32_t EncSha256Su1(uint8_t rd, uint8_t rn, uint8_t rm) {
  return 0x5e006000u | (uint32_t{rm} << 16) | (uint32_t{rn} << 5) | rd;
}

class ScopedEnvOverride {
 public:
  ScopedEnvOverride(const char* name, const char* value) : name_(name) {
    const char* cur = std::getenv(name);
    if (cur) {
      had_prev_ = true;
      prev_ = cur;
    }
    if (value) {
      setenv(name, value, 1);
    } else {
      unsetenv(name);
    }
    RefreshHostRva23CapsForTesting();
  }
  ~ScopedEnvOverride() {
    if (had_prev_) {
      setenv(name_.c_str(), prev_.c_str(), 1);
    } else {
      unsetenv(name_.c_str());
    }
    RefreshHostRva23CapsForTesting();
  }

 private:
  std::string name_;
  std::string prev_;
  bool had_prev_ = false;
};

__uint128_t BytesToU128(const std::array<uint8_t, 16>& b) {
  __uint128_t v = 0;
  std::memcpy(&v, b.data(), 16);
  return v;
}

std::array<uint8_t, 16> U128ToBytes(__uint128_t v) {
  std::array<uint8_t, 16> b{};
  std::memcpy(b.data(), &v, 16);
  return b;
}

__uint128_t WordsToU128(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  uint32_t w[4] = {w0, w1, w2, w3};
  __uint128_t v = 0;
  std::memcpy(&v, w, 16);
  return v;
}

bool HasInterpretFallback(const MachineCode& mc) {
  for (const auto& rel : mc.disk_relocations()) {
    if (rel.kind == DiskRelocKind::kHostSymbol &&
        rel.symbol_or_aux == static_cast<uint32_t>(DiskRelocSymbol::kInterpretSingleInsn)) {
      return true;
    }
  }
  return false;
}

void RunCryptoLockstep(const std::vector<uint32_t>& code,
                       const ThreadState& init_state,
                       ThreadState* out_interp,
                       ThreadState* out_jit,
                       bool require_zero_interpret_bailout = true) {
  InitBerberis();

  const GuestAddr start_pc = ToGuestAddr(code.data());
  const GuestAddr end_pc = start_pc + code.size() * sizeof(uint32_t);

  out_interp->cpu = init_state.cpu;
  out_interp->tls = init_state.tls;
  out_interp->residence = kOutsideGeneratedCode;
  out_interp->pending_signals_status.store(kPendingSignalsDisabled, std::memory_order_relaxed);
  out_interp->cpu.insn_addr = start_pc;

  size_t steps = 0;
  while (out_interp->cpu.insn_addr >= start_pc && out_interp->cpu.insn_addr < end_pc &&
         ++steps < 512) {
    InterpretInsn(out_interp);
  }

  out_jit->cpu = init_state.cpu;
  out_jit->tls = init_state.tls;
  out_jit->residence = kOutsideGeneratedCode;
  out_jit->pending_signals_status.store(kPendingSignalsDisabled, std::memory_order_relaxed);
  out_jit->cpu.insn_addr = start_pc;

  LiteTranslateParams params;
  params.end_pc = end_pc;
  params.enable_reg_mapping = true;
  params.allow_dispatch = false;
  size_t jit_regions = 0;
  while (out_jit->cpu.insn_addr >= start_pc && out_jit->cpu.insn_addr < end_pc &&
         ++jit_regions <= 16) {
    MachineCode mc;
    const GuestAddr region_start = out_jit->cpu.insn_addr;
    auto [success, stop_pc] = TryLiteTranslateRegion(region_start, &mc, params);
    ASSERT_TRUE(success);
    ASSERT_GT(stop_pc, region_start);
    if (require_zero_interpret_bailout) {
      EXPECT_FALSE(HasInterpretFallback(mc))
          << "Crypto sequence unexpectedly fell back to InterpretInsn";
    }

    HostCodeAddr host_code = GetDefaultCodePoolInstance()->Add(&mc);
    ASSERT_NE(host_code, kNullHostCodeAddr);

    out_jit->residence = kInsideGeneratedCode;
    berberis_RunGeneratedCode(out_jit, AsHostCode(host_code));
    out_jit->residence = kOutsideGeneratedCode;
  }

  EXPECT_EQ(out_jit->cpu.insn_addr, out_interp->cpu.insn_addr);
  for (int i = 0; i < 32; ++i) {
    EXPECT_EQ(out_jit->cpu.v[i], out_interp->cpu.v[i]) << "Mismatch in V" << i;
  }
}

// FIPS-197 AES key expansion helper (128-bit and 256-bit).
std::vector<std::array<uint8_t, 16>> ExpandAesKey(const std::vector<uint8_t>& key) {
  static constexpr uint8_t kSbox[256] = {
      0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
      0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
      0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
      0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
      0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
      0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
      0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
      0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
      0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
      0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
      0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
      0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
      0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
      0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
      0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
      0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
  };
  static constexpr uint8_t kRcon[11] = {0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36};
  const size_t nk = key.size() / 4;
  const size_t nr = nk + 6;
  std::vector<uint8_t> w(16 * (nr + 1), 0);
  std::memcpy(w.data(), key.data(), key.size());
  for (size_t i = nk; i < 4 * (nr + 1); ++i) {
    uint8_t temp[4];
    std::memcpy(temp, &w[(i - 1) * 4], 4);
    if (i % nk == 0) {
      uint8_t t = temp[0];
      temp[0] = kSbox[temp[1]] ^ kRcon[i / nk];
      temp[1] = kSbox[temp[2]];
      temp[2] = kSbox[temp[3]];
      temp[3] = kSbox[t];
    } else if (nk > 6 && (i % nk == 4)) {
      for (int j = 0; j < 4; ++j) temp[j] = kSbox[temp[j]];
    }
    for (int j = 0; j < 4; ++j) {
      w[i * 4 + j] = static_cast<uint8_t>(w[(i - nk) * 4 + j] ^ temp[j]);
    }
  }
  std::vector<std::array<uint8_t, 16>> rk(nr + 1);
  for (size_t r = 0; r <= nr; ++r) {
    std::memcpy(rk[r].data(), &w[r * 16], 16);
  }
  return rk;
}

TEST(Phase6CryptoLockstepTest, NistAes128EncryptDecryptParity) {
  // FIPS-197 Appendix C.1 (AES-128).
  const std::vector<uint8_t> key = {
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
      0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
  };
  const std::array<uint8_t, 16> pt = {
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
      0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
  };
  const std::array<uint8_t, 16> expected_ct = {
      0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30,
      0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a,
  };
  auto rk = ExpandAesKey(key);
  ASSERT_EQ(rk.size(), 11u);

  // Build ARM64 AES-128 encryption sequence using fused AESE+AESMC pairs + final AESE + EOR.
  std::vector<uint32_t> enc_code;
  for (uint8_t r = 0; r < 9; ++r) {
    enc_code.push_back(EncAese(0, static_cast<uint8_t>(1 + r)));
    enc_code.push_back(EncAesmc(0, 0));
  }
  enc_code.push_back(EncAese(0, 10));
  enc_code.push_back(EncSimdEor16B(0, 0, 11));
  enc_code.push_back(kArm64Ret);

  // Build ARM64 AES-128 decryption sequence using AESIMC on middle keys + fused AESD+AESIMC + AESD + EOR.
  std::vector<uint32_t> dec_code;
  for (uint8_t r = 1; r <= 9; ++r) {
    dec_code.push_back(EncAesimc(static_cast<uint8_t>(16 + r), static_cast<uint8_t>(1 + r)));
  }
  dec_code.push_back(EncAesd(0, 11));
  dec_code.push_back(EncAesimc(0, 0));
  for (int r = 9; r >= 2; --r) {
    dec_code.push_back(EncAesd(0, static_cast<uint8_t>(16 + r)));
    dec_code.push_back(EncAesimc(0, 0));
  }
  dec_code.push_back(EncAesd(0, 17));
  dec_code.push_back(EncSimdEor16B(0, 0, 1));
  dec_code.push_back(kArm64Ret);

  const bool host_has_zvkned = HostRva23Caps().zvkned;
  std::vector<const char*> modes = {"0"};
  if (host_has_zvkned) {
    modes.push_back("1");
  }

  for (const char* zvkned_mode : modes) {
    SCOPED_TRACE(std::string("NANDINA_ZVKNED=") + zvkned_mode);
    ScopedEnvOverride env("NANDINA_ZVKNED", zvkned_mode);

    ThreadState init{};
    init.cpu.x[30] = 0xdeadbeef0000ULL;
    init.cpu.v[0] = BytesToU128(pt);
    for (size_t r = 0; r < 11; ++r) {
      init.cpu.v[1 + r] = BytesToU128(rk[r]);
    }

    ThreadState interp_enc{}, jit_enc{};
    RunCryptoLockstep(enc_code, init, &interp_enc, &jit_enc);
    EXPECT_EQ(U128ToBytes(jit_enc.cpu.v[0]), expected_ct);

    // Decrypt ciphertext back to plaintext.
    ThreadState dec_init{};
    dec_init.cpu = init.cpu;
    dec_init.tls = init.tls;
    dec_init.cpu.v[0] = BytesToU128(expected_ct);
    ThreadState interp_dec{}, jit_dec{};
    RunCryptoLockstep(dec_code, dec_init, &interp_dec, &jit_dec);
    EXPECT_EQ(U128ToBytes(jit_dec.cpu.v[0]), pt);
  }
}

TEST(Phase6CryptoLockstepTest, NistAes256EncryptParity) {
  // FIPS-197 Appendix C.3 (AES-256).
  const std::vector<uint8_t> key = {
      0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
      0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
      0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
      0x18, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1e, 0x1f,
  };
  const std::array<uint8_t, 16> pt = {
      0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
      0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
  };
  const std::array<uint8_t, 16> expected_ct = {
      0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf,
      0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49, 0x60, 0x89,
  };
  auto rk = ExpandAesKey(key);
  ASSERT_EQ(rk.size(), 15u);

  std::vector<uint32_t> code;
  for (uint8_t r = 0; r < 13; ++r) {
    code.push_back(EncAese(0, static_cast<uint8_t>(1 + r)));
    code.push_back(EncAesmc(0, 0));
  }
  code.push_back(EncAese(0, 14));
  code.push_back(EncSimdEor16B(0, 0, 15));
  code.push_back(kArm64Ret);

  const bool host_has_zvkned = HostRva23Caps().zvkned;
  std::vector<const char*> modes = {"0"};
  if (host_has_zvkned) {
    modes.push_back("1");
  }

  for (const char* zvkned_mode : modes) {
    SCOPED_TRACE(std::string("NANDINA_ZVKNED=") + zvkned_mode);
    ScopedEnvOverride env("NANDINA_ZVKNED", zvkned_mode);

    ThreadState init{};
    init.cpu.x[30] = 0xdeadbeef0000ULL;
    init.cpu.v[0] = BytesToU128(pt);
    for (size_t r = 0; r < 15; ++r) {
      init.cpu.v[1 + r] = BytesToU128(rk[r]);
    }

    ThreadState interp_out{}, jit_out{};
    RunCryptoLockstep(code, init, &interp_out, &jit_out);
    EXPECT_EQ(U128ToBytes(jit_out.cpu.v[0]), expected_ct);
  }
}

TEST(Phase6CryptoLockstepTest, PmullGhashAnd8BitParity) {
  // Exercise 64-bit PMULL (low lane), PMULL2 (high lane), and 8-bit PMULL/PMULL2.
  const std::vector<uint32_t> code = {
      EncPmull(/*q=*/false, /*size=*/0b11, /*rd=*/2, /*rn=*/0, /*rm=*/1),
      EncPmull(/*q=*/true, /*size=*/0b11, /*rd=*/3, /*rn=*/0, /*rm=*/1),
      EncPmull(/*q=*/false, /*size=*/0b00, /*rd=*/4, /*rn=*/0, /*rm=*/1),
      EncPmull(/*q=*/true, /*size=*/0b00, /*rd=*/5, /*rn=*/0, /*rm=*/1),
      // Aliasing check: rd == rn.
      EncPmull(/*q=*/false, /*size=*/0b11, /*rd=*/6, /*rn=*/6, /*rm=*/1),
      kArm64Ret,
  };

  ThreadState init{};
  init.cpu.x[30] = 0xdeadbeef0000ULL;
  // NIST GCM H-key & block words.
  const uint64_t a_lo = 0x66e94bd4ef8a2c3bULL;
  const uint64_t a_hi = 0x884cfa59ca342b2eULL;
  const uint64_t b_lo = 0x0388dace60b6a392ULL;
  const uint64_t b_hi = 0xf328c2b971b2fe78ULL;
  init.cpu.v[0] = (static_cast<__uint128_t>(a_hi) << 64) | a_lo;
  init.cpu.v[1] = (static_cast<__uint128_t>(b_hi) << 64) | b_lo;
  init.cpu.v[6] = init.cpu.v[0];

  const bool host_has_zvbc = HostRva23Caps().zvbc;
  std::vector<const char*> modes = {"0"};
  if (host_has_zvbc) {
    modes.push_back("1");
  }

  for (const char* zvbc_mode : modes) {
    SCOPED_TRACE(std::string("NANDINA_ZVBC=") + zvbc_mode);
    ScopedEnvOverride env("NANDINA_ZVBC", zvbc_mode);

    ThreadState interp_out{}, jit_out{};
    RunCryptoLockstep(code, init, &interp_out, &jit_out);
    EXPECT_NE(jit_out.cpu.v[2], static_cast<__uint128_t>(0));
    EXPECT_NE(jit_out.cpu.v[3], static_cast<__uint128_t>(0));
    EXPECT_EQ(jit_out.cpu.v[6], jit_out.cpu.v[2]);
  }
}

TEST(Phase6CryptoLockstepTest, NistSha256AbcFullBlockParity) {
  // Full 64-round NIST FIPS-180-4 SHA-256 of "abc" using ARM64 SHA256H, SHA256H2,
  // SHA256SU0, SHA256SU1 instructions.
  static constexpr uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
      0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
      0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
      0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
      0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };

  // Pre-build 4-round compression + schedule update block:
  //   v0 = {a,b,c,d}, v1 = {e,f,g,h}
  //   v2 = W[t..t+3], v3 = W[t+4..t+7], v4 = W[t+8..t+11], v5 = W[t+12..t+15]
  //   v6 = K[t..t+3]
  //   v7 = tmp (W+K), v8 = saved v0
  const std::vector<uint32_t> step_code = {
      EncSimdAdd4S(7, 2, 6),       // v7 = W[0..3] + K[0..3]
      EncSimdOrr16B(8, 0, 0),      // v8 = old {a,b,c,d}
      EncSha256H(0, 1, 7),         // v0 = new {a,b,c,d}
      EncSha256H2(1, 8, 7),        // v1 = new {e,f,g,h}
      EncSha256Su0(2, 3),          // v2 = W0..3 + sigma0(W1..4)
      EncSha256Su1(2, 4, 5),       // v2 = W[16..19]
      kArm64Ret,
  };

  const bool host_has_zvknhb = HostRva23Caps().zvknhb;
  std::vector<const char*> modes = {"0"};
  if (host_has_zvknhb) {
    modes.push_back("1");
  }

  for (const char* zvknhb_mode : modes) {
    SCOPED_TRACE(std::string("NANDINA_ZVKNHB=") + zvknhb_mode);
    ScopedEnvOverride env("NANDINA_ZVKNHB", zvknhb_mode);

    __uint128_t h0 = WordsToU128(0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au);
    __uint128_t h1 = WordsToU128(0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u);
    __uint128_t state0 = h0;
    __uint128_t state1 = h1;

    // Padded 512-bit block for "abc" (length = 24 bits).
    __uint128_t w[4] = {
        WordsToU128(0x61626380u, 0, 0, 0),
        WordsToU128(0, 0, 0, 0),
        WordsToU128(0, 0, 0, 0),
        WordsToU128(0, 0, 0, 24u),
    };

    for (size_t group = 0; group < 16; ++group) {
      ThreadState init{};
      init.cpu.x[30] = 0xdeadbeef0000ULL;
      init.cpu.v[0] = state0;
      init.cpu.v[1] = state1;
      init.cpu.v[2] = w[0];
      init.cpu.v[3] = w[1];
      init.cpu.v[4] = w[2];
      init.cpu.v[5] = w[3];
      init.cpu.v[6] = WordsToU128(kK[group * 4 + 0], kK[group * 4 + 1], kK[group * 4 + 2],
                                  kK[group * 4 + 3]);

      ThreadState interp_out{}, jit_out{};
      RunCryptoLockstep(step_code, init, &interp_out, &jit_out);

      state0 = jit_out.cpu.v[0];
      state1 = jit_out.cpu.v[1];
      __uint128_t next_w = jit_out.cpu.v[2];
      w[0] = w[1];
      w[1] = w[2];
      w[2] = w[3];
      w[3] = next_w;
    }

    uint32_t out0[4], out1[4], base0[4], base1[4];
    std::memcpy(out0, &state0, 16);
    std::memcpy(out1, &state1, 16);
    std::memcpy(base0, &h0, 16);
    std::memcpy(base1, &h1, 16);
    for (int i = 0; i < 4; ++i) {
      out0[i] += base0[i];
      out1[i] += base1[i];
    }

    EXPECT_EQ(out0[0], 0xba7816bfu);
    EXPECT_EQ(out0[1], 0x8f01cfeau);
    EXPECT_EQ(out0[2], 0x414140deu);
    EXPECT_EQ(out0[3], 0x5dae2223u);
    EXPECT_EQ(out1[0], 0xb00361a3u);
    EXPECT_EQ(out1[1], 0x96177a9cu);
    EXPECT_EQ(out1[2], 0xb410ff61u);
    EXPECT_EQ(out1[3], 0xf20015adu);
  }
}

#endif  // defined(__riscv) && (__riscv_xlen == 64)

}  // namespace

}  // namespace berberis
