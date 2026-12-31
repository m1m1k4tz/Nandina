# Upstream attribution

Nandina is a fork of the Berberis/Digitalis binary translator (Apache-2.0).

- Source repo: https://github.com/DigitalisX64/platform_frameworks_libs_binary_translation
- Branch: android16
- Commit: f0b31d1e75a6fc4e982571f67650af5f46620d51
- Imported: 2026-12-31 as a shallow (depth=1) snapshot; history was not retained.
- Subject: tests: Run ARM64 backend regressions in the host suite

Reference-only trees (not tracked; under `/refs/`): AOSP native_bridge_support (Apache-2.0),
joakimeriksson/a64-on-rv (MIT), ptitSeb/box64 src/dynarec/rv64 (MIT), pristine digitalis-meta copy.
To cherry-pick upstream changes: `git remote add digitalis https://github.com/DigitalisX64/platform_frameworks_libs_binary_translation && git fetch digitalis android16`.
