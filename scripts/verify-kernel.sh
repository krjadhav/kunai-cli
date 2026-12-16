#!/bin/sh
# Regenerate the Lean model of the policy kernel from the production Rust
# source (Charon -> Aeneas) and refresh the copies under verif/.
#
# Prerequisites (pinned, see docs/verification.md):
#   - charon built from github.com/AeneasVerif/Charon at the pinned commit,
#     on the toolchain in its rust-toolchain file; put the `charon` binary on
#     PATH or set CHARON;
#   - aeneas built from github.com/AeneasVerif/aeneas at the pinned commit;
#     put the `aeneas` binary on PATH or set AENEAS.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
CHARON=${CHARON:-charon}
AENEAS=${AENEAS:-aeneas}

cd "$ROOT/crates/kunai-policy"

# The extraction build disables the serde-backed journal feature so the
# translated surface is pure std.
RUSTUP_TOOLCHAIN=nightly-2026-11-25 "$CHARON" cargo --preset=aeneas -- --no-default-features
"$AENEAS" -backend lean -split-files kunai_policy.llbc

cp Types.lean Funs.lean "$ROOT/verif/KunaiPolicy/"
cp TypesExternal_Template.lean "$ROOT/verif/KunaiPolicy/TypesExternal.lean"
cp FunsExternal_Template.lean "$ROOT/verif/KunaiPolicy/FunsExternal.lean"

echo "regenerated verif/KunaiPolicy/{Types,Funs}.lean"
