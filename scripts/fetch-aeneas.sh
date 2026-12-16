#!/bin/sh
# Fetch the Aeneas Lean library (provides Rust-std models for the extracted
# code) at the pinned revision used for verification. Idempotent.
set -eu

REV=ab0f2177190919e93e9ad19ede397c239ab229eb
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DIR="$ROOT/verif/vendor/aeneas"

mkdir -p "$ROOT/verif/vendor"
if [ -d "$DIR/.git" ]; then
    git -C "$DIR" fetch --depth 1 origin "$REV"
    git -C "$DIR" checkout --detach FETCH_HEAD
else
    rm -rf "$DIR"
    git clone --filter=blob:none https://github.com/AeneasVerif/aeneas "$DIR"
    git -C "$DIR" checkout --detach "$REV"
fi
echo "aeneas pinned at $REV"
