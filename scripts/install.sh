#!/bin/sh
# kunai installer. Usage:
#   curl -fsSL https://raw.githubusercontent.com/krjadhav/kunai-cli/main/scripts/install.sh | sh
# Env:
#   KUNAI_INSTALL_DIR  install prefix (default: $HOME/.local/bin)
#   KUNAI_REF          git ref to build (default: main)
set -eu

REPO="krjadhav/kunai-cli"
REF="${KUNAI_REF:-main}"
INSTALL_DIR="${KUNAI_INSTALL_DIR:-$HOME/.local/bin}"

have() { command -v "$1" >/dev/null 2>&1; }
err()  { printf 'kunai install: %s\n' "$*" >&2; exit 1; }

have git   || err "git not found"
have cargo || err "cargo not found. install Rust from https://rustup.rs then rerun."

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

printf 'kunai install: cloning %s @ %s\n' "$REPO" "$REF"
git clone --depth 1 --branch "$REF" "https://github.com/$REPO.git" "$TMP/kunai" >/dev/null 2>&1 \
  || git clone --depth 1 "https://github.com/$REPO.git" "$TMP/kunai"

cd "$TMP/kunai"
printf 'kunai install: building release (this takes a minute)...\n'
cargo build --release -p kunai-cli

mkdir -p "$INSTALL_DIR"
staged="$(mktemp "$INSTALL_DIR/.kunai.XXXXXX")"
trap 'rm -rf "$TMP"; rm -f "$staged"' EXIT
cp target/release/kunai "$staged"
chmod +x "$staged"
mv -f "$staged" "$INSTALL_DIR/kunai"

printf 'kunai install: ok -> %s\n' "$INSTALL_DIR/kunai"
"$INSTALL_DIR/kunai" --version || true

case ":${PATH}:" in
  *":$INSTALL_DIR:"*) ;;
  *) printf 'kunai install: add %s to PATH (e.g. echo '\''export PATH="%s:$PATH"'\'' >> ~/.zshrc)\n' \
       "$INSTALL_DIR" "$INSTALL_DIR" ;;
esac
