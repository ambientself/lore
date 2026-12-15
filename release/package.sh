#!/bin/bash
# package.sh [OUT_DIR]: build the release assets and pin them in plugin/release.env.
#   lore-<version>-darwin-arm64.tar.gz   the binary, ad-hoc signed
#   bge-small-en-v1.5.tar.gz             config.json, model.safetensors, tokenizer.json
# Upload both to the release tags named in release.env, then commit release.env.
# The model comes from $LORE_MODEL_DIR, else ~/.local/share/lore/models/bge-small-en-v1.5.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-dist}
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
MODEL=${LORE_MODEL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/lore/models/bge-small-en-v1.5}
mkdir -p "$OUT"
cargo build --release
work=$(mktemp -d)
cp target/release/lore "$work/lore"
codesign -s - -f "$work/lore"
BIN_ASSET="lore-$VERSION-darwin-arm64.tar.gz"
tar -czf "$OUT/$BIN_ASSET" -C "$work" lore
MODEL_ASSET=bge-small-en-v1.5.tar.gz
[ -f "$OUT/$MODEL_ASSET" ] || tar -czf "$OUT/$MODEL_ASSET" -C "$MODEL" config.json model.safetensors tokenizer.json
rm -rf "$work"
sha() { shasum -a 256 "$OUT/$1" | cut -d' ' -f1; }
cat > plugin/release.env <<PIN
# Pinned by release/package.sh. The bootstrap installs exactly these files.
LORE_VERSION=$VERSION
LORE_REPO=ambientself/lore
LORE_BIN_TAG=v$VERSION
LORE_BIN_ASSET=$BIN_ASSET
LORE_BIN_SHA256=$(sha "$BIN_ASSET")
LORE_MODEL_TAG=model-bge-small-en-v1.5
LORE_MODEL_ASSET=$MODEL_ASSET
LORE_MODEL_SHA256=$(sha "$MODEL_ASSET")
PIN
sed -i '' "s/\"version\": \"[^\"]*\"/\"version\": \"$VERSION\"/" plugin/.claude-plugin/plugin.json
ls -la "$OUT"
cat plugin/release.env
