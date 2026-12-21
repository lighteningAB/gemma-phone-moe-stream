#!/usr/bin/env bash
# Prints the source stamp of the Hexagon skels (libggml-htp-<ver>.so): hashes of every file under
# third_party/llama.cpp/ggml/src/ggml-hexagon/htp (the DSP sources, htp_iface.idl included), of patches/BASE and the
# list of patch files, and the toolchain image. scripts/build-hexagon-skel.sh writes it next to each skel
# (libggml-htp-<ver>.so.stamp); android/build-native.sh packages a skel only if its stamp equals this output.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HTP="$ROOT/third_party/llama.cpp/ggml/src/ggml-hexagon/htp"
[ -d "$HTP" ] || { echo "no $HTP: run scripts/apply-patches.sh first" >&2; exit 1; }
echo "htp $(cd "$HTP" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -d' ' -f1)"
echo "base $(cat "$ROOT/patches/BASE")"
echo "patches $(cd "$ROOT/patches" && ls -1 -- *.patch | LC_ALL=C sort | shasum -a 256 | cut -d' ' -f1)"
echo "image ${HEXAGON_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"
