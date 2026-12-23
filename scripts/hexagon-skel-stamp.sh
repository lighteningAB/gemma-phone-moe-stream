#!/usr/bin/env bash
# Prints the source stamp of the Hexagon skels (libggml-htp-<ver>.so): hashes of every file under
# third_party/llama.cpp/ggml/src/ggml-hexagon/htp (the DSP sources, htp_iface.idl included), of the headers the DSP
# sources include from the rest of the tree (ggml-common.h, ggml.h: found through htp/CMakeLists.txt's include
# directories), of patches/BASE and the list of patch files, and the toolchain image. scripts/build-hexagon-skel.sh
# writes it next to each skel (libggml-htp-<ver>.so.stamp); android/build-native.sh packages a skel only if its stamp
# equals this output.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
G="$ROOT/third_party/llama.cpp/ggml"
HTP="$G/src/ggml-hexagon/htp"
[ -d "$HTP" ] || { echo "no $HTP: run scripts/apply-patches.sh first" >&2; exit 1; }
echo "htp $(cd "$HTP" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 shasum -a 256 | shasum -a 256 | cut -d' ' -f1)"
# every quoted include of the DSP sources that is not in htp/ but in one of the other include directories of
# htp/CMakeLists.txt (ggml/include, ggml/src, ggml/src/ggml-hexagon); SDK headers are part of the image
OUTSIDE=()
while read -r h; do
  [ -f "$HTP/$h" ] && continue
  for d in include src src/ggml-hexagon; do
    if [ -f "$G/$d/$h" ]; then
      case "$(cd "$(dirname "$G/$d/$h")" && pwd)/" in "$HTP"/*) ;; *) OUTSIDE+=("$d/$h") ;; esac
      break
    fi
  done
done < <(cd "$HTP" && grep -rhoE '#[[:space:]]*include[[:space:]]*"[^"]+"' . | sed -E 's/.*"(.*)"/\1/' | LC_ALL=C sort -u)
[ ${#OUTSIDE[@]} -gt 0 ] || { echo "error: found no header the DSP sources include from outside htp/ (ggml-common.h expected)" >&2; exit 1; }
echo "headers $(cd "$G" && shasum -a 256 "${OUTSIDE[@]}" | shasum -a 256 | cut -d' ' -f1) (${OUTSIDE[*]})"
echo "base $(cat "$ROOT/patches/BASE")"
echo "patches $(cd "$ROOT/patches" && ls -1 -- *.patch | LC_ALL=C sort | shasum -a 256 | cut -d' ' -f1)"
echo "image ${HEXAGON_IMAGE:-ghcr.io/snapdragon-toolchain/arm64-android:v0.8}"
