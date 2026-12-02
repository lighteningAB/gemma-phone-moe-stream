#!/usr/bin/env bash
# Regenerate patches/*.patch from the commits on branch moe-flash in third_party/llama.cpp
# (one patch per commit since patches/BASE). Commit your changes in the clone first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp"
BASE="$(cat "$ROOT/patches/BASE")"
BRANCH=moe-flash

cd "$LLAMA"
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "third_party/llama.cpp has uncommitted changes; commit them on $BRANCH first" >&2
  exit 1
fi
rm -f "$ROOT"/patches/*.patch
git format-patch -q --zero-commit --no-signature --no-stat -o "$ROOT/patches" "$BASE..$BRANCH"
ls "$ROOT"/patches/*.patch
