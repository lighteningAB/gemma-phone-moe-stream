#!/usr/bin/env bash
# Reset third_party/llama.cpp to patches/BASE on branch moe-flash and apply patches/*.patch.
# Safe to rerun. Refuses to discard uncommitted changes in the clone unless FORCE=1.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA="$ROOT/third_party/llama.cpp"
BASE="$(cat "$ROOT/patches/BASE")"
BRANCH=moe-flash

[ -d "$LLAMA/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA"
cd "$LLAMA"
git cat-file -e "$BASE^{commit}" 2>/dev/null || git fetch origin "$BASE"

if [ -n "$(git status --porcelain --untracked-files=no)" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "third_party/llama.cpp has uncommitted changes; commit them and run export-patches.sh, or rerun with FORCE=1" >&2
  exit 1
fi
git am --abort 2>/dev/null || true
git checkout -q -f -B "$BRANCH" "$BASE"
shopt -s nullglob
PATCHES=("$ROOT"/patches/*.patch)
if [ ${#PATCHES[@]} -gt 0 ]; then
  git am -q --3way "${PATCHES[@]}"
fi
echo "$BRANCH: $(git log --oneline "$BASE..HEAD" | wc -l | tr -d ' ') patch(es) on $(git rev-parse --short "$BASE")"
