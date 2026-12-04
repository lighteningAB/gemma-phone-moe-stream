#!/bin/sh
# Everything in order, one model process at a time. Resumable: finished items are skipped.
# Usage: sh tools/demo-gap/run_all.sh      (from the repository root; about 75 minutes on an M4 Pro)
set -e
cd "$(dirname "$0")/../.."
python3 tools/demo-gap/build_items.py
python3 tools/demo-gap/part1_e4b.py                              # E4B on the 290-item set, then the Part 1 table
python3 tools/demo-gap/run.py --models e4b                       # demo families at the apps' token limits
python3 tools/demo-gap/run.py --models e4b --retry-truncated 1024
python3 tools/demo-gap/run.py --models 26b
python3 tools/demo-gap/run.py --models 26b --retry-truncated 1024
python3 tools/demo-gap/part1_e4b.py --mc-noprefill-26b           # 26B multiple choice without the prefilled thought channel
python3 tools/demo-gap/part1_e4b.py --report-only
python3 tools/demo-gap/score.py
python3 tools/demo-gap/judge.py prepare
echo "Now rate results/demo-gap/interpreter/blind.md into ratings.json, then: python3 tools/demo-gap/judge.py score && python3 tools/demo-gap/examples.py"
