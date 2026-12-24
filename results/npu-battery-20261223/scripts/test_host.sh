#!/usr/bin/env bash
# test_host.sh : everything that can be checked without a phone, side by side. About 1 minute.
set -uo pipefail
cd "$(dirname "$0")"; T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT; F=0
python3 test_settings.py > "$T/1" 2>&1 & A=$!
python3 test_collect.py ../logs/TEST-20261223-040257 > "$T/2" 2>&1 & B=$!
(cc -O2 -Wall -I../src -o "$T/order" test_order.c && "$T/order") > "$T/3" 2>&1 & C=$!
(for f in ./*.sh ../phone/*.sh; do bash -n "$f" || exit 1; done; echo "shell scripts: no syntax errors") > "$T/4" 2>&1 & D=$!
python3 test_runner.py > "$T/5" 2>&1 & E=$!
i=1; for p in $A $B $C $D $E; do wait $p || { F=1; echo "FAILED:"; }; if [ $i = 2 ] && [ $F = 0 ]; then echo "collect.py: $(tail -1 "$T/$i")"; else tail -40 "$T/$i"; fi; i=$((i + 1)); done
[ $F = 0 ] && echo "HOST TESTS PASSED" || echo "HOST TESTS FAILED"; exit $F
