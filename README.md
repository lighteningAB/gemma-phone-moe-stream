# gemma-phone-moe-stream

Running Gemma 4 26B A4B on a Nothing Phone (3) by keeping the model's shared
core in RAM and streaming its routed experts from flash storage.

Status: work in progress. Numbers and write-up land here as each gate passes.

## Layout

- `docs/` — write-up, notebook posts, research notes
- `engine/moe-flash/` — our expert-streaming engine, built into llama.cpp
- `patches/` — llama.cpp patch series on the commit in `patches/BASE`
  (`scripts/apply-patches.sh`, then `scripts/build-host.sh` or `scripts/build-android.sh`;
  edit in `third_party/llama.cpp` on branch `moe-flash`, commit, `scripts/export-patches.sh`)
- `scripts/` — build and device scripts
- `tools/trace/` — reader for `--moe-trace` routing traces
- `bench/` — benchmark harness
- `results/` — raw CSVs from runs
