# gemma-phone-moe-stream

Running Gemma 4 26B A4B on a Nothing Phone (3) by keeping the model's shared
core in RAM and streaming its routed experts from flash storage.

Status: work in progress. Numbers and write-up land here as each gate passes.

## Layout

- `docs/` — write-up, notebook posts, research notes
- `scripts/` — build and device scripts
- `bench/` — benchmark harness
- `results/` — raw CSVs from runs
