# Gate 10 B: llama-moe-session at the service defaults (k 8, plain GGUF)

Config `bench/configs/gpu-moe-session-g10.json` (`bench/prod-gen-g10.py`): g8-long with `-m gemma-4-26B_q4_0-it.gguf`
and no `--override-kv` (k 8 = the model's own count); `-off` adds `--hybrid-gpu off`. Binary
`opencl-prod/llama-moe-session` md5 c87d949d (the gate 8 binary, from a43e63c: no 50 ms gap rule and no heat clamp;
neither matters for runs without a stop). Prompt long-research-q, 2721 tokens. `bench/prod-run.sh`, one at a time,
battery 37.0-38.0 C at start, MemAvailable 10.5-10.6 GB at start (service model unloaded).

| run | route | zone at chunk | TTFT from process start s | GPU read rows/s | model G / hand-off s | chunk ingest s | decode tok/s | ids | harness GPU / CPU max |
|---|---|---|---|---|---|---|---|---|---|
| 170212 | gpu ub 512 | 43.8 | 45.15 | 2720 / 36.13 s = 75.3 | 4.65 / 2.13 | 43.91 | 7.07 | A (32) | 89.6 / 107.1 |
| 171006 | gpu ub 512 | 43.0 | 44.66 | 2720 / 35.97 s = 75.6 | 4.54 / 2.16 | 43.64 | 7.17 | A (32) | 91.1 / 105.9 |
| 170440 | cpu gpu-off | 43.0 | 101.22 | - | - | 100.29 | 6.15 | B (34) | 77.7 / 107.9 |
| 171123 | cpu gpu-off | 42.6 | 100.95 | - | - | 100.02 | 6.22 | B (34) | 77.7 / 107.1 |

- TTFT ratio CPU / GPU: 2.24-2.27x. Heat stop 0/2 (engine max 92.7 / 94.3 C). Throttled yes in all 4.
- Ids: GPU runs identical to each other, CPU runs identical to each other; GPU vs CPU first differ at generated index 12.
  Texts: GPU = the app GPU text, CPU = the app CPU-route text (same sentence, reordered).

## Prompt rate (prompt tokens / prompt time; original goal: >= 2x the CPU baseline 39.76 tok/s, 2,674-token prompt)
| config | with model G + hand-off (tokens / chunk ingest) | GPU part only (llama `prompt eval time`) | CPU same config |
|---|---|---|---|
| k 6 prepacked (gate 8, 6 no-stop runs) | 65.6-67.4 tok/s = 1.65-1.70x of 39.76 | 79.6-81.4 = 2.00-2.05x | 36.1 (ingest) / 36.9 (prompt eval), g7-off |
| k 8 plain (this gate, n 2) | 62.0 / 62.3 = 1.56-1.57x | 74.6 / 74.9 = 1.88x | 27.1-27.2 / 27.6-27.7 (n 2) |
- vs the CPU of the same config: k 6 1.82-1.87x (with) / 2.16-2.21x (GPU part only); k 8 2.28-2.30x (with) / 2.70-2.72x (GPU part only).
- The 39.76 baseline is another prompt length (2,674 tokens) and build; the k 6 CPU here is 36.1-36.9.
- Negative: the CLI GPU read at k 8 (75.3-75.6 rows/s, 36 s) is slower than the app at k 8 (84.4 rows/s, 32.2 s, gate 9/10)
  and than the CLI at k 6 (80-83 rows/s). Cause not checked.
