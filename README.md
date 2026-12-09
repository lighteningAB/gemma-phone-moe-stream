# gemma-phone-moe-stream

Gemma 4 26B A4B is a mixture-of-experts model: 30 layers, 128 experts per layer, and for
every token each layer uses 8 routed experts plus 1 shared expert. The Q4_0 file is 14.4 GB,
of which 12.85 GB is routed experts. This repository runs it on a Nothing Phone (3) by keeping
the shared core (1.59 GB) in RAM and reading routed experts from flash storage into a
fixed-size pool as the router asks for them. The engine is a patch series (14 patches) on a
pinned llama.cpp commit plus the files in `engine/moe-flash/`.

Full write-up: [docs/writeup.md](docs/writeup.md).

## Demo

[![Gemma 4 26B chat on the phone, streaming at 12.52 tokens per second](docs/demo/chat-preview.gif)](docs/demo/reel.mp4)

Screen recordings from the phone, in the demo apps under `android/`. Token generation plays at real
speed; sped-up waits carry a badge. Speeds are the ones the engine logged in the same run.

| Video | What it shows | Measured |
| --- | --- | --- |
| [reel.mp4](docs/demo/reel.mp4) (57 s) | All four below, cut together | |
| [chat.mp4](docs/demo/chat.mp4) | 26B chat answer | 12.52 tok/s decode |
| [agent.mp4](docs/demo/agent.mp4) | Request turned into a JSON tool call | 4.79 tok/s (JSON grammar) |
| [extract.mp4](docs/demo/extract.mp4) | Fields pulled from text into JSON | 5.33 tok/s (JSON grammar) |
| [arena.mp4](docs/demo/arena.mp4) | Same puzzle to Gemma 4 E4B, then 26B | 6.8 vs 5.8 tok/s, 5.3 s model switch |

The JSON demos decode slower than chat, probably from grammar-constrained sampling (not profiled). The app
numbers come from one short session, not from the benchmark harness.

## Result

![Decode speed on the phone: stock llama.cpp 4.54, engine 8.94, then 12.55, 13.08, 13.59 and 14.11 tokens per second](docs/decode-speed.svg)

Decode speed in tokens per second, median of 5 runs per prompt. Phone CPU, 6 threads,
128 generated tokens, greedy, each run started from a cooled phone (skin temperature
38 C or lower). "Hot" is the prose prompt run back to back without cooling (16 repeats,
12 for stock; skin 54-57 C, big-core clock capped at 1920 MHz). RSS is peak resident memory.

| Config | Prose | Code | JSON | Hot, prose | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| Stock llama.cpp `--no-repack` (mmap) | 4.54 (3.86-5.19) | 3.45 (2.54-3.65) | 3.05 (2.30-3.95) | 3.23 (1.29-3.97, falling) | ~11.4 GB |
| Engine, 2 GB pool, 8 experts | 6.18 | 5.68 | 5.28 | 4.6 | 4.5 GB |
| Engine, 4 GB pool, 8 experts | 7.77 | 6.93 | 7.04 | 5.3 | 6.5 GB |
| Engine, 4 GB pool, 6 experts | 8.94 | 7.79 | 8.36 | 6.0 | 6.5 GB |
| Engine, 4 GB pool, 6 experts, Q3_K `gate_up` | 9.09 | 8.43 | 8.73 | 6.2 | 6.4 GB |

Later work (branch `expert-kernel`, [docs/notebook/06-toward-the-limit.md](docs/notebook/06-toward-the-limit.md)
and [07](docs/notebook/07-hits-first.md)) took the 4 GB, 6-expert configuration further, with the
same output text at each step. Same conditions (cool, 6 threads, 128 tokens), n = 3:

| Config (4 GB pool, 6 experts) | Prose | Code | Peak RSS |
| --- | --- | --- | --- |
| Row above | 8.94 | 7.79 | 6.5 GB |
| + threaded soft-cap, experts pre-repacked on flash, two-stage output head, pool prefault, hits first | 13.59 | 11.29 | 6.9 GB |
| + lookahead prefetch with a Q8_0 predictor router | **14.11** | **11.94** | 6.9 GB |

With a 5 GB pool and lookahead 4 (no Q8_0 router): 14.70 prose, 12.85 code (RSS 7.9 GB). At a
2,674-token context the best configuration decodes 8.46 tok/s (attention 37 ms per token). Run back to
back on the charger, decode falls to 0.81-0.83 of the cool speed after about 15 runs: every CPU
cluster is clock-capped when hot (X4 3.21 -> 1.92 GHz). Where the time goes, and the ideas that did
not work, are in notebook 06.

Engine spread across repeats is under 1.5% (cool) and about 1% (hot); stock ranges are in
parentheses. The stock and engine rows differ in build and context size, see Limitations.
Using 6 experts instead of 8 showed no measurable loss on 290 scored task items on the Mac
(89.7% correct for both); 4 experts lost 6.2 points. Stock llama.cpp with its default
settings (weights repacked into anonymous memory) hung the phone and needed a reboot.

## How it works

A routed expert is one of the 128 per-layer feed-forward blocks that the router picks per
token; the shared expert is a dense block every token uses. Each layer gets a slot pool: a
tensor shaped like the layer's expert tensor but holding only `n_slots` experts (21 per
layer for a 2 GB pool, 42 for 4 GB). A small custom graph operation sits between the
router's top-k and llama.cpp's expert matmul. It takes the real expert ids, reads any
missing expert from the GGUF file into a slot (evicting by LRU or LFU), and hands slot ids
to the unmodified matmul. Reads use `O_DIRECT` on four I/O threads, because on this phone
direct 3 MiB random reads reach 1.6-3.9 GB/s while the same reads through mmap page faults
reach 0.03-0.14 GB/s. The reads are started as soon as the router has decided and joined
just before the expert matmul, so they overlap the shared expert's computation. Prompt
batches, which touch more experts than the pool has slots, run on a separate one-layer
staging buffer (428 MB) and do not disturb the pool. The hit rate is the fraction of
selected experts already in the pool; with a 4 GB pool it was about 0.90 on a short prompt.

## Build and reproduce

Requirements: macOS host with CMake, Ninja and Python 3; Android NDK 27.1.12297006; `adb`;
the model file `gemma-4-26B_q4_0-it.gguf` from `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`.
`third_party/` is not committed: `scripts/apply-patches.sh` clones llama.cpp, and the
OpenCL build expects the Khronos `OpenCL-Headers` and `OpenCL-ICD-Loader` repositories
cloned by hand into `third_party/opencl/`.

Host (Mac):

```
scripts/apply-patches.sh                 # clone llama.cpp at patches/BASE, apply patches/*.patch
METAL=OFF scripts/build-host.sh          # CPU build -> build/host-cpu (default: Metal -> build/host)
E2E=0 scripts/test-engine.sh             # slot remap unit test; without E2E=0 it also needs the Granite MoE model
build/host-cpu/bin/llama-completion -m MODEL.gguf -f bench/prompts/prose-turn.txt \
  -n 128 -c 4096 -t 6 --temp 0 --seed 1 -no-cnv --no-display-prompt \
  --moe-flash-mib 4096 --moe-flash-policy lfu --moe-flash-direct --moe-flash-io-threads 4
```

Android:

```
scripts/build-android.sh cpu             # -> build/android-cpu/bin
scripts/build-android.sh opencl          # -> build/android-opencl/bin
scripts/push.sh cpu
scripts/push.sh opencl                   # -> /data/local/tmp/gemma/<variant>/
adb push MODEL.gguf /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf
```

Benchmark (one job at a time; the harness pushes its own runner and prompts):

```
python3 bench/run.py --serial YOUR_SERIAL --config bench/configs/final-cool-engine.json
python3 bench/run.py --serial YOUR_SERIAL --config bench/configs/final-cool-stock-cpu.json
python3 bench/run.py --serial YOUR_SERIAL --config bench/configs/final-hot2-engine.json
python3 bench/run.py --serial YOUR_SERIAL --config bench/configs/final-hot-stock-cpu.json
```

Results go to `results/<config>-<timestamp>/` (`runs.csv`, `summary.csv`). Always run phone
workloads through the harness: its on-device watchdog kills the process when free memory
stays low or a deadline passes. A stock run started directly over adb ended in a kernel
panic. Useful engine options: `--moe-flash-mib N` (pool size), `--moe-flash-policy lru|lfu`,
`--moe-flash-direct`, `--moe-flash-io-threads N`, `--moe-flash-no-overlap`, `--moe-trace FILE`,
and `--override-kv gemma4.expert_used_count=int:6` for 6 experts per token.

The fastest configuration (14.11 tok/s above) also needs, on the phone:

- the experts converted to the CPU's repacked layout: `moe-repack FILE.gguf` (built by
  `scripts/build-android.sh`; run it on the phone on a copy of the model; `--undo` restores the file);
  such a file only works with the engine;
- environment variables: `MOE_FLASH_HEAD_SCREEN=1024` (two-stage output head),
  `MOE_FLASH_HITS_FIRST=1` (compute pool hits while misses are still being read),
  `MOE_FLASH_LOOKAHEAD=4 MOE_FLASH_LOOKAHEAD_Q8=1` (prefetch the next layer's likely experts).
  Pool prefault at load is on by default (`MOE_FLASH_PREFAULT=0` turns it off).

Config: `bench/configs/expk-l14-lookahead-v2.json`. Other switches in `engine/moe-flash/` are
experiments that did not pay; notebook 06 lists them.

The Q3_K row needs a second model file made with `KEEP=1 tools/quality/precision_all.sh q3_k-im`
(requires `llama-quantize` in `build/precision/bin` and an importance matrix; see
`docs/notebook/03-expert-precision.md`) and pushed to the phone under the name in the config.

## Repository layout

| Path | Contents |
| --- | --- |
| `engine/moe-flash/` | The engine: slot pool, eviction policies, I/O threads, routing trace, unit test |
| `patches/` | Patch series for llama.cpp at the commit in `patches/BASE` |
| `scripts/` | Apply/export patches, host and Android builds, push, engine tests |
| `bench/` | Phone benchmark harness, configs and prompts ([bench/README.md](bench/README.md)) |
| `tools/flash-bench/` | Storage micro-benchmark (direct, buffered and mmap reads) |
| `tools/trace/` | Routing trace collection, cache simulator, analysis |
| `tools/quality/` | Perplexity, task scoring and expert-precision experiments |
| `results/` | Raw CSVs and logs from every run cited in the docs |
| `docs/` | Write-up, engine design, notebook entries, prior-art notes |

## Limitations

- All benchmark numbers come from shell binaries run over adb. An Android service app now exists (`android/`, [docs/android-service.md](docs/android-service.md)); in one short cool session it matched shell decode speed (7.75-8.03 tok/s, 4 GB pool, 8 experts) with about 1.1 GB higher RSS. It has not been run hot or under memory contention.
- The phone was charging over USB with the screen on in every run, so there are no energy numbers.
- Stock ran on the CPU build with `-c 2048`; the engine ran on the OpenCL build with `-ngl 0 -c 4096`.
  Stock on the OpenCL build loads the model into anonymous memory and the watchdog kills it.
- One phone, three short prompts, 128-token generations. Speed falls with heat (about 30% at the
  hot steady state) and with context length (126 to 196 ms per token from about 170 to 2,700 tokens).
- An 8 GB pool with a 2,674-token prompt is killed by the watchdog.
- Quality of 6 and 4 experts per token was measured on the Mac, on public benchmarks that may be in
  the training data. The Q3_K variant was requantized from Q4_0 and has no task-level score.
- Output text matches stock `--no-repack` exactly only when the engine also runs with `--no-repack`;
  text also changes with prompt batch size.
- ThreadSanitizer was not run.

The write-up gives the conditions behind each of these and lists the negative results.
