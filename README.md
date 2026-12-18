# gemma-phone-moe-stream

**Gemma 4 26B on a phone, at 14 tokens/s.** The model file is 14.4 GB. The engine runs it in 6.9 GB of
RAM: it keeps the model's core and a pool of experts in memory and streams other experts from flash
when the model asks for them.

https://github.com/user-attachments/assets/3f0bf529-153b-4f49-8221-7192718cbf59

| | |
| --- | --- |
| **Model** | Gemma 4 26B A4B, QAT Q4_0 (14.4 GB), mixture of experts |
| **Phone** | Nothing Phone (3), CPU only, 6 threads |
| **Decode** | **14.11 tok/s** prose, **11.94 tok/s** code (stock llama.cpp: 4.54 / 3.45) |
| **Memory** | 6.9 GB peak RSS (stock: ~11.4 GB) |
| **Engine** | 14 patches on llama.cpp + [`engine/moe-flash/`](engine/moe-flash/) |

Full write-up: [docs/writeup.md](docs/writeup.md).

## How it works

- **The split.** 12.85 GB of the file is routed experts (128 per layer, 30 layers). The other 1.59 GB,
  the "core", stays in RAM.
- **The pool.** Each layer gets a fixed set of expert slots (4 GB in all). A small graph op between the
  router and llama.cpp's expert matmul loads any missing expert into a slot (LRU/LFU eviction) and hands
  slot ids to the stock matmul.
- **The reads.** `O_DIRECT` on 4 I/O threads: 1.6-3.9 GB/s, against 0.03-0.14 GB/s through mmap page
  faults. Reads start as soon as the router decides and overlap the shared expert's compute.
- **The extras.** Experts stored pre-repacked on flash, a two-stage output head, computing pool hits
  while misses load, and prefetching the next layer's likely experts.

<details>
<summary>More detail</summary>

Each layer's slot pool is a tensor shaped like the layer's expert tensor but holding only `n_slots`
experts (21 per layer for a 2 GB pool, 42 for 4 GB). Prompt batches touch more experts than the pool
holds, so they run on a separate one-layer staging buffer (428 MB) that does not disturb the pool.
The hit rate (selected experts already in the pool) was about 0.90 with a 4 GB pool on a short prompt.

</details>

## Demo

Screen recordings from the demo apps in `android/`. Token generation plays at real speed; sped-up waits
carry a badge.

| Video | Shows | Measured |
| --- | --- | --- |
| [reel.mp4](docs/demo/reel.mp4) | Full reel: demos, a trick question, and a game the phone wrote (86 s) | |
| [chat.mp4](docs/demo/chat.mp4) | Chat answer | 12.52 tok/s |
| [agent.mp4](docs/demo/agent.mp4) | Request -> JSON tool call | 4.79 tok/s |
| [extract.mp4](docs/demo/extract.mp4) | Text -> JSON fields | 5.33 tok/s |
| [arena.mp4](docs/demo/arena.mp4) | Same puzzle: Gemma 4 E4B, then 26B | 6.8 vs 5.8 tok/s |

- The JSON demos are slower than chat, probably from grammar-constrained sampling (not profiled).
- Arena includes a 5.3 s model switch.
- App numbers come from one short session, not the benchmark harness.

## Results

![Decode speed on the phone: stock llama.cpp 4.54, engine 8.94, then 12.55, 13.08, 13.59 and 14.11 tokens per second](docs/decode-speed.svg)

| Config (4 GB pool, 6 experts unless noted) | Prose | Code | Peak RSS |
| --- | --- | --- | --- |
| Stock llama.cpp `--no-repack` (mmap) | 4.54 | 3.45 | ~11.4 GB |
| Engine, first version | 8.94 | 7.79 | 6.5 GB |
| + soft-cap, pre-repacked experts, two-stage head, prefault, hits first | 13.59 | 11.29 | 6.9 GB |
| + lookahead prefetch (Q8_0 predictor router) | **14.11** | **11.94** | 6.9 GB |

Conditions: phone CPU, 6 threads, 128 tokens, greedy, phone on the charger with the screen on, each run
started from a cool phone (skin 38 C or lower). The output text is the same at every engine step.

- **6 vs 8 experts:** no measurable loss on 290 scored task items (89.7% for both); 4 experts lost 6.2 points.
- **Bigger pool:** 5 GB with lookahead 4 gives 14.70 prose / 12.85 code (RSS 7.9 GB).
- **Long context:** 8.46 tok/s at 2,674 tokens (for these runs the harness recorded no power source; see
  [bench/README.md](bench/README.md)).
- **Sustained:** run back to back on the charger, it falls to 0.81-0.83 of the cool speed, because every
  CPU cluster gets clock-capped.
- **Stock with default settings** hung the phone and needed a reboot.

### How close to the hardware limit

Decode is bound by RAM read speed: measured 47 GB/s on this phone (Snapdragon 8s Gen 4, LPDDR5X).
Flash (3.8 GB/s, about 60 MB of expert misses per token) and CPU arithmetic both sit 3x or more above it.

| Model | Bytes read per token | Ceiling at 47 GB/s | Best bench | Share of ceiling |
| --- | --- | --- | --- | --- |
| 26B MoE, 6 experts | 2.03 GB | 23 tok/s | 14.11 | 61% |
| E4B dense | 2.83 GB | 16.6 tok/s | 11.3 | 68% |

The 26B's remaining gap is mostly flash waits the lookahead missed (about 12 ms of 71 ms per token)
and matmuls running at 70-90% of read speed. Math, measurements and what is not verified:
[decode ceiling note](docs/research/2026-12-09-decode-ceiling.md).

<details>
<summary>First-round table (stock vs engine, incl. JSON prompt and hot runs)</summary>

Median of 5 runs per prompt. "Hot" is the prose prompt run back to back without cooling (16 repeats,
12 for stock; skin 54-57 C, big-core clock capped at 1920 MHz). Engine spread across repeats is under
1.5% (cool) and about 1% (hot); stock ranges are in parentheses.

| Config | Prose | Code | JSON | Hot, prose | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| Stock llama.cpp `--no-repack` (mmap) | 4.54 (3.86-5.19) | 3.45 (2.54-3.65) | 3.05 (2.30-3.95) | 3.23 (1.29-3.97, falling) | ~11.4 GB |
| Engine, 2 GB pool, 8 experts | 6.18 | 5.68 | 5.28 | 4.6 | 4.5 GB |
| Engine, 4 GB pool, 8 experts | 7.77 | 6.93 | 7.04 | 5.3 | 6.5 GB |
| Engine, 4 GB pool, 6 experts | 8.94 | 7.79 | 8.36 | 6.0 | 6.5 GB |
| Engine, 4 GB pool, 6 experts, Q3_K `gate_up` | 9.09 | 8.43 | 8.73 | 6.2 | 6.4 GB |

Later steps: [notebook 06](docs/notebook/06-toward-the-limit.md) and [07](docs/notebook/07-hits-first.md),
n = 3. Notebook 06 also covers where the time goes and the ideas that did not work.

</details>

## Build and reproduce

**Needs:** macOS with CMake, Ninja and Python 3; Android NDK 27.1.12297006; `adb`; the model
`gemma-4-26B_q4_0-it.gguf` from `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`.

> [!WARNING]
> Run phone workloads only through `bench/run.py`. Its on-device watchdog kills the process when free
> memory stays low. A stock run started directly over adb ended in a kernel panic.

```bash
# Host (Mac)
scripts/apply-patches.sh                 # clone llama.cpp at patches/BASE, apply patches/*.patch
METAL=OFF scripts/build-host.sh          # CPU build -> build/host-cpu
E2E=0 scripts/test-engine.sh             # slot remap unit test

# Android
scripts/build-android.sh cpu             # -> build/android-cpu/bin
scripts/push.sh cpu                      # -> /data/local/tmp/gemma/cpu/
adb push MODEL.gguf /data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.gguf

# Benchmark (one job at a time)
python3 bench/run.py --serial YOUR_SERIAL --config bench/configs/final-cool-engine.json
```

Results go to `results/<config>-<timestamp>/` (`runs.csv`, `summary.csv`).

<details>
<summary>Fastest configuration (14.11 tok/s)</summary>

Config: `bench/configs/expk-l14-lookahead-v2.json`. On the phone it also needs:

- Experts in the CPU's repacked layout: run `moe-repack FILE.gguf` on the phone on a copy of the model
  (`--undo` restores it). Such a file only works with the engine.
- Environment variables:
  - `MOE_FLASH_HEAD_SCREEN=1024`: two-stage output head.
  - `MOE_FLASH_HITS_FIRST=1`: compute pool hits while misses are still being read.
  - `MOE_FLASH_LOOKAHEAD=4 MOE_FLASH_LOOKAHEAD_Q8=1`: prefetch the next layer's likely experts.
  - Pool prefault at load is on by default (`MOE_FLASH_PREFAULT=0` turns it off).

Other switches in `engine/moe-flash/` are experiments that did not pay; notebook 06 lists them.

</details>

<details>
<summary>Other builds, configs and engine options</summary>

- OpenCL build: `scripts/build-android.sh opencl` and `scripts/push.sh opencl`. It needs the Khronos
  `OpenCL-Headers` and `OpenCL-ICD-Loader` repositories cloned by hand into `third_party/opencl/`.
- Host Metal build: `scripts/build-host.sh` (default) -> `build/host`. `scripts/test-engine.sh` without
  `E2E=0` also needs the Granite MoE model.
- Host run example:
  ```
  build/host-cpu/bin/llama-completion -m MODEL.gguf -f bench/prompts/prose-turn.txt \
    -n 128 -c 4096 -t 6 --temp 0 --seed 1 -no-cnv --no-display-prompt \
    --moe-flash-mib 4096 --moe-flash-policy lfu --moe-flash-direct --moe-flash-io-threads 4
  ```
- Other first-round configs: `final-cool-stock-cpu.json`, `final-hot2-engine.json`,
  `final-hot-stock-cpu.json`.
- Engine options: `--moe-flash-mib N` (pool size), `--moe-flash-policy lru|lfu`, `--moe-flash-direct`,
  `--moe-flash-io-threads N`, `--moe-flash-no-overlap`, `--moe-trace FILE`, and
  `--override-kv gemma4.expert_used_count=int:6` for 6 experts per token.
- Q3_K row: make a second model file with `KEEP=1 tools/quality/precision_all.sh q3_k-im` (needs
  `llama-quantize` in `build/precision/bin` and an importance matrix; see
  `docs/notebook/03-expert-precision.md`), then push it to the phone under the name in the config.

</details>

## Repository layout

| Path | Contents |
| --- | --- |
| `engine/moe-flash/` | The engine: slot pool, eviction, I/O threads, routing trace, unit test |
| `patches/` | Patch series for llama.cpp at the commit in `patches/BASE` |
| `scripts/` | Patches, host and Android builds, push, engine tests |
| `bench/` | Phone benchmark harness, configs, prompts ([bench/README.md](bench/README.md)) |
| `android/` | Engine service app and the four demo apps ([docs/android-service.md](docs/android-service.md)) |
| `tools/` | Flash micro-benchmark, routing traces, quality experiments |
| `results/` | Raw CSVs and logs from every run cited in the docs |
| `docs/` | Write-up, engine design, notebooks, demo videos |

## Limitations

- **One phone, short prompts:** three prompts, 128-token generations.
- **Heat and context:** speed falls about 30% at the hot steady state, and per-token time rises from
  126 to 196 ms between about 170 and 2,700 tokens of context.
- **No energy numbers:** every run was on USB power with the screen on.
- **Not a like-for-like build:** stock ran on the CPU build with `-c 2048`; the engine ran on the OpenCL
  build with `-ngl 0 -c 4096`. Stock on the OpenCL build loads into anonymous memory and the watchdog kills it.
- **Memory ceiling:** the watchdog kills an 8 GB pool with a 2,674-token prompt.
- **Quality checks:** done on the Mac, on public benchmarks that may be in the training data. The Q3_K
  variant has no task-level score.
- **Exact-match text:** the output matches stock `--no-repack` only when the engine also runs with
  `--no-repack`. It also changes with the prompt batch size.
- **App:** benchmarks use shell binaries over adb. The app was measured in short cool sessions only,
  not hot or under memory pressure.
- **Untested:** ThreadSanitizer was not run.

The write-up gives the conditions behind each of these and lists the negative results.
