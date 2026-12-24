# gemma-phone-moe-stream

**Gemma 4 26B on a phone, at 14 tokens/s.** The model file is 14.4 GB. The engine runs it in 6.9 GB of
RAM: it keeps the model's core and a pool of experts in memory and streams other experts from flash
when the model asks for them.

https://github.com/user-attachments/assets/3f0bf529-153b-4f49-8221-7192718cbf59

| | |
| --- | --- |
| **Model** | Gemma 4 26B A4B, QAT Q4_0 (14.4 GB), mixture of experts |
| **Phone** | Nothing Phone (3): decode on the CPU (6 threads); long prompts read on the Adreno 825 GPU |
| **Decode** | **14.11 tok/s** prose, **11.94 tok/s** code (stock llama.cpp: 4.54 / 3.45) |
| **Long prompt** | First token after a 2,722-token prompt in **40.9 s** in the app (CPU only: 98-105 s) |
| **Memory** | 6.9 GB peak RSS (stock: ~11.4 GB) |
| **Engine** | 36 patches on llama.cpp + [`engine/moe-flash/`](engine/moe-flash/) |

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
- **GPU reads long prompts; CPU decodes.** A long prompt is read on the Adreno 825 GPU (OpenCL), with the
  experts staged from a second expert file in a GPU layout. The state then goes to the CPU engine, which
  writes the answer. Short prompts, decode and a hot GPU stay on the CPU.

<details>
<summary>More detail</summary>

Each layer's slot pool is a tensor shaped like the layer's expert tensor but holding only `n_slots`
experts (21 per layer for a 2 GB pool, 42 for 4 GB). Prompt batches touch more experts than the pool
holds, so they stream through a 16-slot staging ring (54 MB) instead of the old 428 MB whole-layer
copy (~375 MB less memory, byte-identical output; `MOE_FLASH_STAGE_RING=0` restores the old copy).
The hit rate (selected experts already in the pool) was about 0.90 with a 4 GB pool on a short prompt.

The GPU prompt read (`engine/moe-flash/moe-hybrid.h`, used by the engine service and by `llama-moe-session`):

- **Routing.** A cost model picks the route per prompt. On the first prompt the GPU pays off from about
  1,036 tokens (CLI) or 1,221 tokens (service); shorter prompts stay on the CPU. A GPU zone above 51 C at
  routing, or a zone that cannot be read, sends the prompt to the CPU.
- **Heat stop.** A 100 ms sampler reads the GPU zone during the read. Two readings at 95 C or more within
  1 s stop the GPU; the rows read so far are kept and the CPU reads the rest.
- **Other stops.** A cancel, or MemAvailable under 2.5 GB, stops a GPU read.
- **Files.** It needs the GPU expert file `gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin` (made by
  `moe-gpupack`) next to the model. Without it, every prompt goes to the CPU.
- **Switch.** The app's "GPU prompt reading" setting: Auto (default) or Off. The last CPU-only build is
  the tag `cpu-only-v1`.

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
- The videos were recorded before the GPU prompt read. Their prompts are short, so they would take the
  CPU route anyway.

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
- **Another model, Qwen3.6 35B A3B** (19.9 GB file, shell program, CPU only, one run each): 10.5 tok/s in 6.8 GB with a
  4 GB pool, 8.1 tok/s in 4.8 GB with a 2 GB pool ([`results/qwen36-smoke-20261224-main`](results/qwen36-smoke-20261224-main/)).
  Before patch 0028 it was loaded whole and the run stopped at 12 GB. Not tried in the engine app.

### Long prompts: GPU reads, CPU decodes

The 14.11 tok/s above is decode, and decode is always on the CPU, so it does not change. What changes is
the time to the first token after a long prompt.

| 2,722-token prompt | GPU route | CPU only | Speed-up |
| --- | --- | --- | --- |
| App, service defaults (8 experts, plain GGUF) | **40.9 s** | 98-105 s | 2.4-2.6x |
| `llama-moe-session`, 8 experts, plain GGUF | 44.7-45.2 s | 101 s | 2.24-2.27x |
| `llama-moe-session`, 6 experts, pre-repacked | 41.5-42.8 s | 76-79 s | 1.8-1.9x |

- **GPU read speed:** 84.4 rows/s in the app; 80-83 rows/s in the CLI at 6 experts. That is 2.0x the
  earlier CPU prompt rate of 39.76 tok/s.
- **Decode after it:** 6.4-6.5 tok/s in the app on the GPU route, 5.9-6.2 on the CPU route. Not slower.
- **First GPU prompt after an install:** 67 s, because OpenCL compiles its kernels once.
- **Heat stop:** from warm starts (GPU zone 45-50 C) the GPU stopped at 96.7 and 99.0 C. The CPU read the
  rest; first token at 75.5 and 59.1 s, still under CPU only. No stops from cool starts.
- **Back to back:** a second long prompt a few seconds after the first goes to the CPU (GPU still hot).
  After about 15-20 s of cool-down the GPU route returns.
- **Quality:** on 40 long-prompt items, 8 experts, the GPU route got 34/40. It missed no item that the CPU
  route got right (McNemar p 0.50). At 6 experts: 31 vs 30 for the CPU. Short prompts take the CPU route
  and give the same token ids as before.

Conditions: phone only, one job at a time, each run started at battery 38 C or lower and, for the GPU
route, a GPU zone of 45 C or lower; 64-token answers, greedy. Details: [results/service-gate10-app](results/service-gate10-app/README.md),
[results/gpu-moe-session-g10](results/gpu-moe-session-g10/README.md),
[results/quality-session-k8](results/quality-session-k8/report.md).

### Memory profiles, long chats and 8 GB phones

The engine app now adjusts its memory use for smaller phones and longer chats:

- **Memory profiles:** Auto picks a pool and expert count from reported RAM (`>= 13 GiB` -> 16 GB profile:
  4,096 MiB pool, `k = 8`; `>= 9.5 GiB` -> 12 GB: 2,048 MiB, `k = 6`; below -> 8 GB: 1,024 MiB, `k = 6`).
  Existing installs that already saved a pool or `k` stay on Custom. Small pools keep adaptive lookahead
  prefetch instead of turning it off.
- **Smaller prompt buffer:** prompt experts stream through a 16-slot ring (54 MB) instead of a 428 MB
  copy, cutting about 375 MB of RAM with byte-identical output (Mac 26B, 2 GB pool: peak RSS 5.03 to 4.65 GB).
- **8-bit chat state and 16k context:** CPU and MoE loads store the chat state (KV cache) in 8-bit (`q8_0`)
  by default and raise the default context from 4,096 to 16,384 tokens (max 32,768). On the Mac (26B), 16,384
  tokens at 8-bit takes 329 MiB, less than 4,096 at 16-bit (380 MiB), with chat KL 0.0083. **NPU loads keep
  16-bit chat state and the 4,096-token default context** (up to 8,192 if set explicitly), even when 8-bit
  chat state is on. A 16 GB phone that reads prompts on the GPU also keeps
  16-bit and 4,096 tokens, because the 8-bit state slows that read (26B, Phone 3, 2,740 tokens: 38 vs 59 tok/s, same
  answers); choose 8-bit there for longer chats.
- **Trimmed chats:** when an app drops old messages, the service cuts that run from the chat state in place
  and reads only the new text instead of re-reading the rest of the chat. If the sliding window has already
  overwritten needed cells (as in an edited or new chat after a long one), the service reads the prompt again.
- **8 GB profile extras (pool <= 1,536 MiB):** 26B uses a cached Q2_K output head screen with 2,048 candidates
  (169 MB less memory, about 3.5% slower decode on Phone 3). CPU dense loads skip weight repacking so weights
  stay file-backed (E4B on Phone 3: anonymous memory 0.43 vs 2.64 GB; prompt 36 vs 86 tok/s, decode 8.9 vs
  10.5 tok/s). NPU loads never skip repacking.
- **Embeddable engine library (`engine-core`):** the native engine, `EngineHost`, `Settings`, `EngineService`,
  NPU policy/guard and Hexagon DSP libraries now live in the `:engine-core` Android library, so an app can
  run the engine itself without installing a second app. The separate `engine-service` app wraps `:engine-core`.
  See [docs/android-service.md](docs/android-service.md).
- **8 GB phones are not tested yet:** no real 8 GB phone has been run. In a memory-filler simulation on
  Nothing Phone (3), 26B ran at about 8.2 GB effective memory (4.96 tok/s decode, 26.8 tok/s prompt). At
  about 7.4 GB effective memory, 26B was killed by Android's low-memory killer (`lmkd`) and E4B without
  repacking thrashed (1 token in 80 s).

### Small model (Gemma 4 E4B) on the NPU

On a 16 GB phone with a Hexagon V73 or newer DSP (13.5 GiB or more reported RAM), the app runs Gemma 4 E4B (5.15 GB)
on the NPU automatically after a first-load check passes; 12 GB phones (10.5 to 13.5 GiB) use the CPU by default with
the NPU as opt-in, and phones under 10.5 GiB or with V69 or older stay on the CPU. Only Hexagon V73 on Nothing Phone (3)
has been tested; V75, V79, and V81 libraries are built but **not tested**. On Phone (3), the NPU writes replies faster
(15.6 vs 11.4 tok/s in the app) and cuts net energy for a 500-token prompt + 150-token reply from 161.4 J (CPU) to
**105.0 J** in the unplugged test program. With patch 0025 (`GGML_HEXAGON_IDLE_MS=1000`, now on by default in the app),
a loaded and idle NPU draws **0.67 W** (0.666 W), matching the CPU (0.664 W) and the bare phone (0.67 to 0.69 W) in a
separate unplugged idle test ([`results/npu-idle-20261224/README.md`](results/npu-idle-20261224/README.md)), with
identical reply tokens and no wake or decode slowdown. Before that fix, a loaded NPU session idled at 1.00 W against
0.63 W on the CPU, so sitting idle for roughly 2.5 minutes per message used up the 56.4 J net saving (computed
estimate, not directly measured).

Here **prompt** means the text the model reads, and **reply** means the text the model writes. The app's pick is
implemented in [`NpuPolicy.kt`](android/engine-core/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt) and tested in
[`NpuPolicyTest.kt`](android/engine-core/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt):

- **Hexagon V69 or older** (example: Nothing Phone (2)): main processor (CPU). The NPU mode needs V73 or newer.
- **Hexagon V73** (example: Nothing Phone (3), Snapdragon 8s Gen 4, 16 GB): the only chip tested on hardware.
- **Hexagon V75, V79, and V81 (not tested):** the DSP libraries are built and packaged
  ([`scripts/build-hexagon-skel.sh`](scripts/build-hexagon-skel.sh)), but nothing was run on those chips. No speeds
  exist for them. Other DSP versions without a packaged library stay on the CPU.

The **Neural chip** setting (`Auto` / `CPU` / `NPU`) overrides the RAM rule, but it still requires a V73+ library, a
passed first-load check, and no recorded NPU crash. On the CPU, the loader maps the embedding tables (2.7 GiB) from the
model file and keeps a rearranged copy of the layers and head (2.6 GiB) in RAM. On the NPU, the embedding tables
(2.7 GiB) stay mapped from the file (`--load-mode mmap`) while the layers and head (2.7 GiB) are copied into NPU
memory, leaving about 2.5 GB more `MemAvailable` than a private copy. A crash marker watches every NPU load, reply,
check, and unload: a native crash turns the NPU off until the user taps "Re-run NPU check", while low-memory kills do
not count as a chip fault during replies.

![Which setup a phone gets for Gemma 4 E4B by Hexagon chip generation and RAM](docs/img/npu-setup-decision.svg)

![Which processor reads the prompt and which writes the reply in each Gemma 4 E4B setup, with memory copies](docs/img/npu-modes-processors.svg)

App runs (on USB) and test-program battery runs (unplugged) use different binaries and prompt lengths, so the table
keeps them separate:

| Setup | Chip / status | Where measured | Prompt (tok/s) | Reply (tok/s) | 500 + 150 net energy | Loaded idle |
| --- | --- | --- | --- | --- | --- | --- |
| **CPU** | V73, Phone (3) | App (on USB, 517 in / 256 out, mean of 3) | 126.8 | 11.4 | — | — |
| **NPU** | V73, Phone (3) | App (on USB, 517 in / 256 out, mean of 3) | 73.8 | 15.6 | — | — |
| **NPU (mapped embeddings)** | V73, Phone (3) | App (on USB, 517 in / 256 out, 3 runs) | 73.5–73.7 | 14.7–14.8 | — | — |
| **CPU** | V73, Phone (3) | Test program `split-gate` (unplugged, 12-run test) | 120.3 | 11.7 | **161.4 J** (172.3 gross) | 0.63 W |
| **GPU** | V73, Phone (3) | Test program `split-gate` (unplugged; not in app for E4B) | 245.4 | 12.5 | **131.3 J** (140.4 gross) | 0.66 W |
| **NPU** | V73, Phone (3) | Test program `split-gate` (unplugged, before idle fix) | 73.9 | 15.7 | **105.0 J** (121.2 gross) | 1.00 W |
| **CPU reads, NPU writes** (`split-cpu`) | V73, Phone (3) | Test program `split-gate` only (**not in the app**, before idle fix) | 119.0 | 15.4 | **115.4 J** (129.2 gross) | 1.01 W |
| **NPU** | **V75 / V79 / V81** | **Not tested** (libraries built, nothing run) | — | — | — | — |

Battery details (12 of 12 runs good):

- **Energy per 500-token prompt + 150-token reply (net of idle):** NPU **105.0 J**, CPU reads + NPU writes (test program
  only) **115.4 J**, GPU **131.3 J**, CPU **161.4 J**.
- **Idle draw before the fix (computed estimate):** in that first battery test (before patch 0025), the loaded NPU drew
  1.00 W vs 0.63 W on the CPU (+0.37 W), so sitting idle for roughly **2.5 minutes** per message used up the 56.4 J net
  saving (`56.4 / 0.37 = 152 s`).
- **Idle-power fix (separate unplugged test, patch 0025):** withdrawing DSP power votes after 1 s of idle
  (`GGML_HEXAGON_IDLE_MS=1000`, now on by default in the app) cut loaded NPU idle draw in a separate 12-run `split-gate`
  test on Phone (3) from **0.96 W** to **0.666 W**, matching CPU (**0.664 W**) and the bare phone (**0.67–0.69 W**).
  First-token wake time was 816.1 ms vs 817.8 ms, reply speed was 16.72 vs 16.67 tok/s, and reply tokens were identical
  ([`results/npu-idle-20261224/README.md`](results/npu-idle-20261224/README.md)). That test did not re-measure 500 + 150
  job energy.

![Horizontal bar chart of idle power with Gemma 4 E4B loaded and nothing asked: NPU before the fix 0.96 W, NPU with the fix 0.67 W, CPU 0.66 W, nothing loaded 0.67 to 0.69 W](docs/img/npu-idle-power.svg)
- **Long prompts (computed estimate):** the GPU reads prompts more cheaply than the NPU (0.0416 vs 0.0609 J/tok net), so
  for a 150-token reply they break even around 1,863 prompt tokens. At **1,900 prompt + 150 reply tokens**, GPU is
  **189.5 J** net against **190.3 J** net on the NPU (computed linearly from the 553-token prompt medians).
- **Splits:** "CPU reads, NPU writes" (`split-cpu`) exists only in the test program, not in the app. The "GPU reads, NPU
  writes" split was dropped because holding both copies made Android close other apps.
- **Battery test limits:** one phone (Nothing Phone (3)), a standalone test program (`split-gate`) rather than the app,
  screen kept on, aeroplane mode on with Wi-Fi left on, and repeated 553-token prompt / 150-token reply batches.

Every source file, line number, and calculation for this section: [`results/npu-options-20261224/README.md`](results/npu-options-20261224/README.md).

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
<summary>GPU prompt read (long prompts on the Adreno 825)</summary>

The engine service and `llama-moe-session` read long prompts on the GPU by default. They need an OpenCL
build and the GPU expert file next to the model; without the file every prompt goes to the CPU.

```bash
# Host (Mac): make the GPU expert file (12.85 GB) from the plain GGUF, not a moe-repack copy
build/host-cpu/bin/moe-gpupack pack --model gemma-4-26B_q4_0-it.gguf \
  --out gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin    # built by scripts/test-engine.sh
adb push gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin /data/local/tmp/gemma/models/

# Android: OpenCL build with llama-moe-session (Khronos repos in third_party/opencl/, see below)
scripts/build-android.sh opencl && scripts/push.sh opencl
```

- The file name is `<model stem>.experts-adreno-trans4ns.bin`. The plain and the pre-repacked GGUF of one
  model share it. `moe-gpupack check --model GGUF --file FILE` runs the check the engine runs at open.
- CLI: `llama-moe-session` takes `llama-completion`'s options plus `--hybrid-stage FILE` and
  `--hybrid-gpu auto|on|off`. Config: `bench/configs/gpu-moe-session-g10.json`.
- App: `bench/service-gpu-test.sh` is the adb procedure, with the log lines to expect. The engine service
  build (`android/build-native.sh`) has the OpenCL backend on; `OPENCL=0` gives a CPU-only library.
  It also has the NPU backend on: run `scripts/build-hexagon-skel.sh` (Docker) first, or build with `HEXAGON=0`.
- CPU only: the setting "GPU prompt reading" Off, `--hybrid-gpu off`, or the tag `cpu-only-v1`.

</details>

<details>
<summary>Fastest configuration (14.11 tok/s)</summary>

Config: `bench/configs/expk-l14-lookahead-v2.json`. On the phone it also needs:

- Experts in the CPU's repacked layout: run `moe-repack FILE.gguf` on the phone on a copy of the model
  (`--undo` restores it). Such a file only works with the engine.
- Environment variables:
  - `MOE_FLASH_HEAD_SCREEN=1024`: two-stage output head. `MOE_FLASH_HEAD_SCREEN_TYPE=q2_K` with
    `MOE_FLASH_HEAD_SCREEN=2048` and `MOE_FLASH_HEAD_SCREEN_CACHE=FILE` makes the screen 231 instead of 396 MiB
    (notebook 06, section 22; phone speed not yet measured).
  - `MOE_FLASH_HITS_FIRST=1`: compute pool hits while misses are still being read.
  - `MOE_FLASH_LOOKAHEAD=4 MOE_FLASH_LOOKAHEAD_Q8=1`: prefetch the next layer's likely experts.
  - Pool prefault at load is on by default (`MOE_FLASH_PREFAULT=0` turns it off).

Other switches in `engine/moe-flash/` are experiments that did not pay; notebook 06 lists them.

</details>

<details>
<summary>Other builds, configs and engine options</summary>

- OpenCL build: `scripts/build-android.sh opencl` and `scripts/push.sh opencl`. It needs the Khronos
  `OpenCL-Headers` and `OpenCL-ICD-Loader` repositories cloned by hand into `third_party/opencl/`.
  The GPU prompt read needs this build.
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
| `engine/moe-flash/` | The engine: slot pool, eviction, I/O threads, routing trace, GPU staging, hybrid session (GPU prompt read, routing policy), tests |
| `patches/` | Patch series for llama.cpp at the commit in `patches/BASE` |
| `scripts/` | Patches, host and Android builds, push, engine tests |
| `bench/` | Phone benchmark harness, configs, prompts ([bench/README.md](bench/README.md)) |
| `android/` | `engine-core` library, `engine-service` wrapper app, `client` library, and demo apps ([docs/android-service.md](docs/android-service.md)) |
| `tools/` | Flash micro-benchmark, routing traces, quality experiments, `moe-gpupack` (GPU expert file), `llama-moe-session` (`tools/moe-hybrid/`) |
| `results/` | Raw CSVs and logs from every run cited in the docs |
| `docs/` | Write-up, engine design, notebooks, demo videos |

## Limitations

- **One phone, short prompts:** three prompts, 128-token generations. The GPU prompt read was measured on
  one 2,722-token prompt (plus the 40-item quality set), 64-token answers.
- **Heat and context:** speed falls about 30% at the hot steady state, and per-token time rises from
  126 to 196 ms between about 170 and 2,700 tokens of context.
- **Energy numbers:** every 26B MoE run was on USB power with the screen on and has no energy measurement. For Gemma 4
  E4B, two unplugged battery tests ran on Phone (3) in the standalone test program (`split-gate`), screen on: the
  553 + 150 job test before the idle fix ([`results/npu-battery-20261223/logs/REAL-20261223-224503/summary.txt`](results/npu-battery-20261223/logs/REAL-20261223-224503/summary.txt))
  and the 60 s idle-power test for patch 0025 ([`results/npu-idle-20261224/README.md`](results/npu-idle-20261224/README.md); raw logs not published).
- **8 GB phones not tested:** all 8 GB profile measurements came from a 16 GB Nothing Phone (3), including
  a memory-filler simulation where 26B was killed by `lmkd` at about 7.4 GB effective memory. A real 8 GB
  phone has not been tested.
- **NPU hardware coverage:** only Hexagon V73 on Nothing Phone (3) (16 GB) was tested. Libraries for V75, V79, and V81
  are built and packaged but not tested on any phone. NPU loads keep 16-bit chat state and 4,096 default context.
- **Not a like-for-like build:** stock ran on the CPU build with `-c 2048`; the engine ran on the OpenCL
  build with `-ngl 0 -c 4096`. Stock on the OpenCL build loads into anonymous memory and the watchdog kills it.
- **Memory ceiling:** the watchdog kills an 8 GB pool with a 2,674-token prompt.
- **Quality checks:** done on the Mac, on public benchmarks that may be in the training data. The Q3_K
  variant has no task-level score.
- **Exact-match text:** the output matches stock `--no-repack` only when the engine also runs with
  `--no-repack`. It also changes with the prompt batch size.
- **App:** most benchmarks use shell binaries over adb. The app's decode was measured in short cool
  sessions. The app's GPU prompt read was measured on long prompts from cool and warm starts and back to
  back, not under memory pressure. App decode at 6 experts is 15-25% below the shell.
- **GPU prompt read:** the CPU zone reaches 105-109 C on long jobs on both routes. A kernel build failure
  in ggml-opencl calls `exit(1)` and ends the process. OpenCL is probed once per process, so Off at the
  first model load keeps the GPU off until a restart. On the CPU route a cancel takes effect only between
  2,048-row batches.
- **Untested:** ThreadSanitizer was not run.

The write-up gives the conditions behind each of these and lists the negative results.
