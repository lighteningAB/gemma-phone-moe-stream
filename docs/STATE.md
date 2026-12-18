# Project state

Working notes for whoever picks this up next (human or agent). Updated
2026-12-05.

## What exists

| Piece | Where | Status |
| --- | --- | --- |
| Prior-art survey | `docs/research/2026-12-02-prior-art.md` | done |
| Android build (CPU, OpenCL) | `scripts/build-android.sh`, `scripts/push.sh` | works, NDK 27.1 |
| Benchmark harness | `bench/` | works; on-device watchdog added |
| Storage micro-benchmark | `tools/flash-bench/` | run on Mac and phone |
| Engine design | `docs/design.md` | kept in sync with code |
| Engine (M1–M6) | `engine/moe-flash/`, `patches/` | trace, lazy experts, slot pool, LRU / LFU-aging, I/O thread pool with kick/join, staging buffer for prompts, direct I/O |
| Routing analysis | `docs/notebook/01-routing-analysis.md`, `tools/trace/` | done for the original model |

## Decisions

- Own engine as a small patch series on a pinned llama.cpp (`patches/BASE`).
- Agents write code; orchestrator reviews and reports at gates.
- Repo private until the write-up is ready.
- Mac only for compute. Phone work goes through `bench/run.py`, one job at a time.
- Pool is a plain CPU buffer (no repack). Stock comparisons use `--no-repack`.
- Dropped: pinned-hot policy, prefetch from routing history (data says neither works).

## Numbers so far

Phone = Nothing Phone (3), CPU 6 threads, clocks capped by the governor in
every run so far (charging over USB, screen on).

| What | Result |
| --- | --- |
| Phone flash, 3 MiB random reads, O_DIRECT | 1.6 GB/s (1 thread), 3.9 GB/s (4+) |
| Phone flash, same via mmap page faults | 0.03–0.14 GB/s |
| E4B fully in RAM, CPU / OpenCL | 11.3 / 13.9 tok/s decode |
| 26B, engine, pool 1 / 2 / 4 / 8 GB | 3.5 / 4.9 / 6.5 / 7.1 tok/s decode |
| 26B, engine, prompt speed, default vs `-ub 4` | 1.0 vs 6.4 tok/s |
| 26B, engine M4, 4 I/O threads, pool 1 / 2 / 4 / 8 GB | 4.8 / 6.3 / 8.0 / 8.2 tok/s decode; prompt 11.5–13 tok/s; RSS 4.2 / 5.3 / 7.3 / 10.3 GB |
| 26B, engine M4, 1 I/O thread, same pools | 3.1 / 4.3 / 6.0 / 6.5 tok/s decode; prompt 7.1–7.9 tok/s |
| 26B, engine M4, buffered reads, 4 GB, 4 threads | 6.6 tok/s decode, 10.0 prompt |
| 26B, engine M5, Adreno core (`-ngl 99`) + CPU experts, pool 2 / 4 GB | 5.6 / 6.1 tok/s decode (6.6 with `--moe-flash-no-overlap`); `-ngl 15`: 5.9 / 7.0; same binary `-ngl 0`: 7.8 at 4 GB. GPU core is slower than CPU. |
| 26B, engine, experts per token k = 8 / 6 / 4 (`--override-kv gemma4.expert_used_count=int:K`), 2 GB pool | 6.2 / 7.6 / 9.2 tok/s decode; prompt 12.2 / 14.2 / 17.8 |
| same, 4 GB pool | 7.8 / 9.1 / 10.3 tok/s decode. Quality: 95% / 89% same top-1 token as k=8 (Mac, small sample) |
| Quality of k = 8 / 6 / 4 on 290 scored items (200 multiple choice, 60 GSM8K, 30 HumanEval executed), Mac | 89.7% / 89.7% / 83.4% correct. k=6: no measurable loss (rules out more than ~2 points). k=4: -6.2 points, p=0.001 |
| same, raw-text perplexity ratio vs k=8 (10,240 tokens) | 1.36 (k=6), 1.77 (k=4); same top-1 token 69% / 56% on raw text |
| Expert precision: routed gate_up tensors Q4_0 -> Q3_K (importance matrix), down tensors stay Q4_0; expert 16% smaller (Q2_K: 28%) | Mac quality: chat text same top-1 95.4% (Q3_K), 92.2% (Q2_K) vs all-Q4_0. Requantized from Q4_0, so pessimistic |
| same, phone decode, Q4_0 vs Q3_K experts, pool 2 / 4 GB | 6.2 vs 6.5 and 7.4 vs 7.8 tok/s (+5%); bytes read -25%, join wait -20 to -27%; slots per layer 21 -> 25 and 42 -> 50 |
| 26B, M6 GPU hop timing (all layers on Adreno, per token) | CPU expert maths 77.5 ms, wait for GPU 46.4 ms, issuing GPU work 26.7 ms, all copies 0.7 ms. Copies and syncs are not the cost. |
| 26B, engine, 4 GB pool, hot steady state (24 back-to-back 128-token runs, skin 52-55 C, big-core cap 1920 MHz) | 5.7-6.0 tok/s decode vs 8.0 cool: thermal costs about 25-28% |
| 26B, engine, 10-minute continuous generation (context grows to ~2,700 tokens) | output rate falls ~40% from minute 1 to minute 10 (~3.5 tok/s at the end): heat plus context length |
| 26B, engine, decode right after a 2,674-token prompt | ~4.1 tok/s (long context, cold pool) |
| 26B, prompt of 2,674 tokens, CPU vs all layers on Adreno | 18.2-19.4 vs 23.3-23.5 tok/s (+24%) |
| 26B, engine, 4 GB pool, 256 tokens after a 2,674-token prompt | 5.0-5.1 tok/s (196 ms/token vs 126 short); first 16 tokens 4.0 (cold pool); hit rate 0.82 vs 0.90; join wait 53 vs 42 ms/token |
| 26B, engine, short prompt with `-c 4096`, big-core cap 2515 MHz | 7.9 tok/s: window size and that clock cap are not the cause |
| E4B (dense, in RAM), decode at ~170 vs ~2,700 tokens of context | 11.1 vs 8.5 tok/s (90 vs 117 ms/token): stock llama.cpp attention cost grows with context too |
| 26B, engine, 8 GB pool + 2,674-token prompt | watchdog kill (free memory under 2 GB), twice |
| 26B, stock llama.cpp default (repack) | hung the phone; needed a reboot |
| 26B, stock `--repack 0`, 16-token run | ~3 tok/s warm, 1.6 cold |
| 26B, stock `--no-repack`, same prompt as engine sweep (128 tokens) | 3.75 then 5.02 tok/s decode (page cache warming), 7.9 / 7.4 tok/s prompt, RSS ~11.5 GB |
| Hottest CPU zone during runs | ~107 °C |
| Simulated vs measured hit rate (Mac) | within 0.3 points (LRU) |

All phone numbers are n ≤ 2, one prompt, short generations, and (unless stated) measured in the
first 20 seconds on a cooled phone: they are burst numbers, not sustained ones.

## Final benchmark (2026-12-03/04)

Phone, CPU 6 threads, 128 tokens, greedy, three prompts (`prose-turn`, `code-turn`, `json-turn`), 5 repeats
each from a cooled start (skin <= 38 C); decode tok/s, median. Hot = 16 back-to-back repeats of the prose
prompt, big-core cap 1920 MHz and skin 54-57 C throughout (stock: 12 repeats).

| Config | Prose | Code | JSON | Hot, prose | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| Stock `--no-repack` (CPU build, mmap) | 4.54 (3.86-5.19) | 3.45 (2.54-3.65) | 3.05 (2.30-3.95) | 3.23 (1.29-3.97, falling) | ~11.4 GB |
| Engine, 2 GB pool, 8 experts | 6.18 | 5.68 | 5.28 | 4.6 | 4.5 GB |
| Engine, 4 GB pool, 8 experts | 7.77 | 6.93 | 7.04 | 5.3 | 6.5 GB |
| Engine, 4 GB pool, 6 experts | 8.94 | 7.79 | 8.36 | 6.0 | 6.5 GB |
| Engine, 4 GB pool, 6 experts, Q3_K gate_up | 9.09 | 8.43 | 8.73 | 6.2 | 6.4 GB |

Engine spread across repeats is under 1.5% (cool) and about 1% (hot). Stock ran on the CPU build with
`-c 2048`, the engine on the OpenCL build with `-ngl 0 -c 4096`: stock on the OpenCL build loads the model
into anonymous memory and the watchdog kills it. Results: `results/final-cool-engine-*`,
`results/final-cool-stock-cpu-*`, `results/final-hot2-engine-*`, `results/final-hot-stock-cpu-*`.
`results/final-hot-engine-*` is not a hot run (the Mac slept between repeats); `results/final-*-stock-2*`
are the watchdog kills.

## Expert-kernel profile, gate 1 (2026-12-05, branch `expert-kernel`)

Details and method: `docs/notebook/05-expert-kernel.md`.

- **Every phone number above this section came from a binary with no dotprod and no i8mm.**
  `scripts/build-android.sh` passed no `-march`; the NDK default is `armv8-a` and llama.cpp picks kernels at
  compile time. Build with `ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16` (new option; `SUFFIX` keeps builds side by
  side). On the phone: `/data/local/tmp/gemma/opencl-a86` (new flags), `opencl-p0` (old flags, this branch);
  `opencl` and `cpu` are untouched.
- Engine, 4 GB pool, 8 experts, CPU 6 threads, cool (skin <= 38 C, big-core cap 2515 MHz), n = 5 per prompt:
  **9.22 / 8.06 / 8.30 tok/s** (prose / code / JSON; spread under 1%) against 7.77 / 6.93 / 7.04. Prompt
  16.5 vs 12.2 tok/s. Hot (last 16 of 32 back-to-back, skin 54-56 C, cap 1920 MHz): **6.85** (6.71-7.00,
  still drifting down) against 5.3 at 56-58 C: about +27%. Peak RSS 7.07 GB against 6.49 GB.
- Per decoded token on the new build (108 ms): read wait (kick + join) 28 ms, routed-expert matmuls 24 ms
  (gate_up 15.6, down 8.5), output head 17 ms plus 7 ms for its scalar `tanh` soft-cap, attention 18 ms,
  shared expert 9 ms, router 1.4 ms, rest 4 ms. Old build (127 ms): experts 38 ms, read wait 28 ms.
  Mac (39.5 ms): read wait 22 ms, experts 5.8 ms.
- All matmuls on the new build get through 32-42 GB/s of weights (experts 32-34, repacked core 33-42); six
  threads reading and doing nothing else reach 45-48 GB/s. Ceiling for any expert-kernel work: under 5% of
  the token.
- Threads: the five OpenMP workers spin on the fast cores while thread 0 waits for reads (26% of decode);
  thread 0 wakes on any core, the 2.0 GHz ones included.
- Experiments after gate 1 (same notebook), new build, 4 GB pool, 8 experts, cool, n = 5 per prompt:
  threaded soft-cap `tanh` (patch 0008, text unchanged): **9.61 / 8.36 / 8.64**; plus routed experts stored
  on flash in the repacked `q4_0_4x8` layout (`tools/moe-repack` converts a GGUF copy in place, same size;
  engine picks the mode from the file): **10.14 / 8.77 / 9.05**, prompt 18.2 tok/s, RSS unchanged (7.06 GB).
  Expert matmuls 24.4 -> 19.9 ms per token; total 105 -> 98 ms. Hot, matched pair of 40 back-to-back runs
  from 37.9 C: converted file +7 to +8% throughout (8.00 vs 7.47 tok/s over repeats 31-40 at 51-54 C).
  The converted file is marked: GGUF key `moe_flash.expert_layout` (type + hash of this CPU's repacked
  layout); the engine refuses another layout, no slot pool, or no `--moe-flash`; `moe-repack --undo` restores
  the original file byte for byte (checked on Granite in `scripts/test-engine.sh` and on the phone's 26B
  copy). Keyed file on the phone, cool, n = 5: 10.26 / 8.91 / 9.18. Quality with repacked experts (Mac, 290
  items, k = 8): 258 vs 260 correct, -0.7 points +/- 1.4, p = 0.62. Limits: llama.cpp without the engine
  reads garbage from a converted file; layout is CPU-specific; on the phone the no-`--moe-flash` refusal
  comes after the model load, and the watchdog killed that run first. On the phone: `models/gemma-4-26B_q4_0-it.prepacked-4x8.gguf` (14.4 GB copy), binaries in
  `opencl-a86b`.
- Negative: OpenMP workers sleeping instead of spinning (`KMP_BLOCKTIME=0`: 2.9 tok/s; `=1`: 8.2-8.8),
  core mask to cores 2-7 (no change), 8 I/O threads (no change). Custom expert kernel not built.
- Not done: stock llama.cpp with the new flags; `android/` JNI library with the new flags; quality or text
  comparison of the new build (hit rate moved 0.8996 -> 0.9025, so the text differs); k = 6 and Q3_K rows.

## Toward the limit, round 2 (2026-12-05/06, branch `expert-kernel`)

Details: `docs/notebook/06-toward-the-limit.md`. Phone binaries in `opencl-a86c`; keyed converted model.

- Two-stage output head, `MOE_FLASH_HEAD_SCREEN=n`: Q4_0 screen of the tied head over all 262,144 tokens,
  best n rescored exactly from the Q6_K rows (bit-identical logits for them). 0 misses in 126,912 checks
  (`MOE_FLASH_HEAD_CHECK=1`), 290 replies identical. Head 17.2 -> 9.1 ms per token. Patch `0009`.
- Lookahead prefetch, `MOE_FLASH_LOOKAHEAD=m`: next layer's router on this layer's router input queues m
  low-priority reads. +2% alone; +3 to +4% with a 5-6 GB pool. Text identical (Mac).
- Head no longer held twice (patch `0010`, only with the head screen): RSS 7.06 -> 6.88 GB at 4 GB.
- Final, cool, n = 5, prose / code / JSON: k = 8, 4 GB **11.09 / 9.44 / 9.79**; k = 6, 4 GB
  **12.68 / 10.51 / 11.68**; k = 6, 5 GB, lookahead 4 **13.45 / 11.75 / 12.48** (RSS 7.93 GB).
  Hot, k = 6, 4 GB, 40 back-to-back: 12.71 -> 9.93, repeats 31-40 median 10.03 at skin 51-52 C.
- Per token (k = 6, 4 GB, head screen, 77 ms): read wait 21.5, attention 17.1, experts 14.8, head 9.8,
  shared expert 8.9, other 5.2. Read wait (l9 timers): 21.1 of 22.6 ms is joins waiting for misses,
  fit 0.2 ms + bytes at 3.3 GB/s (device max 3.9): a flash transfer. Kick 0.7 ms, no-miss joins ~0.
  99.6% of bytes go through the bounce copy (experts are not 4096-byte multiples); not the limit.
- Negative: I/O thread pinning, compute core masks, lookahead m >= 9, 512 KiB chunks, 1-2 bit head screens,
  8 GB pool at k = 8 (killed), compute threads serving reads in the join (`MOE_FLASH_JOIN_HELP`: thread-0
  wait -40%, kick + join 22.6 -> 22.5 ms, decode 12.69 -> 12.61 / 10.18 -> 10.36, text identical).
  New switches: `MOE_FLASH_IO_CPUS`, `MOE_FLASH_JOIN_HELP`, both off by default.
- `bench/run.py` summary crash on fast-exit runs fixed.
- Round 3 (2026-12-06, notes 06 sections 8-11 and 07): pool prefault at load (default on) 12.55 -> 13.08;
  hits first (`MOE_FLASH_HITS_FIRST=1`, patch `0011`) 13.14 -> 13.90 prose, 10.84 -> 11.64 code; lookahead 4
  with a Q8_0 predictor router (`MOE_FLASH_LOOKAHEAD_Q8=1`, patch `0012`) on top: **14.11 / 11.94** at
  k = 6, 4 GB (5 GB + lookahead 4 without the Q8_0 router: 14.70 / 12.85). Text identical throughout.
- Under hits first the remaining read wait (l15) is ~11.8 ms per token of gate_up-phase waits; every
  blocking miss is one lookahead never predicted. Early reads slow the matmuls through memory traffic (l10).
- Branch `expert-kernel` is pushed to `origin` (the repository is public, not private as the Decisions above say).
- Round 4 (2026-12-07/08, notes 06 sections 16-21), closed at the owner's word:
  - Long context (2,674 tokens) 8.3 tok/s, attention 40 ms per token. Grouped heads on the KV-split path
    (patch `0014`, bit-identical): attention 40.3 -> 36.9 ms, 8.29 -> 8.46 tok/s. Target (<= 25 ms) not met.
  - Negative: even three-phase split of the per-row attention path (+3.4 ms, l21); compute threads sleeping
    in the per-slot gate wait (`MOE_FLASH_GATE_SPIN_US`, default spin; -3% cool, -2% hot, l22); X4 excluded
    or 5 threads when hot (inside run-to-run spread, l23).
  - Sustained, on the charger, 25 back-to-back prose runs: hot / cool 0.81-0.83; every CPU cluster is capped
    (X4 3.21 -> 1.92 GHz). Cool decode in these sets is about 11.9 against 14.0-14.1 in l14 and l19 (same
    settings, also on the charger); the cause is not isolated (later build, no cooldown between repeats).
  - `bench/run.py` stops before a repeat below `min_battery_pct` (20) when the phone reports no power source:
    a run set whose recorded level fell 18% -> 4% ended with the phone shut down.
  - Remaining limits: flash read wait for misses lookahead cannot predict, heat. Not measured: J / token for
    l22-l23 (on the charger), 4 threads hot (Mac slept during the arm).

## Android service app (2026-12-04)

`android/`: `engine-service` (foreground service, AIDL, one FIFO queue), `client` library, `demo-chat`.
Gate on the phone, prose prompt, 128 tokens, 4 GB pool, 8 experts, cool: decode 7.80 / 8.03 / 7.75 tok/s,
RSS 7.66 GB (shell: 6.48 GB), no kills of the service. Queue, cancel and client-death handling work.
Model must sit in app-internal storage or `/data/local/tmp`; app-specific external storage goes through
FUSE and `O_DIRECT` reads come from the page cache there. Not exercised: hot runs, idle unload, grammar
output, stop strings. Details in `docs/android-service.md`.

## Demo apps and small-vs-big study (2026-12-04)

Eight demo apps in `android/demo-*` (arena, agent, batch, digest, share, extract, interpreter, tutor), each
run once on the phone: `results/demos/SUMMARY.md`. Seven work on the real model; the tutor's thinking path
did not finish (147 s, 45 C). In-app decode was 4.7-6.5 tok/s with the phone at 38-45 C.
E4B vs 26B on the Mac (`docs/notebook/04-small-vs-big.md`): 290-item set 77.9% vs 89.7% (p = 2e-08);
agent plans 78% vs 90% (n = 60, p = 0.065; gap is in time/date and 3-4 step items); extraction whole record
82% vs 94% (p = 0.07); notification triage, translation and summarising: no measurable gap.
Round 2 (agent and extract only, `results/demos/*/v2/`): leaked-job, connect-timeout and theme-switch faults
fixed in client and kit and checked on the phone. Agent: 6 of 7 real plans right (27-37 s each, 16-20 s of it
prompt reading); extract: 8 of 8 after raising the token limit (22-34 s). The small-model comparison
reproduced on the phone: E4B 19:30 vs 26B 23:30 for "half past eleven tonight"; E4B past date and
order-number-as-tracking in extract. Agent prompt reordered afterwards so the fixed part stays cached:
not yet measured on the phone. Open: no "nothing to do" outcome in agent; timer intent starts without
confirmation; JSON-schema grammar lets models indent (20-40% more tokens); Home keeps a job running.

## Known problems

- Decode slows with context length: 126 -> 196 ms/token from ~170 to ~2,700 tokens. About 11 ms of the
  extra 70 is I/O (lower hit rate on that text), the rest is compute that grows with context; the dense
  E4B shows the same effect without the engine, so it is llama.cpp attention cost, not the engine. The
  cold pool after a staged prompt only costs the first few tokens.

- Text identity on the phone: engine default repacks the core (not the experts), so its text differs
  from stock `--no-repack` in the last bits (hash 4705 vs 160a). Engine + `--no-repack` gives stock's
  text exactly (checked, 4 GB pool) at 7.3 tok/s vs 8.0 with the core repacked. Text also changes
  with prompt batch size (`-ub 4`) on any build. Comparisons must state repack and batch settings.

- At 4 GB the join still waits ~5 s per run for reads; the overlap window (shared expert) hides under 1 s.
- ThreadSanitizer not run (Apple clang 17 TSan crashes on this Mac). `scripts/test-engine.sh` passes in CPU and `GPU=1` mode after M6 (2026-12-04).
- Energy cannot be measured while charging over USB; needs adb over Wi-Fi.
- GPU core (M5): pool was being copied to the GPU every graph (4.18 GB per token); fixed, now 3.1 MB.
  On the Mac it is still a loss: 20.5-21.4 tok/s with Metal core + 4 GB pool vs 30-31.5 CPU-only.
  The earlier "divergence" was float noise from GPU vs CPU matmuls, not a bug.
- Adreno: the M4 engine crashed at first decode with OpenCL error -38 (the same pool copy, most likely).
  M5 fix runs clean on the phone. A stock `-ngl 8` control run directly over adb (no watchdog)
  ended in a kernel panic ("System is deadlocked on memory"): stock puts those layers' experts in GPU memory. All phone workloads go through the harness.
- Commit `f3d3ad4` does not build on its own.
- New build (dotprod + i8mm) uses 0.58 GB more anonymous memory: the tied head held twice (plain + repacked).
  Fixed only with `MOE_FLASH_HEAD_SCREEN` (patch `0010`); without it the duplicate stays.
- `patches/*.patch` carry a neutral author but the commits in the local `third_party/llama.cpp` clone do not:
  `scripts/export-patches.sh` would write the clone's author into every patch. Patch 0007 was exported by hand.

## Next

1. Done: M4; abliterated routing comparison (`results/analysis/compare-q4_0-qat-vs-abl-q4_k.json`).
2. Longer steady-state stock baseline (the same-prompt run still drifts, n=2).
3. Wi-Fi adb, then unplugged energy and 10-minute thermal runs.
4. Done: GPU core on Adreno, negative for decode (M5, M6). Done: experts per token (`docs/notebook/02-experts-per-token.md`).
5. Done: quality evidence for k=6 / k=4 (`docs/notebook/02-experts-per-token.md`). Trim M6 patches (metrics optional, drop concurrent mode).
6. Done: write-up (`docs/writeup.md`) and README.
8. From the gate-1 profile, largest first: read wait (28 ms/token); output head and its `tanh` (24 ms);
   workers spinning during the join and thread 0 on slow cores (heat). Re-measure stock and the k = 6 / Q3_K
   rows with the new build flags; rebuild the Android service library with them.
7. Before public: scrub personal email from patch headers and git history, remove the adb serial from bench configs, add a LICENSE.
