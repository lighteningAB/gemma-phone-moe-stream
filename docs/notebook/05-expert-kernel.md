# 05 — Where a decoded token's time goes, and the expert kernel question

Branch `expert-kernel`, 2026-12-04/05. Status: gate 1 (profile) done; then, at the owner's request, both directions run as experiments (see
"Experiments after gate 1"). Step 3 (custom kernel) not started.

## Question

Can decode on the phone be made faster by speeding up the routed-expert maths (pre-repacked experts on
flash, or a custom aarch64 kernel)? First: is the expert maths really the largest slice of the ~126 ms per
token (4 GB pool, 8 experts, short prompt, cool)?

## Method

- `GGML_OP_PROFILE=1` (patch `0007`): thread 0 of the ggml CPU backend times every graph node (compute plus
  the barrier that waits for the other threads), single-row graphs kept apart from batched ones, matmuls
  keyed by weight name. Off by default. `tools/opprof/summarize.py` groups the lines. Cost of the timer:
  none measurable (phone: 9.18-9.23 tok/s without, 9.14-9.20 with).
- Harness: a run can set `env` and `tasks: true` (per-thread CPU time and last core, sampled on the phone).
- `tools/membw`: N threads scan a 2 GB buffer with NEON loads: the phone's read bandwidth, for comparison
  with the bytes of weights per second the matmuls get through.
- Source read at the pinned commit: `ggml-cpu.c` (`ggml_compute_forward_mul_mat_id`), `repack.cpp`
  (`forward_mul_mat_id`, `ggml_repack_get_optimal_repack_type`), `arch/arm/quants.c`, `arch/arm/repack.cpp`,
  `tiled/` (K-quants only, batches of 8+ rows: not used for Q4_0 decode).
- Phone runs through `bench/run.py`: `bench/configs/expk-*.json`, results in `results/expk-*`.

## Finding 1: the phone binary had no dotprod and no i8mm

`scripts/build-android.sh` passed no `-march`, and with the NDK toolchain llama.cpp sets `GGML_NATIVE` off,
so the CPU backend was built for plain `armv8-a`. `llvm-objdump` on the binary all earlier phone numbers
came from: 0 `sdot`/`udot`, 0 `smmla`. The cores (7x Cortex-A720 `0xd81`, 1x Cortex-X4 `0xd82`) report
`asimddp i8mm bf16 asimdhp`, no SVE. llama.cpp decides features at compile time (`ggml_cpu_has_dotprod()` is
an `#ifdef`), so:

| | old build (`armv8-a`) | `ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16` |
| --- | --- | --- |
| Routed experts (pool, not repacked) | `ggml_vec_dot_q4_0_q8_0`, plain NEON path | same function, `sdot` path |
| Core Q4_0 (repacked) | `q4_0_4x8` layout, NEON fallback kernel | `q4_0_4x8`, `smmla` kernel |
| Output head, Q6_K `token_embd` | not repackable, plain `vec_dot` | repacked (`q6_K_8x8`) |
| dotprod / i8mm instructions in the binary | 0 | 1,230 |

Stock llama.cpp built by the same script had the same handicap, so the engine-vs-stock ratio in
`docs/STATE.md` is not affected in kind, but both sets of absolute numbers are for a NEON-only build.

Phone, engine, 4 GB pool, 8 experts, CPU 6 threads, 128 tokens, cooled start (skin <= 38 C, big-core clock
cap 2515 MHz in every run of both builds), decode tok/s median (min-max), n = 5 per prompt:

| Build | Prose | Code | JSON | Prompt tok/s (prose) | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| old (`results/final-cool-engine-*`) | 7.77 | 6.93 | 7.04 | 12.2 | 6.49 GB |
| dotprod + i8mm (`results/expk-a86-cool-*`) | 9.22 (9.20-9.24) | 8.06 (8.02-8.07) | 8.30 (8.29-8.34) | 16.5 | 7.07 GB |
| change | +19% | +16% | +18% | +35% | +0.58 GB |

Same-session control with the old flags rebuilt from this branch: 7.97 / 7.68 / 7.50 (prose, n = 3).

Hot, prose prompt, back-to-back repeats with no cooldown, big-core cap 1920 MHz throughout:

| Build | Runs counted | Skin | Decode tok/s |
| --- | --- | --- | --- |
| old (`results/final-hot2-engine-*`) | 16 (after 16 runs of another config) | 56.2-57.7 C | 5.3 (5.07-5.33) |
| dotprod + i8mm (`results/expk-a86-hot-20261205-003801`) | last 16 of 32 | 54.2-55.6 C | 6.85 (6.71-7.00) |

The new build's run was still drifting down by about 0.02 tok/s per repeat at the end (6.71 at 55.6 C)
and is 1-2 C cooler than the old one, so the fair reading is "about +27%", not the +29% of the medians.
A first attempt with 16 repeats only reached 51 C (7.2-7.6 tok/s) and is not a hot number.

Memory: the extra 0.58 GB is anonymous memory. Cause read from `llama-model-loader.cpp`: Gemma ties the
output head to `token_embd` (Q6_K, 606 MB); the loader shares one copy only if both uses land in the same
buffer type. With i8mm the output head becomes repackable and goes to `CPU_REPACK`, the embedding lookup
stays on the plain buffer: two copies. This is a reading of the code, not verified: forcing the tensor to
the plain buffer with `-ot token_embd\.weight=CPU` left RSS at 7.07 GB (and speed at 9.11-9.32 tok/s, n = 3,
`results/expk-a86-embd-*`), so either the override does not reach the output copy or the cause is another
one. Open.

## Finding 2: the per-token breakdown

Prose prompt, 127 decoded tokens, n = 3 runs each, ms per token (thread 0 wall time):

| Slice | Phone, old build | Phone, dotprod + i8mm | Mac M4 Pro, 8 threads (n = 1) |
| --- | --- | --- | --- |
| Routed experts, gate_up matmul | 25.9 (20%) | 15.6 (14%) | 3.5 (9%) |
| Routed experts, down matmul | 11.8 (9%) | 8.5 (8%) | 2.3 (6%) |
| Shared expert (3 matmuls) | 10.2 (8%) | 8.8 (8%) | 1.7 (4%) |
| Router (gate_inp, top-k) | 1.5 (1%) | 1.4 (1%) | 0.4 (1%) |
| Attention (q/k/v/o matmuls, attention op, RoPE) | 21.0 (16%) | 17.6 (16%) | 4.5 (11%) |
| Kick + join (waiting for expert reads) | 28.5 (22%) | 28.1 (26%) | 22.0 (56%) |
| Output head (262,144 x 2816, Q6_K) | 17.5 (14%) | 17.1 (16%) | 2.8 (7%) |
| Everything else | 11.1 (9%) | 11.0 (10%) | 2.5 (6%) |
| Total per graph | 127.5 | 108.0 | 39.5 |

"Everything else" on the phone includes 6.9 ms for a single `UNARY` node: the final logit soft-cap, a scalar
single-threaded `tanh` over 262,144 logits. Norms are 1.7 ms, adds 0.9 ms. Barriers (waiting for the other
threads after a node) add up to about 6 ms per token.

The earlier "CPU expert maths 77.5 ms" (M6, `docs/STATE.md`) was all CPU compute of the graph, not the
routed experts alone.

So on the new build the routed-expert matmuls are 24 ms of 108 (22%); the largest slice is waiting for
reads (28 ms, 26%), then the vocabulary-sized output head plus its soft-cap (24 ms, 22%). On the Mac the
read wait is more than half of the token.

### Is the expert maths limited by the kernel or by memory?

Bytes of weights each matmul reads per token, over its time (dotprod + i8mm build):

| Matmul | Layout / kernel | MB per token | ms | GB/s |
| --- | --- | --- | --- | --- |
| `attn_q`, `attn_output` | Q4_0 repacked 4x8, `smmla` | 227 each | 5.3 | 42.5 |
| `attn_k`, `attn_v` | same | 89, 81 | 2.4, 2.2 | 37 |
| shared `ffn_gate/up/down` | same | 100 each | 2.8-3.0 | 33-35 |
| router `ffn_gate_inp` | F32 | 43 | 1.2 | 37 |
| output head `token_embd` | Q6_K repacked | 606 | 17.1 | 35 |
| routed `ffn_gate_up_exps` | Q4_0 plain, `sdot` vec_dot | 535 | 15.6 | 34.4 |
| routed `ffn_down_exps` | Q4_0 plain, `sdot` vec_dot | 268 | 8.5 | 31.7 |

Pure read bandwidth of the phone (`tools/membw`, 2 GB buffer, same clock cap, n = 3): 28-31 GB/s with 1
thread, 38-41 with 2, 44-46 with 4, 45-48 with 6. A decoded token reads 2.38 GB of weights.

Every matmul, whatever its format or kernel, lands at 32-42 GB/s, i.e. 70-90% of what six threads can read
doing nothing else; the F32 router, whose arithmetic is trivial, gets 37. The routed experts on the plain
`sdot` path (32-34 GB/s) already run at the speed of the repacked core tensors of similar size (33-37).
On the old build they did not (21-23 GB/s against 31-34 for the core): that gap was the missing dotprod,
and the `-march` fix closed it.

Upper bound for anything done to the expert kernel on this build: if both expert matmuls reached the best
rate seen for any tensor (42.5 GB/s), they would take 18.9 instead of 24.0 ms: 5 ms of 108, under 5% of the
token. At the pure-read ceiling (47 GB/s) it would be 7 ms.

### Threads

6 compute threads, no affinity set. The five OpenMP workers stay on cores 2-7 (the 2.8-3.2 GHz cores) and
are busy 100% of the run. Thread 0 (the one that sleeps in the join) wakes up on any core including the two
2.0 GHz ones (cores 0-1: about 30% of its samples) and gets 14% less CPU time than the workers. The four I/O
threads sit on cores 0-1. While thread 0 waits for reads (26% of decode time) the five workers spin in the
OpenMP barrier: heat with no work done.

## What this implies for steps 2 and 3

- Step 2 (pre-repacked experts on flash): the profile does not support it. Expected gain at most ~5% of
  decode, more likely 2-3%, for a new file format, a conversion tool and a second on-flash layout. The
  repacked MoE path in llama.cpp (`forward_mul_mat_id`) also splits rows statically per thread, which is
  worse than the plain path's work-stealing chunks when cores differ in speed. The byte-size question was
  answered on paper only: `block_q4_0x4` is 4 x 18 bytes, same size, row counts 1408 and 2816 divide by 4;
  Q3_K has no repacked layout on ARM at this commit.
- Step 3 (custom expert kernel): same ceiling; no specific kernel inefficiency left to name once dotprod is
  on.
- Larger and cheaper, in order of measured size:
  1. Read wait, 28 ms (26%): fewer or smaller misses (Q3_K gate_up experts already measured -20 to -27%
     join wait; 6 experts per token), or overlapping reads with more than the shared expert.
  2. Output head, 17 ms + 7 ms soft-cap (22%): thread or vectorise the `tanh` (6% of the token for one
     scalar loop); the 606 MB head itself is memory-bound.
  3. Heat: workers spinning during the join; thread 0 landing on slow cores.

## Experiments after gate 1

All on the phone, new build, 4 GB pool, 8 experts, 6 threads, 128 tokens, cooled start (skin <= 38 C,
big-core cap 2515 MHz unless noted). Configs `bench/configs/expk-x*.json`, results `results/expk-x*`.

### Thread and wait settings (prose, n = 3 each; no code change)

| Variant | Decode tok/s | Read wait, ms/token | Hottest CPU zone |
| --- | --- | --- | --- |
| control | 9.18-9.25 | 27.7 | 107 C |
| `KMP_BLOCKTIME=0` (OpenMP workers sleep instead of spinning) | 2.89-2.94 | 15.6 | 69-77 C |
| `KMP_BLOCKTIME=1` (spin 1 ms, then sleep) | 8.16-8.78 | 29.4 | 107 C |
| `taskset fc` (process on cores 2-7) | 9.21-9.35 | 24.3 | 107 C |
| `taskset fc` + `KMP_BLOCKTIME=0` | 3.76-3.78 | 16.8 | 78-80 C |
| 8 I/O threads instead of 4 | 9.14-9.24 | 26.9 | 107 C |

Sleeping workers pay a wake-up at each of the ~1,500 graph nodes per token: every slice gets 2-4 times
slower. With the core mask the reads are 3.4 ms faster (the I/O threads get a fast core) and the shared
expert 2.9 ms slower (they compete with it): no net change. Not tried: sleeping only during the join.

### Threaded soft-cap `tanh` (patch `0008`)

Unary ops split work by rows and `tanh` ran with one task; the 262,144 logits are one row. Now split by
element across all threads; same scalar `tanhf`, text byte-identical on the Mac and the phone.
The node: 6.8 -> 1.3 ms per token on the phone (0.63 -> 0.12 ms on the Mac).

### Experts in the repacked layout

- Engine: `MOE_FLASH_REPACK=1` puts the pool and the staging copy of every repackable expert tensor into
  `CPU_REPACK` buffers and repacks each expert in place after it is read (groups of 8 rows, through ggml's
  own repack function, so no layout knowledge in the engine). The matmuls then go through
  `forward_mul_mat_id` and the `q4_0_4x8` kernel like the core. Decided per tensor, as the model loader does.
- `tools/moe-repack` converts a GGUF in place to that layout. Same file size, same offsets, same slot size,
  so slots per layer and `O_DIRECT` alignment do not change: `block_q4_0x4` is 4 x 18 bytes and the
  conversion only moves bytes inside groups of rows and flips a bit per nibble. `MOE_FLASH_PREPACKED=1` told
  the engine the file is converted (since replaced by a key in the file, see "Hardening" below); a read then
  lands ready to use. The 26B copy on the phone: 60 tensors,
  12.85 GB, 18 s.
- Identity: with repacked experts the engine is byte-identical to stock llama.cpp with repack on (Granite,
  Mac; repack-at-read: 3 configurations, converted file: 4; in `scripts/test-engine.sh`). It is not identical
  to the engine with plain experts: different kernel, last-bit differences, the same kind as core repack
  (`docs/STATE.md`, text identity). On the phone the 26B text differs between plain and repacked experts
  (hit rate 0.9025 vs 0.9000 on the prose prompt); repack-at-read and the converted file give the same text.
  Quality set: see "Hardening" below (no measurable difference).
- Q3_K gate_up variant: no repacked layout for Q3_K at this commit; those tensors stay plain (the Q4_0 down
  tensors would still convert). Not run.

Per token, prose, n = 3 (both with the threaded `tanh`):

| Slice, ms | Plain experts | Repack at read | Converted file |
| --- | --- | --- | --- |
| Expert gate_up | 15.9 | 13.1 | 12.9 |
| Expert down | 8.5 | 7.2 | 7.0 |
| Kick + join | 29.7 | 45.4 | 28.3 |
| Total | 105.4 | 116.5 | 98.1 |

The expert matmuls go from 24.4 to 19.9 ms (-4.5 ms, the predicted ceiling was 18.9). Repack at read costs
17 ms per token in the join and is only an experiment; the converted file has no such cost.

Decode tok/s, median (min-max), n = 5 per prompt:

| Config | Prose | Code | JSON | Prompt tok/s (prose) | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| old build | 7.77 | 6.93 | 7.04 | 12.2 | 6.49 GB |
| new build | 9.22 (9.20-9.24) | 8.06 (8.02-8.07) | 8.30 (8.29-8.34) | 16.5 | 7.07 GB |
| + threaded tanh | 9.61 (9.57-9.71) | 8.36 (8.15-8.42) | 8.64 (8.55-8.69) | 16.3 | 7.06 GB |
| + converted expert file | 10.14 (9.93-10.18) | 8.77 (8.75-8.81) | 9.05 (9.04-9.11) | 18.2 | 7.06 GB |

Tanh: +4%. Converted file on top: +5.5 / +4.9 / +4.7%, and +12 to +18% prompt speed. No memory change.

Hot, prose prompt, matched pair: each config cooled to skin 37.9 C first, then 40 back-to-back repeats
(`results/expk-x3-hot-tanh-20261205-155640`, `results/expk-x3-hot-prepacked-20261205-162425`). Big-core cap
falls 2515 -> 1920 MHz within the first 9-10 repeats in both. Decode tok/s, median of 10 repeats (skin at
the start of the first and last of them):

| Repeats | Threaded tanh, plain experts | + converted expert file | Change |
| --- | --- | --- | --- |
| 1-10 | 8.38 (37.9-46.5 C) | 9.04 (37.9-46.0 C) | +7.9% |
| 11-20 | 7.94 (47.1-49.5 C) | 8.61 (47.2-49.9 C) | +8.4% |
| 21-30 | 7.67 (49.6-51.0 C) | 8.25 (50.2-52.3 C) | +7.6% |
| 31-40 | 7.47 (51.1-52.0 C) | 8.00 (52.7-53.8 C) | +7.1% |

The converted-file run ends 1-2 C warmer and is still ahead. Neither run reached the 56-58 C of the old
hot benchmark in 40 repeats (the room was cooler than on 2026-12-04), so there is no like-for-like number
against the old 5.3 tok/s for these two configs. Other hot data, not matched: threaded tanh with plain
experts at 55.5-56.7 C: 6.78 (6.63-6.96, n = 16, a run that started hot); converted file after 56 repeats
from 28 C: 8.0 at 52 C. Both runs were still drifting down by 0.01-0.02 tok/s per repeat.

Costs of the converted file as first built: a second on-flash format that was not marked in the file (stock
llama.cpp and the engine without the variable read garbage from it), tied to the CPU feature set of the
machine that converted it, and it needs a slot pool. The next section removes the first of these.

## Hardening the converted file (owner's decision after the experiments)

- **Key.** `tools/moe-repack` writes the GGUF key `moe_flash.expert_layout`: per converted tensor type, the
  type name and a 64-bit hash of what this CPU's repack does to a fixed test pattern (phone and Mac both:
  `q4_0:2cabca0d345ab51c`, the `q4_0_4x8` layout). The hash names the byte layout itself, not a build flag.
  The header grows by the key, so the tensor data moves up (64 bytes on the 26B and on Granite); tensor sizes,
  relative offsets and slot size are unchanged.
- **Engine.** The mode comes from the key; `MOE_FLASH_PREPACKED` is gone. It refuses: a layout hash that is
  not what this CPU repacks to, a keyed file with no slot pool, a keyed file with no `--moe-flash` at all
  (the check is in `moe_flash_init`, so it runs for every context of an engine build).
- **Tool.** `--undo` converts back in place and removes the key; `--check` reports the state. Before
  converting, the tool measures the repack of one row group as a byte permutation plus XOR mask, verifies it
  on random data, and converts only tensors where that holds, so every conversion has an inverse. It also
  requires that the header is byte-for-byte what the GGUF writer reproduces, so undo restores the original
  file exactly. It refuses a second conversion, undo of a plain file, and undo of a file made for another
  layout. While it runs the file starts with `MOER` instead of `GGUF`; an interrupted run leaves a file
  that nothing loads (restore from a copy). Both directions need no extra disk space.
- **Tests** (`scripts/test-engine.sh`, Granite, CPU and `GPU=1` pass): converted file byte-identical to stock
  with repack in 4 configurations; 6 refusals (no `--moe-flash`, no pool, second conversion, undo of a plain
  file, engine and undo on a file with another layout hash); undo gives back the original file (`cmp`).
- **Phone, 26B copy** (through the harness): convert 60 tensors / 12.85 GB; undo; `cmp` with the original:
  identical; convert again. Cool bench on the keyed file, n = 5 per prompt: **10.26 / 8.91 / 9.18** tok/s
  (10.08-10.38 / 8.87-8.92 / 9.17-9.24), prompt 17.9 / 22.4 / 28.4, RSS 7.06-7.09 GB: the same as with the
  variable (10.14 / 8.77 / 9.05).
- **Quality** (Mac, the 290 scored items of note 02, k = 8, `tools/quality/tasks.py` with
  `MOE_FLASH_REPACK=1`: repack at read, which is byte-identical to the converted file on Granite):

  | set | n | plain experts | repacked experts | lost / won | identical reply text |
  |---|---|---|---|---|---|
  | multiple choice | 200 | 175 | 175 | 1 / 1 | 197 (one token each) |
  | GSM8K | 60 | 56 | 54 | 2 / 0 | 35 |
  | HumanEval | 30 | 29 | 29 | 0 / 0 | 19 |
  | all | 290 | 260 (89.7%) | 258 (89.0%) | 3 / 1 | |

  Difference -0.7 points, paired 95% interval +/- 1.4, McNemar p = 0.62: no measurable loss; the set cannot
  see less than about 2 points. The plain baseline is the note-02 run (older engine build, before patch 0008).
  Raw replies: `results/quality/tasks-repack/`.
- **Not covered.**
  - llama.cpp built without the engine does not know the key and computes garbage from a converted file.
  - On the phone the "no `--moe-flash`" refusal was not reached: the check comes after the model load, the
    load went to 9.7 GB RSS and the harness's low-memory watchdog killed the process first (no output
    produced). An earlier check would need a change in the model loader.
  - Still CPU-specific: a file converted on one layout must be undone where it was made.
  - Quality was measured on the Mac only, not with the converted file on the phone.

## What did not work / negative results

- OpenMP wait policy, core mask, more I/O threads: see the table above.
- Custom kernel (step 3): not built. After the converted file the expert matmuls are at 40 GB/s of weights,
  inside the range of the best core tensors; nothing specific left to name.

- `simpleperf` not tried (needs `security.perf_harden` changed on the phone); the op timer and the
  bandwidth comparison answered the question.

## Limits

- One prompt (prose) for the breakdown; 127 tokens; n = 3 runs per build on the phone, n = 1 on the Mac.
- Phone "cool" means skin <= 38 C; the governor still capped the big cores at 2515 MHz in all runs after
  the first two of the session. Numbers are for that state.
- Thread 0 timing attributes a node's time to wall time only because every node ends in a barrier.
- GB/s per matmul counts weight bytes only (not the activations) and includes thread fan-out; `membw`
  is a best-of-4-passes sequential read, an upper bound.
- Text with the new build differs from the old build's (different kernels): not compared token by token;
  quality not re-measured. Hit rate on the prose prompt 0.9025 vs 0.8996, so routing moved slightly.
- Stock llama.cpp was not re-measured with the new flags.
- `android/` JNI library not rebuilt with the new flags.
