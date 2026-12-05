# 05 — Where a decoded token's time goes, and the expert kernel question

Branch `expert-kernel`, 2026-12-04/05. Status: **gate 1 (profile) done; steps 2 and 3 not started.**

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

## What did not work / negative results

- Pre-repack and custom kernel: not built, because the measured ceiling is under 5%.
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
