# Running Gemma 4 26B A4B on a phone by streaming experts from flash

## The question

Gemma 4 26B A4B is a mixture-of-experts model. Each of its 30 layers has 128 routed experts
(feed-forward blocks chosen per token by a router; 8 are used per token) and one shared expert
(a dense block every token uses). In the QAT Q4_0 file (14.44 GB) the routed experts take
12.85 GB and everything else, the core, takes 1.59 GB. A token therefore needs the whole core
but only 240 of 3,840 routed experts, each 3.35 MB.

The question: can a phone keep the core in RAM, read routed experts from flash on demand, and
decode at a usable speed in much less memory than the file size? Expert streaming for this
model exists on desktop-class hardware (`docs/research/2026-12-02-prior-art.md`); we found no
Android result and no published routing-locality data for Gemma 4.

## Setup

**Phone.** Nothing Phone (3), Snapdragon SM8735, Adreno 825, Android 16, 15.5 GB RAM shared between CPU and GPU, not rooted. All runs
use 6 CPU threads. The binaries are llama.cpp command-line programs started over adb.

**Engine.** Six patches on llama.cpp commit `111f429` plus `engine/moe-flash/`.

**Measurement.** `bench/run.py` starts each run through one on-device shell script that also
samples CPU clocks, memory and about 30 thermal zones every 0.5 s, so there is no adb traffic
during a run. The same script is a watchdog: it marks the workload as the kernel's first
choice to kill, and kills it itself if free memory stays under a threshold (2 GB for engine
runs, 1 GB for stock in the final benchmark) or a deadline passes. Decode speed is tokens per
second for 128 generated tokens, greedy.

**Cool, burst, hot.** A cool run starts after the harness waits for skin temperature of 38 C
or lower. Because generations are short, cool numbers are burst numbers: the first 20 seconds
or so of work on a cooled phone. Hot means the same run repeated back to back with no cooling
(16 repeats; skin 54-57 C, big-core clock capped at 1920 MHz throughout).

## Why stock llama.cpp struggles

Stock llama.cpp maps the file and lets the kernel page experts in. On this phone that path is
slow. `tools/flash-bench` measured 3 MiB random reads from flash:

| Read path | Throughput |
| --- | --- |
| `O_DIRECT`, 1 thread | 1.6 GB/s |
| `O_DIRECT`, 4 or more threads | 3.9 GB/s |
| mmap page faults | 0.03-0.14 GB/s |

Stock with default settings repacks weights into anonymous memory; that run hung the phone and
needed a reboot. Stock with `--no-repack` runs, at about 11.4 GB peak resident memory, and is
unstable: across 5 cool repeats the prose prompt ranged from 3.86 to 5.19 tokens/s, and hot it
fell as low as 1.29.

## The engine

**Slot pool.** Each layer owns a tensor shaped like its expert tensor but with `n_slots`
experts instead of 128: 21 slots per layer for a 2 GB pool, 42 for 4 GB. A custom graph
operation between the router's top-k and the expert matmul maps real expert ids to slot ids,
reading missing experts from the file. The stock matmul kernel then runs against the pool
unchanged. Per-expert scales have to follow the slots; getting that wrong gives wrong output
silently, and a unit test covers it.

**Hit rate and eviction.** The hit rate is the fraction of selected experts already in the
pool. On a miss a slot is evicted by LRU or by LFU with aging (the benchmarks use LFU).
Experts needed by the current token are never evicted.

**Direct I/O and I/O threads.** Misses are read with `O_DIRECT` by four threads, in pieces
split at 2 MiB file offsets, through aligned bounce buffers.

**Overlap with the shared expert.** The operation is split into kick (assign slots, queue
reads) and join (wait). The shared expert's computation is placed between them so reads
overlap it. The window is small: with a 4 GB pool the join still waits about 5 s per run and
the overlap hides under 1 s.

**Staging for prompts.** A prompt batch can select more experts than the pool has slots. Such
batches run on a staging buffer the size of one layer's experts (428 MB), reused by all
layers; the pool is untouched. Decode after a long prompt therefore starts with whatever the
pool held before.

## Results

Final benchmark: three prompts, 5 cool repeats each, median decode tokens/s. Stock ranges in
parentheses; engine spread is under 1.5% cool and about 1% hot. Hot is the prose prompt
(stock: 12 repeats).

| Config | Prose | Code | JSON | Hot, prose | Peak RSS |
| --- | --- | --- | --- | --- | --- |
| Stock `--no-repack` (mmap) | 4.54 (3.86-5.19) | 3.45 (2.54-3.65) | 3.05 (2.30-3.95) | 3.23 (1.29-3.97, falling) | ~11.4 GB |
| Engine, 2 GB pool, 8 experts | 6.18 | 5.68 | 5.28 | 4.6 | 4.5 GB |
| Engine, 4 GB pool, 8 experts | 7.77 | 6.93 | 7.04 | 5.3 | 6.5 GB |
| Engine, 4 GB pool, 6 experts | 8.94 | 7.79 | 8.36 | 6.0 | 6.5 GB |
| Engine, 4 GB pool, 6 experts, Q3_K `gate_up` | 9.09 | 8.43 | 8.73 | 6.2 | 6.4 GB |

Pool size and I/O threads come from an earlier sweep (prose prompt, cool, n = 2, 8 experts,
LFU, direct reads). Its 2 GB and 4 GB values are slightly higher than the final benchmark's
(6.3 and 8.0 against 6.18 and 7.77); the final table takes precedence.

| Pool | 1 GB | 2 GB | 4 GB | 8 GB |
| --- | --- | --- | --- | --- |
| Decode, 4 I/O threads | 4.8 | 6.3 | 8.0 | 8.2 |
| Decode, 1 I/O thread | 3.1 | 4.3 | 6.0 | 6.5 |

Above 4 GB the phone is bound by compute, not reads. One I/O thread costs 21-35% of decode
speed. Buffered reads instead of direct, at 4 GB with 4 threads, gave 6.6 tokens/s. Prompt
speed in that sweep was 11.5-13 tokens/s with 4 threads and 7.1-7.9 with one.

## What routing looks like, and what it ruled out

Routing traces were collected on the Mac: 12 prompts in 5 kinds, 6,480 generated tokens,
greedy (`docs/notebook/01-routing-analysis.md`). The corpus is small; differences of a point
or two are noise.

- Popularity is skewed within a conversation, not globally. One prompt covers half its
  selections with about 12 of 128 experts per layer; pooled over all prompts it takes 30, and
  95% coverage takes 96.
- A token reuses 40% of the previous token's experts, but a shuffled-token baseline already
  gives 27%. Most reuse is the conversation's working set, not token-to-token continuity.
- Simulated warm hit rate for LRU at 1 / 2 / 4 / 8 GB: 42 / 64 / 84 / 98%. LFU with aging is
  0.4-2.7 points better at 4 GB on every prompt kind. The engine's measured hit rate on the Mac
  was within 0.3 points of the simulator (LRU).

Two ideas were ruled out by this data and not built:

- **Pinned hot experts.** A set chosen offline from other prompt kinds reaches a 40% hit rate
  at 4 GB, against 84% for LRU. Half pinned, half LRU (74%) is worse than plain LRU.
- **Prefetch from routing history.** Against a 4 GB pool, the best predictor (the prompt's own
  decayed history) recalls 36% of misses when prefetching 8 experts per layer, a precision of
  5.6%: an 18-fold read amplification. Predictors from other prompts or from the previous
  layer are at chance. The gap to the offline optimum (92.5% at 4 GB) would need information
  the traces do not contain, such as computing the next layer's router early. That was not tested.

## Experiments

### Fewer experts per token

The number of routed experts per token, k, can be lowered at load time; the remaining router
weights are renormalised. Phone, prose prompt, cool, n = 2:

| k | 2 GB pool | 4 GB pool |
| --- | --- | --- |
| 8 | 6.2 | 7.8 |
| 6 | 7.6 | 9.1 |
| 4 | 9.2 | 10.3 |

Quality was measured on the Mac on 290 scored items: 200 four-choice questions (MMLU and
ARC-Challenge), 60 GSM8K problems, 30 HumanEval problems with the code executed.

| k | Correct, of 290 | Paired difference from k = 8 |
| --- | --- | --- |
| 8 | 260 (89.7%) | |
| 6 | 260 (89.7%) | 0.0 points [-2.1, +2.1], p = 1.0 |
| 4 | 242 (83.4%) | -6.2 points [-9.8, -2.6], p = 0.001 |

k = 6 shows no measurable loss; this rules out a pooled loss above about 2 points, not a
1-point loss. k = 4 loses about 6 points. Thirty code problems are too few to say anything
about code beyond "no collapse".

### Expert precision

Only the routed `gate_up` tensors were requantized from Q4_0 to Q3_K with an importance
matrix; the core is byte-identical. An expert becomes 16% smaller, not more, because the
`down` tensor (one third of an expert) has rows of 704 weights and the sub-4-bit types in this
llama.cpp need multiples of 256, so it cannot go below Q4_0. On the Mac the Q3_K variant picks
the same top token as all-Q4_0 on 95.4% of chat-text positions; no task scores were run. On
the phone (prose, cool, n = 2, k = 8) decode went from 6.2 to 6.5 tokens/s at 2 GB and from
7.4 to 7.8 at 4 GB, with 25% fewer bytes read. For the bytes saved, fewer experts per token is
the better trade.

### GPU core on Adreno

Negative result. Putting the core on the Adreno through OpenCL with experts on the CPU is
slower than CPU only. Phone, 4 GB pool, prose, n = 2: CPU only 7.8 tokens/s; all layers on the
GPU 6.1 (6.6 without the overlap layout); half the layers 7.0. Per-token timing with all
layers on the GPU: CPU expert maths 77.5 ms, waiting for the GPU 46.4 ms, issuing GPU work
26.7 ms, all copies between CPU and GPU 0.7 ms. Copies are not the cost. The GPU does help
prompt processing: a 2,674-token prompt ran at 23.3-23.5 tokens/s against 18.2-19.4 on the
CPU (+24%).

### Abliterated model routing

The same 12 prompts were traced on an abliterated variant (Q4_K). On identical prompt tokens it
selects the same expert set as the original on 86% of rows, against 99.8% for a same-model
control with a different batch size. Skew, adjacent reuse and simulated LRU hit rates are the
same to within a point (84.2% in both at 4 GB). The two files differ in quantisation as well
as abliteration, so the 14% is not attributable to abliteration alone.

### Heat

In the final benchmark hot decode is 26-33% below cool across the four engine configs (4 GB
pool, 8 experts: 7.77 to 5.3), about 30%. A separate 10-minute continuous generation, where
context also grew to about 2,700 tokens, lost about 40% of its output rate and ended near
3.5 tokens/s. The hottest CPU zone reached about 107 C during runs.

### Context length

Decode slows as context grows: 126 ms per token at about 170 tokens of context, 196 ms at
about 2,700 (4 GB pool). About 11 ms of the extra 70 is I/O (hit rate 0.82 against 0.90); the
rest is compute. The dense Gemma 4 E4B, fully in RAM without the engine, shows the same
effect (90 to 117 ms per token), so this is attention cost in llama.cpp, not the engine. The
cold pool after a staged prompt costs only the first tokens (4.0 tokens/s over the first 16).

## Negative results and incidents

- Stock llama.cpp with default settings hung the phone; it needed a reboot.
- A stock run with partial GPU offload (`-ngl 8`), started directly over adb without the
  watchdog, ended in a kernel panic: "System is deadlocked on memory".
- An 8 GB pool with a 2,674-token prompt was killed by the watchdog (free memory under 2 GB),
  twice.
- Stock on the OpenCL build loads the model into anonymous memory and is killed by the watchdog.
- GPU core: slower than CPU for decode. Pinned experts and history prefetch: not viable.
- Raw wikitext perplexity is a poor quality measure for this model; it improved for a variant
  that was worse on every other measure.

## Limitations and threats to validity

- The benchmark numbers come from shell binaries over adb. A later Android service app (`docs/android-service.md`) matched shell decode speed in one short cool session (7.75-8.03 tok/s, n=3) with about 1.1 GB higher RSS; hot and memory-contended runs inside an app are not measured.
- The phone charged over USB with the screen on throughout. There are no energy numbers.
- Stock ran on the CPU build with `-c 2048`, the engine on the OpenCL build with `-ngl 0
  -c 4096`. The stock comparison is not like for like in build or context size.
- One phone. Three short prompts, 128 tokens. Sweeps other than the final benchmark are n = 2,
  one prompt.
- Quality was measured on the Mac. MMLU, ARC, GSM8K and HumanEval are public and may be in the
  training data; that inflates absolute scores for every k alike.
- Precision variants were requantized from Q4_0, not from an unquantized checkpoint, so their
  quality numbers are pessimistic.
- ThreadSanitizer was not run (the toolchain's runtime crashes on the host).
- Notebook 02's first wikitext table mixes two perplexity estimators (1313 for k = 8 against
  values computed differently for other k), which overstates its ratios. Notebook 03 documents
  this. The KL divergence, top-1 and task columns are unaffected.
- Text identity depends on settings. By default the engine repacks the core, and its text
  differs from stock `--no-repack`. The engine with `--no-repack` reproduced stock's text
  exactly (4 GB pool) at 7.3 tokens/s against 8.0. Text also changes with prompt batch size.
- Routing analysis used 12 prompts, greedy, non-thinking answers, on one quantisation.

## What we would do next

- Run unplugged over Wi-Fi adb to get energy per token and longer thermal runs.
- A longer steady-state stock baseline, and a second phone.
- Test layer-ahead router lookahead, the one prefetch signal the traces could not evaluate.
- Store the `down` tensor so it can go below 4 bits, and requantize from the unquantized QAT
  checkpoint.
- Drop experts by router weight threshold rather than a fixed k.
- Measure the Android service app hot and under memory contention, and run ThreadSanitizer on a Linux host.
