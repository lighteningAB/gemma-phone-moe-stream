# Flash-to-RAM expert streaming engine — design

Status: M0-M4 built and tested on the Mac, 2026-12-02 (see "As built in
M2/M3" and "As built in M4" below for where reality differs from the
proposal). Line numbers
refer to llama.cpp commit `111f429`.

## Shape

Our engine is a small patch to llama.cpp (76 added lines after M4) plus our own
files under `engine/moe-flash/` in this repo, compiled into libllama from
`LLAMA_MOE_FLASH_DIR` (see `patches/`, `scripts/apply-patches.sh`).
ggml keeps doing the maths.

Per MoE layer the engine owns a **slot pool**: a tensor shaped like the
layer's expert tensor but with `n_slots` experts instead of 128. A small
custom graph op sits between the router's top-k and the expert matmul. It
takes real expert ids, makes sure each one is in a slot (reading it from
flash on a miss), and outputs slot ids. The stock `ggml_mul_mat_id` then
runs against the pool.

This works because the CPU kernel only reads
`src0->data + id * nb02` (`ggml/src/ggml-cpu/ggml-cpu.c:1834`), so a pool
tensor is a drop-in for the full expert tensor.

Options rejected:

| Option | Why not |
| --- | --- |
| Reuse upstream `llama_moe_cache` | Triggered by a cross-backend copy that never fires CPU-to-CPU |
| Custom op doing the whole routed matmul | Reimplements Q4_0 kernels and threading |

## Keeping experts out of RAM

- Mark expert tensors `TENSOR_READ_LAZY` (`src/llama-model-loader.h:70`) in
  `src/models/gemma4.cpp:130-137` and force `LLAMA_LAZY_MODE_ON`. Lazy
  tensors are mmapped with `MADV_RANDOM`, not populated, not mlocked.
- Decode never touches that mmap; it reads through the pool. The pool is
  the only in-RAM copy, so there is no double caching.
- Prompt batches that need more experts than there are slots fall back to
  the stock path through the mmap, then drop those pages with
  `posix_madvise(DONTNEED)`.
- Never use `--check-tensors`; it touches every page.

## Byte ranges

Q4_0 stores 32 elements per 18-byte block and tensors are contiguous, so
expert `e` of a tensor starts at `tensor_offset + e * nb[2]`.

| Tensor | Shape | Bytes per expert |
| --- | --- | --- |
| `ffn_gate_up_exps` (fused) | `[n_embd, 2*n_ff_exp, n_expert]` | `2*n_ff_exp*n_embd*18/32` |
| `ffn_gate_exps`, `ffn_up_exps` (split) | `[n_embd, n_ff_exp, n_expert]` | `n_ff_exp*n_embd*18/32` each |
| `ffn_down_exps` | `[n_ff_exp, n_embd, n_expert]` | `n_embd*n_ff_exp*18/32` |

Fused files need 2 reads per expert, split files 3. GGUF aligns to 32
bytes, not 4096, so direct I/O reads the enclosing aligned range into a
bounce buffer and copies.

**Scale pitfall.** Per-expert scales are indexed by the id passed to the
matmul, which is now a slot id. The engine keeps slot-ordered scale
tensors and rewrites the entry whenever a slot is filled. Biases, post-norm
and LoRA deltas already use real ids. Upstream already has this split:
`build_lora_mm_id(w, cur, ids, slots, cached)` takes real ids for scales
and biases and `slots` for the matmul (used by `llama_moe_cache`), so M3
should feed the remap output in as `slots` rather than replacing
`selected_experts` as the M1 trace op does.

## Slot pool and cache

- One pool per layer, slot index shared across that layer's expert
  matrices. `--moe-flash-mib N` sets the budget;
  `n_slots = budget / (n_layers * expert_bytes)`, minimum 8.
- State per layer: `slot_of[expert]`, `expert_of[slot]`, slot state
  (free / loading / ready), and the token at which it was last pinned.
- Policy is swappable with `--moe-flash-policy lru|lfu` (as built: one
  policy object per layer, so no `il` argument; no pinned policy, the
  routing analysis showed static pinning does not work):

```cpp
struct moe_flash_policy {
    virtual void on_hit(int il, int slot, uint64_t tok) = 0;
    virtual void on_fill(int il, int slot, int expert, uint64_t tok) = 0;
    virtual int  pick_victim(int il, const uint8_t * evictable) = 0;
};
```

- The engine, not the policy, guarantees that experts used by the current
  token are never evicted (the `evictable` mask).
- Counters printed at exit as `metric: name=value`: hits, misses,
  prefetch issued and used, bytes read, read latency (sum, p50, p99), join
  wait. The benchmark harness already parses that format.

## Read path

- `--moe-flash-io-threads` (default 4) doing blocking `pread` on a second
  file descriptor.
- `--moe-flash-direct`: `O_DIRECT` on Linux and Android, `F_NOCACHE` on
  macOS. Buffered mode reads straight into the slot and then calls
  `posix_fadvise(DONTNEED)`.
- First version: a miss blocks inside the remap op.
- Second version: split into **kick** (assign slots, queue reads, return)
  and **join** (wait for the layer's reads). Moving the router above the
  shared MLP in `gemma4.cpp:369-397` lets reads overlap the shared expert's
  compute. Overlapping more than that needs prefetch.

## Tracing

The same custom op in identity mode, `--moe-trace FILE`, with the model
fully in RAM. This comes first because routing analysis on the Mac needs
it. Implemented in M1; as built:

- `llama_context` owns a `moe_flash_engine`; the graph reaches it through
  `cparams.moe_flash`. `process_ubatch` calls `begin_ubatch(n_tokens, pos,
  output)` before computing.
- The hook in `build_moe_ffn` sits after the router weights are final
  (softmax, top-k, normalisation, scale) and before the MoE cache lookup:
  `selected_experts = ggml_map_custom2(ids, weights, route_op, 1, layer)`.
  No `ggml_cont` is needed: `map_custom2` allocates a fresh contiguous
  output and the op reads the strided top-k view itself.
- The recorded weights are the final per-expert multipliers.
- Rows are not always the ubatch's rows: most models (Gemma 4 included)
  drop non-output rows before the last layer (`inp_out_ids`), so during
  the prompt the last layer sees only the output rows. The engine maps
  them back to ubatch rows using `ubatch.output`.
- Records: 32-byte header (magic, version, n_layer, n_expert,
  n_expert_used, record size), then per (ubatch, layer, row): ubatch,
  row, n_rows, pos, layer, `n_expert_used` ids, `n_expert_used` weights
  (20 + 8k bytes). Prompt vs generation is `n_rows > 1`. Layout in
  `engine/moe-flash/moe-trace.h`, reader in `tools/trace/read_trace.py`.
- The engine is sized by `n_layer_all`, since nextn/MTP layers can also
  run `build_moe_ffn`.
- On Metal the op runs on the CPU backend and the scheduler copies ids and
  weights to host, adding two splits per MoE layer. Output stays
  bit-identical; on Granite 1B-A400M decode went from 3.1 to 10.5 ms per
  token. No `-ngl 0` needed.

## Prefetch

```cpp
struct moe_flash_predictor {
    virtual void observe(uint64_t tok, int il, const int32_t * ids, const float * w, int n) = 0;
    virtual int  predict(uint64_t tok, int il, int32_t * out, int max) = 0;
};
```

Called from `kick` (for later layers) and at end of token (for the next
token). Prefetch reads only take evictable slots and run at lower
priority. First predictor: previous token's experts plus per-layer
popularity.

## Correctness

- Unit test: random Q4_0 3D tensor at an unaligned offset;
  `mul_mat_id(full, x, ids)` must equal `mul_mat_id(pool, x, slots)` byte
  for byte under forced evictions, including a per-expert scale case.
- End to end: greedy, fixed seed, 256 tokens, streamed vs lazy-mmap in the
  same binary. Expect identical token ids and logits at equal thread count.

## GPU

Lazy experts and the pool are CPU weights, so with the core on OpenCL the
scheduler splits each layer as `--cpu-moe` does. The remap and expert
matmul nodes are pinned to the CPU backend. Risks: the big-batch expert
upload path may pull mmapped experts onto the GPU during prompt
processing; about 60 backend switches per token; GPU memory comes out of
the same physical RAM.

## Milestones

| # | Deliverable | Size |
| --- | --- | --- |
| M0 | Spikes, no patch: tensor/offset dump for the 26B file; `flash-bench` (3 MB random pread, direct vs buffered, 1–8 threads, Mac and phone) | ~150 lines |
| M1 | `--moe-trace`: engine skeleton, identity op, reader script (done: patch 39, own ~250 incl. reader) | patch 30, own 150 |
| M2 | `--moe-flash`: lazy experts, mmap fallback, RSS check (done) | patch 10 |
| M3 | Pool, LRU, synchronous pread, slot remap, metrics, both tests (done, with LFU and direct reads; patch 38, own ~600 incl. test) | patch 20, own 300 |
| M4 | I/O thread pool, direct I/O, kick/join, router reorder (done: patch +9/-1, own ~350 incl. tests; staging copy for prompts instead of the mmap fallback) | patch 15, own 200 |
| M5 | Policies (LFU and protect-current already in M3; pinned dropped) | own 150 |
| M6 | Predictor interface and first predictor | own 150 |
| M7 | Android CPU, then OpenCL core | scripts |

## As built in M2/M3

Code: `patches/0002-*.patch` (+38/-16 lines: params and options, Gemma 4
expert tensors marked `TENSOR_READ_LAZY`, `build_lora_mm_id` uses the pool
when given slots), `engine/moe-flash/` (`moe-flash.cpp` engine and pool,
`moe-flash-policy.cpp`, `moe-flash-model.cpp` glue that finds the expert
tensors, their GGUF offsets and scales), `tests/test-remap.cpp`
(`scripts/test-engine.sh`). Options: `--moe-flash` (lazy experts, no pool),
`--moe-flash-mib N`, `--moe-flash-policy lru|lfu`, `--moe-flash-direct`.

**Lazy experts (M2).** The expert tensors are always created with
`TENSOR_READ_LAZY`; under the default `--lazy-mode auto` that changes nothing
(each is < 4 GiB), and `--moe-flash` forces `--lazy-mode on`. Right after
load, measured with `vmmap` (no warmup, waiting at the prompt): stock
`--no-repack` has 12.9 GB of the file resident, `--moe-flash` 1.5 GB (the
non-expert tensors), with or without a pool (the pool's pages are only
touched when filled).

**Pool layout (spike, M4 Pro, 8 threads).** Stock CPU decode of the 26B:
51.0 tok/s with `--no-repack`, 19.8 tok/s with the default repack (the
repacked copy is 14.5 GB of anonymous memory on a 24 GB Mac and swaps). A
micro-benchmark of one layer's expert matmuls at decode shape (8 random of
128 experts, gate_up + down): plain CPU buffer 0.27-0.31 ms, `CPU_REPACK`
(`q4_0_4x8`, i8mm) 0.23-0.24 ms, so repacking would save about 1-2 ms per
token. Filling one expert slot costs 0.05 ms as a copy and 0.25 ms through
repack (`ggml_backend_tensor_set` on a per-slot view of a pool allocated in
`CPU_REPACK`, which works because rows are interleaved in groups of 4 inside
each expert). Repacked and plain results also differ in the last bits
(max abs 3e-6). Decision: the pool is a plain CPU buffer filled by `pread`
straight into the slot. At the hit rates we see (10-60 misses per token) the
extra 0.2 ms per fill costs more than the kernel saves, and the plain pool
is bit-identical to the mmap fallback. Revisit (repack at fill time) once
misses are below ~5 per token or if the phone's kernels differ more.

**Pool and remap (M3).** `n_slots = budget / (sum over MoE layers of one
expert's bytes)`, clamped to [8, 128]; pool tensors are
`[ne0, ne1, n_slots]` per expert tensor plus an F32 `[n_slots]` scale for
tensors with a per-expert scale. The scale pitfall is real:
`ggml_mul_mat_id_ext` indexes the scale with the matmul ids, so the unit
test shows that the model's scales indexed by slot give wrong results; the
pool keeps slot-ordered scales. The route op runs on one thread: first it
protects every resident expert of the ubatch (`used_at[slot] = ubatch`),
then it maps ids to slots, filling misses synchronously with `pread` on a
second fd (`--moe-flash-direct`: `F_NOCACHE` / `O_DIRECT` with a 4096-aligned
bounce buffer of one tensor slab + 8 KiB; buffered reads on Linux call
`posix_fadvise(DONTNEED)`). Protecting all resident ids before filling
matters: without it a miss could evict an expert needed later in the same
token, which cost 7 points of hit rate at 1 GB.

**Fallback.** Decided when the graph is built, from the row count only, so
reused graphs stay valid: a layer uses the pool if `n_rows * k <= n_slots`
(or the pool holds all experts), otherwise its matmuls read the lazily
mapped tensors with the real ids. This is conservative (it assumes no two
rows share an expert); prompt ubatches fall back except the last layer,
which only computes the output rows. After a fallback ubatch the engine
calls `posix_madvise(DONTNEED)` on the expert ranges; on macOS this does not
reduce the resident mapped-file size (6.9 GB resident after a prompt with a
4 GB pool), the pages are clean and the kernel reclaims them under pressure.
Needs checking on Android, where `MADV_DONTNEED` drops file pages.

**Metrics** (stderr at context exit): `hits misses hit_rate hit_rate_decode
bytes_read read_ms_sum read_ms_p50 read_ms_p99 fallback_ubatches
n_slots_per_layer` (read latency per expert fill, both tensors).

**Results** (prose-sky prompt, CPU build, 8 threads, greedy, 357 generated
tokens; all buffered and direct runs warm: the 14.4 GB file sits in the page
cache, `F_NOCACHE` does not evict cached pages, so reads are memory copies,
p50 0.19-0.40 ms per 3.3 MB expert):

| run | decode tok/s | hit rate (decode) | peak footprint (anon) | max RSS |
| --- | --- | --- | --- | --- |
| stock (repack) | 38.5 | - | 14.9 GB | 16.5 GB |
| stock `--no-repack` | 41.8 | - | 0.6 GB | 15.1 GB |
| `--moe-flash`, no pool | 42.9 | - | 2.0 GB | 13.3 GB |
| LRU 1 / 2 / 4 / 8 GB | 23.6 / 30.0 / 34.5 / 35.4 | 48.4 / 69.1 / 88.7 / 97.3 % | 2.9 / 3.9 / 6.0 / 10.0 GB | 11.8-13.5 GB |
| LFU 1 / 2 / 4 / 8 GB | 24.6 / 32.1 / 38.0 / 34.3 | 50.9 / 73.3 / 90.5 / 97.3 % | same | same |
| LRU 4 GB direct | 37.5 | 88.7 % | 5.9 GB | 14.8 GB |

Max RSS on macOS counts the mapped file pages the prompt faulted in, so the
anonymous footprint is the pool's real cost. Single runs; run-to-run noise
is several tok/s (stock repack measured 32.9 and 38.5). At 8 GB the pool
plus page cache exceed RAM and fills stall on page faults (p99 17 ms).
These numbers say nothing about flash speed; they only show the engine's
CPU overhead with free reads.

Hit rate vs the simulator on the same run's own trace (cold, all generated
tokens): LRU engine 48.4 / 69.1 / 88.7 / 97.3 % vs sim 48.4 / 69.0 / 88.6 /
97.0 %; LFU 50.9 / 73.3 / 90.5 / 97.3 % vs 51.7 / 71.6 / 90.1 / 97.0 %. LFU
differs by up to 1.7 points because ties are broken per lookup, not per
token. The Metal trace of the same prompt in the notebook predicted LRU
48.9 / 69.0 / 88.5 / 97.0 %.

**Correctness.** Unit test: byte-identical under ~780 evictions per run,
both policies, buffered and direct. End to end: generated text and the
routing trace (ids and fp32 router weights of every layer and token) are
byte-identical between `--moe-flash` without pool, all pool sizes, both
policies and direct reads. Against stock they are identical only with
`--no-repack` (stock `--no-repack` = flash no pool = 1 GB = 8 GB, 361
tokens); with the default repack, stock's expert matmuls use the repacked
kernel and the first differing router weight is in layer 1 of the warmup.
`-ot exps=CPU` does not avoid this: overrides to CPU still pick
`CPU_REPACK`.

**Metal (`-ngl 99`).** Works. 200 tokens: stock (with `--moe-trace`) 42.8
tok/s, `--moe-flash` no pool 31.3, 4 GB pool 8.2 tok/s (expert matmuls and
the route op on the CPU, three splits per MoE layer). The 4 GB pool's
output matched stock Metal; the no-pool run diverged at warmup layer 1. Not
investigated further.

## As built in M4

Code: `patches/0003-*.patch` (+9/-1: `--moe-flash-io-threads N`, the graph
passed to `build_route`, Gemma 4 hands its shared expert to the engine),
`engine/moe-flash/moe-flash-io.{h,cpp}` (read threads), kick/join and the
staging copy in `moe-flash.cpp`, `tests/test-remap.cpp` and
`scripts/test-engine.sh` extended.

**I/O threads.** `moe_flash_io`: N threads (default 4) doing blocking `pread`
from one shared queue on one fd. A layer's fills are staged by the kick op and
submitted as one batch. Every read is split at file offsets that are
multiples of 2 MiB (`MOE_FLASH_CHUNK_KIB` overrides), so one missing 3.3 MB
expert (2.2 + 1.1 MB) is 3-4 pieces on several threads. On the Mac SSD
1, 2 and 4 MiB pieces were equally fast with 4 threads; 512 KiB was slower,
and with 1 thread bigger was better. Zero-copy: buffered reads go straight
into the slot (then `POSIX_FADV_DONTNEED` on Linux; the fd also gets
`POSIX_FADV_RANDOM` / `F_RDAHEAD 0`, so no readahead). Direct reads use a
4096-aligned per-thread bounce buffer of one chunk and a `memcpy` on the I/O
thread: `O_DIRECT` needs the buffer, offset and length aligned, and a slot's
address is congruent to its expert's file offset mod 4096 only by chance
(expert strides are 2048 / 1024 mod 4096); pieces where all three are
aligned skip the copy. macOS `F_NOCACHE` has no alignment rule, but
unaligned reads straight into the slot measured ~10% slower than the bounce,
so the Mac takes the Android path too.

**Kick/join.** With a pool, `build_route` emits two ops: kick
(`map_custom2(ids, weights)`: protect residents, assign slots, write slot
scales, submit the reads, output slot ids) is expanded into the graph
immediately, right after the top-k; join (`map_custom1_inplace` on kick,
waits for the batch) feeds the expert matmuls. Slot bookkeeping is done
entirely on the kick thread before any read is submitted, so the
"protect every resident expert of the ubatch first" rule from M3 carries
over unchanged: a slot handed out in this ubatch has `used_at == ubatch`
and is not evictable while its read is in flight; the previous layer's
reads are always joined before the next kick (kick also waits defensively,
e.g. after an aborted graph). The reads' writes happen before `wait()`
returns, and ggml's barrier after the join op publishes them to the matmul
threads.

Deviation: moving the router was not enough. `build_moe_ffn` expands its
own outputs, so the routed experts were in the graph before Gemma 4's
shared expert, which the model only expands at the end of the layer; kick
and join ended up adjacent (measured gap 0.02 ms per layer). Fix (two lines
in `gemma4.cpp`): the model calls `moe_flash->set_overlap(cur_mlp)` before
`build_moe_ffn`, and `build_route` expands that tensor between kick and
join. Node order is now top-k, kick, shared expert, `ffn_norm_2`, join,
expert matmuls (checked with `llama-eval-callback`). Nothing else in the
layer is independent of the routed experts, so this is the whole window
without prefetch or splitting `mul_mat_id` into hit and miss parts. Its
size: on the Mac (8 threads) the gap is 0.13 ms per layer at decode, about
0.5 s per 128-token run vs 3-13 s of read wall time (2-10% hidden); on the
phone compute is ~5x slower, so expect ~0.6 ms per layer.

**Prompt path.** Ubatches with `rows * k > n_slot` no longer fall back to
the mmap. They run on a **staging copy**: one buffer shaped like a whole
layer's expert tensors (428 MB on the 26B), shared by all layers since they
run one after another. Kick reads every distinct selected expert of the
ubatch into it at its real index (`memcpy` from the pool for resident ones),
the matmuls use the real ids and slot-free scales (`[n_expert]` copy). The
pool itself is not touched by prompt ubatches. With this the lazily mapped
expert tensors are never read when a pool is configured, and no `-ub` is
needed. Cost: decode after a long prompt starts with whatever the pool held
(hit rate over the first 16 tokens after a 631-token prompt: 67%).

**Metrics** added: `io_threads`, `io_busy_ms` (thread time in reads and
copies), `io_wall_ms` (per layer, kick to last read done, summed),
`join_wait_ms` (time joins blocked compute), `io_overlap_ms` (= wall - join
wait), `kick_join_gap_ms` (compute between kick and join: the upper bound
for overlap), `staged_ubatches`, `staged_experts`. `read_ms_*` are now per
pool fill from submit to done, so with one thread they include queueing
behind the layer's other fills and are not comparable with M3's. Removed:
`fallback_ubatches`.

**Correctness.** Unit test: 300 random ubatches (1, 2 rows on the pool, 3
rows staged) + a scripted sequence, for LRU/LFU x buffered/direct x 1/4 I/O
threads, also with 4 KiB chunks (every expert read as several pieces on
several threads), with the reference computed in the graph between kick and
join. Byte-identical in all. The scripted sequence (under LRU) fills the
pool, then sends ubatches that miss first and hit the oldest residents last
(`{0, 1, 24, 25}` with 24 and 25 the LRU victims): it must cost exactly 8
misses; with the protection loop removed it costs 16 and the test fails.
60 repeated runs passed. ThreadSanitizer: not run; Apple clang 17's TSan
runtime crashes on this macOS (Darwin 25.6) even for a 5-line program, and
no Linux toolchain or running Docker is available on the Mac. End to end
(Granite 1B-A400M, 96 tokens, `--no-repack`): stock = `--moe-flash` = 64 MiB
pool with 1 and 4 threads = direct + LFU = 1 GiB pool, and `-ub 1` with a
pool = stock `-ub 1`. 26B, prose-turn prompt, 128 tokens: every M3 and M4
run at 1/2/4 GB, 1 and 4 threads, has the same output as stock
`--no-repack` (md5 `af43a996`); long prompt, 16 tokens: M4 = stock = M3
default (md5 `bbec86f6`).

**Results (Mac, M4 Pro, CPU build, 8 threads, LFU, direct).** The model
file's page cache residency drifts between runs (`mincore`; `F_NOCACHE`
reads hit cached pages and do not add new ones, stock and M3's mmap fallback
fault pages in); it was 68% -> 52% during the decode sweep and 37-97% for
the prompt runs. M3 decode is with `-ub 1` (so its prompt also went through
the pool and did not warm the cache).

| decode tok/s (prose-turn, 128 tokens) | 1 GB | 2 GB | 4 GB |
| --- | --- | --- | --- |
| M3 (sync, 1 read thread) | 10.6 | 16.2 | 22.6 |
| M4, 1 I/O thread | 9.0 | 14.4 | 20.4 |
| M4, 4 I/O threads | 15.6 | 21.4 | 27.8 |

Stock `--no-repack` (no pool, file mostly cached): 36.6 tok/s. M4 with one
thread is 8-15% slower than M3: the hand-off to the I/O thread
and the chunking cost more than the shared-expert overlap gains on the Mac.
A join that executes queued pieces itself while it waits would fix it; not
done.

| prompt tok/s, 631-token prompt, 4 GB pool | cache | tok/s |
| --- | --- | --- |
| stock `--no-repack` | 68 -> 93% (faulting in) / 97% | 46.5 / 56.1 |
| M3 default (mmap fallback) | 37 -> 68% | 39.2 |
| M3 `-ub 4` | 37% | 19.8 |
| M4 default, 1 / 4 I/O threads | 37% | 57.2 / 84.0 |
| M4 default, 4 I/O threads, 1 GB pool | 37% | 79.9 |
| M4 default, 4 I/O threads | 97% | 106.4 |

The staging copy beats stock on the Mac: the expert data is read once per
ubatch and layer into a 428 MB buffer that is reused, instead of being
touched through 13 GB of mapped pages. On the 45-token prose-turn prompt M4
gets 31-39 tok/s (4 threads) vs 10-15 for M3 `-ub 1`. On the phone the
prompt reads about 3.3 MB x ~100 distinct experts x 30 layers per ubatch
(~10 GB, ~2.6 s at 3.9 GB/s); for a 45-token prompt that is comparable with
the compute, so the short-prompt phone number may land near `-ub 4`'s 6.4
tok/s rather than near stock; long prompts amortise it.

## Unknowns to settle in M0

1. Real dimensions, scales, fused vs split in the 26B file. Settled from
   the GGUF header of `gemma-4-26B_q4_0-it.gguf` (2026-12-02): 30 layers,
   all MoE; `n_embd` 2816, `n_ff_exp` 704, 128 experts, top 8; fused
   `ffn_gate_up_exps` `[2816, 1408, 128]` and `ffn_down_exps`
   `[704, 2816, 128]`, both Q4_0; per-expert `ffn_down_exps.scale` F32
   `[128]` (no gate_up scale); router `ffn_gate_inp` F32; alignment 32.
   One expert is 2,230,272 + 1,115,136 = 3,345,408 bytes (2 reads), so a
   layer's 128 experts are 428 MB, all experts 12.8 GB, and a fully cold
   token (240 experts) 0.80 GB.
2. Whether `O_DIRECT` works on the phone's `/data/local/tmp`.
3. Kernel speed: the ARM-optimised Q4_0 path only applies to "repacked"
   buffers, so the pool and lazy experts would use the generic path.
   Settled on the Mac (M4 Pro) before M3, see "Pool layout" below: the pool
   stays in the plain CPU buffer.
4. Cold-token cost: 240 experts at about 3 MB is roughly 0.7 GB.
5. Whether Android's zram tries to compress the pool.
