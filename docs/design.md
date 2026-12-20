# Flash-to-RAM expert streaming engine — design

Status: M6 (GPU scheduling, see "M6" at the end) built 2026-12-03 and measured on the phone (negative for decode; see docs/STATE.md).
M0-M4 built and tested on the Mac, 2026-12-02; M5 (core on the GPU,
experts on the CPU) built and measured on the Mac (see "As built in
M2/M3", "As built in M4" and "As built in M5 (GPU core)" below for where reality differs from the
proposal). Line numbers
refer to llama.cpp commit `111f429`.

## Shape

Our engine is a small patch to llama.cpp (82 added lines after M5, 167 after M6, of which ~70 are
hop-timing metrics and 2 an optional OpenCL patch) plus our own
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
the same physical RAM. (As built in M5: the pool and staging buffers are
marked as weights so this holds; see "As built in M5".)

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

(The GPU-core work was done as "M5" in the orchestrator's numbering; the
policy row above was already covered in M3.)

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
output matched stock Metal; the no-pool run diverged at warmup layer 1.
Explained in M5: the pool's matmuls actually ran on the GPU after copying the
whole pool, the no-pool run's on the CPU; both are correct.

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
Since 2026-12-20 the copy is replaced by default with a 16-slot **staging
ring** (54 MB instead of 428 MB); see "Staging ring" below.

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

## As built in M5 (GPU core)

Code: `engine/moe-flash/moe-flash.cpp` (pool and staging buffers marked as
weights; `--moe-flash-no-overlap`), `patches/0004-*.patch` (+7/-1: the option,
Gemma 4 also hands the routed experts' input to `set_overlap`),
`scripts/test-engine.sh` (`GPU=1` mode), `bench/configs/26b-flash-gpu.json`.

**The M3 divergence was not a bug.** The scheduler places an op with a
weight on the backend that owns the weight's buffer, but only for buffers
with usage `WEIGHTS` (`ggml-backend.cpp:1398`). The pool was allocated with
`ggml_backend_alloc_ctx_tensors_from_buft` (usage `ANY`), so its matmuls were
placed next to their GPU neighbours and the scheduler copied the whole pool
tensor of every layer to the GPU as a split input, every graph. The lazy
expert tensors (`--moe-flash` without pool) are model weights in a CPU
buffer, so their matmuls ran on the CPU. Routing traces (`--moe-trace`, 26B,
prose-turn, 64 tokens, Metal `-ngl 99`) are byte-identical in two groups:

| group | runs (all byte-identical within the group) |
| --- | --- |
| expert matmuls on the GPU | stock; M4 engine with 4 GB pool (pool copied to the GPU) |
| expert matmuls on the CPU | stock `-ot exps=CPU`; `--moe-flash` no pool; M5 engine 2 / 4 GB, with and without overlap |

Between the groups, and against stock CPU, the differences are ordinary
float noise (`tracediff`, same 64-token runs; all produce the same text,
and all 128-token prose-turn runs in this section print md5 `af43a996`, the
same as stock CPU `--no-repack`):

| comparison | same expert set | same top-1 | router weight max / mean abs diff |
| --- | --- | --- | --- |
| stock GPU vs stock GPU `-ot exps=CPU` | 97.98 % | 99.53 % | 1.4e-2 / 2.9e-4 |
| stock GPU vs stock CPU | 94.48 % | 99.02 % | 4.4e-2 / 6.0e-4 |
| stock GPU `-ot exps=CPU` vs stock CPU | 94.76 % | 99.08 % | 4.4e-2 / 5.8e-4 |

On the phone the same bug is fatal rather than slow: the OpenCL backend's
Q4_0 `set_tensor` path (sub-buffers for the SOA layout) fails on a copy into a
compute-buffer tensor, which matches the orchestrator's probe of the M4
engine (`CL_INVALID_MEM_OBJECT`, `ggml-opencl.cpp:15169`, first graph with
the pool). On Metal the tensors copied before the fix were exactly
`moe_flash.pool.blk.N.ffn_gate_up_exps` / `ffn_down_exps` (89 + 44 MB per
layer at 4 GB), `moe_flash.pool_scale.*`, and for prompt ubatches
`moe_flash.stage.blk.N.*` (272 + 136 MB).

**Fix.** `ggml_backend_buffer_set_usage(pool_buf / stage_buf, WEIGHTS)`.
Nothing else: the scheduler now runs the expert matmuls on the CPU backend
(the GPU backends do not accept CPU buffers), like the model's own CPU
weights. After it, no graph (prompt or decode, `-ngl 8` and `-ngl 99`,
`--no-op-offload`) has a pool, staging or expert tensor among the GPU
splits' inputs.

**Correctness for GPU runs.** Byte-identical output text and routing trace
against stock llama.cpp with the same `-ngl` and the experts on the CPU
(`-ot exps=CPU --no-repack`), which is the computation the engine does.
Holds for: Granite (`GPU=1 scripts/test-engine.sh`: pool 64 MiB with 1 / 4
I/O threads, 1 GiB, no overlap, `-ub 1`, `-ngl 12` of 24, with and without
op offload) and the 26B (`-ngl 99` 2 / 4 GB with and without overlap and op
offload, `-ngl 16` with `--no-op-offload`). One exception: partial `-ngl`
**with** Metal's op offload on the 26B. There the engine's graph order (shared
expert between kick and join) makes the scheduler put the shared expert's
input RMS norm of CPU layers on the CPU instead of the GPU; the trace then
differs from stock by the float noise above (96.97 % same set, text
identical). OpenCL has no op offload (`offload_op = NULL`), so this case does
not exist on the phone. Stock GPU with the experts on the GPU is not a
reference: it differs from stock with CPU experts as much as from stock CPU.

**Where the time goes (Metal, M4 Pro, 26B, 4 GB pool, decode).** From
`GGML_SCHED_DEBUG=1` (decode graph of a 3-token run) and timing differences:

| | splits per token | copied between backends per token | decode tok/s |
| --- | --- | --- | --- |
| stock `-ot exps=CPU` | 62 (one CPU island per layer) | 3.1 MB | 37.7 |
| M4 engine (before) | 122 | 4.18 GB (whole pool, every layer) | 8.0 |
| M5 engine, overlap (default) | 122 | 3.1 MB | 21.4 |
| M5 engine, `--moe-flash-no-overlap` | 62 | 3.1 MB | 18.5 |

The per-layer hops after the fix: top-k ids and router weights GPU -> CPU
(64 B each), `ffn_norm_2` GPU -> CPU (11 KB), expert outputs CPU -> GPU (88
KB, 8 experts x 2816 floats; the weighted sum stays on the GPU). With overlap
there are two CPU islands per layer (kick; join + expert matmuls) with the
shared expert as a GPU split between them, so the reads run while the GPU
computes it; without overlap kick, join and the matmuls are one island.
Before the fix, 83 ms of the 125 ms per token was copying the pool (4.18 GB
at ~50 GB/s). After it, of ~47 ms per token: ~26 ms is what stock with CPU
experts needs (core on the GPU ~13 ms, fully in RAM 74 tok/s; experts on
the CPU ~9 ms; split syncs the rest), join wait ~11-14 ms (1.4-1.8 s per
run), the remainder the engine's kick and the I/O threads' copies competing
for memory bandwidth (CPU-only M4 has the same ~8 ms overhead vs stock).

**Results (Mac, M4 Pro, 8 threads, prose-turn, 128 tokens, LFU, direct,
4 I/O threads; 2 runs each, the page cache state drifts between runs).**

| | decode 2 GB | decode 4 GB | prompt 2 GB | prompt 4 GB |
| --- | --- | --- | --- | --- |
| CPU-only (M4 engine, `build/host-cpu`) | 19.5-25.0 | 30.2-31.5 | 40-55 | 46-55 |
| Metal + pool before (pool copied to the GPU) | 10.3-11.0 | 8.0-8.1 | 52-62 | 50-55 |
| Metal + pool after, op offload on | 16.5-17.9 | 21.4-21.8 | 36-40 | 35-39 |
| Metal + pool after, `--no-op-offload` | 16.5-16.8 | 20.5-21.4 | 57-59 | 54-59 |
| Metal + pool after, no overlap, `--no-op-offload` | 13.3-16.0 | 18.5 | 49-56 | 46-52 |
| stock Metal, fully in RAM | 74.2 | | 283 | |
| stock Metal `-ot exps=CPU` (no pool) | 37.7 | | 33 (35 with `--no-op-offload`, 93 at 64 tokens) | |

On the Mac the GPU core does not pay: even stock loses ~28% going from
CPU-only (52 tok/s) to GPU core + CPU experts (37.7), because the M4 Pro's
CPU is fast and every split costs a GPU sync; the engine inherits that. The
fix itself is a 2.7x decode gain over M4-on-Metal, and it is what makes the
OpenCL build run at all. Whether the GPU core pays off is a phone question:
there the CPU is compute-bound above a 4 GB pool (8.0-8.2 tok/s), the
Adreno is faster than the CPU on the core (E4B 13.9 vs 11.3 tok/s), but each
of the 122 hops costs a `clFinish` plus a blocking read or write.
`bench/configs/26b-flash-gpu.json` measures `-ngl 99` and `-ngl 15` at 2 and
4 GB, no overlap at 4 GB, and `-ngl 0` with the same binary as the control.

Op offload (Metal only): for prompt ubatches the scheduler copies CPU weights
to the GPU when the batch is >= 32 rows, i.e. each layer's whole staging
copy (408 MB) per ubatch, which is why prompt speed drops with it on. Use
`--no-op-offload` on the Mac; OpenCL never does this.

**Choosing layers.** `-ngl N` already does it: the first `n_layer - N`
layers run fully on the CPU (expert matmuls from the pool, like CPU-only),
the rest have their core on the GPU. Tested for byte-identity at `-ngl 12`
(Granite) and `-ngl 16` (26B). No new flag needed.

**Pool on the GPU (upstream `llama_moe_cache`), not built.** It keeps device
"banks" of expert slots and a slot map in host memory; the scheduler's copy
callback (`llama_moe_cache::copy`, `llama-moe-cache.cpp:870-965`) fires when
the slot map is copied to the device, reads the selected ids back
(synchronously), plans fills and uploads missing experts with
`ggml_backend_tensor_set_async` from the host expert tensors, and the matmul
runs on the device with slot ids. For Adreno this is not a realistic next
step yet: (1) the OpenCL Q4_0 `set_tensor` only accepts whole tensors
(`offset == 0 && size == nbytes`, it converts to the SOA layout the Adreno
kernels use), so per-slot uploads need a backend change; (2) a flash miss
would be read into host memory and then copied again into the GPU buffer
(the phone has no zero-copy path in ggml-opencl), adding ~3.3 MB of memcpy
per miss; (3) the GPU buffer comes out of the same 15.5 GB of RAM, so a GPU
pool competes with the CPU pool rather than adding to it. It becomes
interesting only if the phone shows the CPU expert matmuls, not the hops,
as the bottleneck after M5.

**OpenCL risks (not testable on the Mac).** Compiles and links
(`scripts/build-android.sh opencl`). Things that may differ on Adreno:
ops of the Gemma 4 core that OpenCL rejects fall back to the CPU and add
splits (candidates: `FLASH_ATTN_EXT` for Gemma 4's head sizes, `ARGSORT`
needs `n_expert <= max work-group size`, `SUM_ROWS` needs contiguous input);
check with `GGML_SCHED_DEBUG=1` (one run, count splits per token: expected
122, or 62 with `--moe-flash-no-overlap`). Each hop is a `clFinish` and a
blocking `clEnqueueRead/WriteBuffer`; at ~0.1-0.3 ms each, 122 hops would be
12-36 ms per token. GPU buffers are separate allocations from the same RAM
(core weights ~1.5 GB plus the compute buffer), which lowers the pool size
that fits. Stock 26B with partial offload on OpenCL is not yet known to work
on the phone.

Open questions: phone numbers for the config above; whether overlap or one
island wins on Adreno; whether `-ngl 15` (CPU and GPU both busy on the core)
beats `-ngl 99`; the split count on OpenCL.

## M6: can the GPU core win on the phone?

Measured before M6 (phone, 26B, 4 GB pool, decode tok/s): CPU-only 7.8; core on the Adreno + experts
on the CPU 6.1 (`--moe-flash-no-overlap` 6.6); `-ngl 15` 7.0. More GPU is slower.

**Where the bytes are.** Per decode token the 26B reads ~2.38 GB of weights: attention 625 MB,
output head 606 MB (tied to the token embedding, 262k x 2816 Q4_0, read in full every token),
shared experts 301 MB, routers 44 MB, routed experts 803 MB (8 of 128 per layer). The core is
two thirds of the traffic. With the GPU ~1.2x the CPU when nothing hops (E4B 13.9 vs 11.3) and
time proportional to bytes, putting the core on the GPU with free hops saves at most ~14 ms of
~128 ms per token (7.8 -> ~8.8 tok/s). Every hop has to be paid out of that. The M5 runs fit a
hop cost of ~0.4 ms (164 ms at 122 splits, 151 ms at 62), which eats it several times over.

**What a hop is (OpenCL, as built).** The OpenCL backend has no async copies and no events
(`set/get_tensor_async`, `cpy_tensor_async`, `event_record/wait` are NULL), its buffers are not host
buffers, so the scheduler takes the slow path in `ggml_backend_sched_copy_input` for every input
of every split: `synchronize(input backend)` (barrier + `clWaitForEvents`), `synchronize(split
backend)`, then a blocking `clEnqueueRead/WriteBuffer`. Per MoE layer in the M5 layout that was
3 copies to the CPU (top-k ids, router weights, `ffn_norm_2`, 64 B / 64 B / 11 KB) and 1 back
(8 expert outputs, 88 KB): 3 MB per token, so the bytes are not the cost; the round trips are.
`graph_compute` also never flushed the queue, so the driver submits a GPU split only at the next
blocking call: CPU and GPU never ran at the same time. (Metal has async copies, events and the
scheduler's input prefetch, so on the Mac the M5 overlap layout already ran the CPU join island
while the GPU computed the shared expert; this is why the Mac cannot show the M6 change.)

**Built.**

1. Hop metrics (`patches/0005`, `GGML_SCHED_FLAG_TIMING`, on whenever the engine has a pool):
   per decode graph (= per token) `sched_splits`, `sched_hops_to_cpu/_dev`, `sched_hop_kib`,
   `sched_wait_to_cpu_ms` (synchronize before a GPU->CPU copy: the GPU's remaining work plus one
   round trip), `sched_copy_to_cpu_ms`, the same `_to_dev`, `sched_cpu_compute_ms` (CPU splits,
   including join waits), `sched_dev_enqueue_ms`, `sched_idle_sync_ms`, and `sched_sync_rt_us`
   (one synchronize of the idle GPU queue per token, i.e. the bare round trip). Prompt graphs
   are left out (any copy > 128 KiB). One phone run now splits a hop into round trip vs copy vs
   GPU compute.
2. Router weights no longer cross: kick needs only the ids (the weights were read for the trace
   only), so without `--moe-trace` it is `map_custom1(ids)`. 30 fewer copies per token, all modes.
3. `--moe-flash-concurrent`: (a) the routed experts' input (`ffn_norm_2`) is put in the graph
   before kick and made an input of kick, so it crosses with the ids in one hop; the join island
   (join, expert matmuls) then has no GPU inputs. (b) `GGML_SCHED_FLAG_CONCURRENT`: a split without
   inputs no longer waits for the previous split of another backend (safe: backends have separate
   compute buffers, async host copies are synchronized right after they are queued, and every
   input copy synchronizes the backend it reads from). (c) `patches/0006` (+2, optional, OpenCL
   only): `clFlush` at the end of `graph_compute`. Together: per layer the GPU computes attention,
   router and `ffn_norm_2`; one hop to the CPU (ids + norm, one real wait); the CPU kicks the
   reads; the shared expert is enqueued on the GPU and the CPU immediately joins and runs the
   expert matmuls while the GPU computes it; one hop back. The shared expert (301 MB/token,
   ~13% of the traffic) leaves the critical path. Splits stay at 122 per token, the waits halve.
4. `bench/configs/26b-flash-gpu2.json` and `-ngl 1` (see option 3).

Correctness: `scripts/test-engine.sh` and `GPU=1` pass with the new `concurrent` / `gpu-conc`
runs; 26B Metal `-ngl 99` 2 GB: text and routing trace byte-identical between M5 overlap and
`--moe-flash-concurrent` (64 tokens).

**Options ruled out.**

- *Expert pool in GPU memory (zero hops).* Not zero: the host must know the routing to read
  experts from flash, so every layer still needs one GPU->CPU readback of the ids and a write of
  the slot ids (upstream `llama_moe_cache::copy` does the same synchronous read). The best case is
  the no-overlap layout with the expert matmuls on the Adreno instead of the CPU (~1.2x on 34% of
  the bytes, ~5 ms/token) minus an extra 3.3 MB copy per miss. OpenCL does accept `MUL_MAT_ID` on
  contiguous Q4_0 (`kernel_mul_mv_id_q4_0_f32_8x_flat`), but Q4_0 uploads convert the whole tensor
  to the SOA layout (`set_tensor` only for whole tensors; views of an SOA tensor are skipped), so
  per-slot fills need a backend change; upstream's MoE cache does not support OpenCL. GPU memory
  is not reclaimable by the low-memory killer (the stock `-ngl 8` run with 3.4 GB of experts on
  the GPU panicked the kernel), so a GPU pool would have to replace, not add to, the CPU pool,
  with a hard cap. Not built: the gain is bounded by ~5 ms/token and the risk is a reboot.
- *Zero-copy hops.* Adreno shares RAM, and Qualcomm's documented zero-copy path is
  `CL_MEM_ALLOC_HOST_PTR` + map/unmap (`cl_qcom_ext_host_ptr`, `cl_qcom_ion_host_ptr` also need
  map/unmap as the sync point; no `cl_qcom_dmabuf`/`ahardwarebuffer` spec is in the Khronos
  registry; `CL_MEM_USE_HOST_PTR` is not zero-copy on Adreno per the comment in
  `ggml-opencl.cpp`). At 11-88 KB per copy the copy itself is not the cost; the synchronisation
  is, and map/unmap is still a synchronisation. Wait for `sched_copy_*` vs `sched_wait_*` from the
  phone before touching this.
  Sources: https://registry.khronos.org/OpenCL/extensions/qcom/cl_qcom_ext_host_ptr.txt,
  .../cl_qcom_ion_host_ptr.txt, .../cl_qcom_ext_host_ptr_iocoherent.txt,
  https://registry.khronos.org/OpenCL/extensions/qcom/cl_qcom_perf_hint.html (HIGH is the default),
  https://github.com/ggml-org/llama.cpp/pull/29887 and docs/moe-cache.md (MoE cache). No published
  Adreno numbers for `clFinish` / small blocking reads were found; hence the metric.
- *macOS OpenCL for functional tests.* Not possible: ggml-opencl requires OpenCL C 2.0
  (`ggml-opencl.cpp:9869`) and only Adreno or Intel GPUs (`:5464`); macOS has OpenCL 1.2 on Apple GPUs.

**Option 3 (coarser split).** With the experts on the CPU every GPU layer costs 2-4 hops, so
`-ngl N` for any N in 2..30 only scales the M5 result (measured: each GPU layer +0.5 to +1.2 ms).
The one layout with a fixed, tiny hop count is `-ngl 1`: in llama.cpp the output layer is
"layer n_layer", so `-ngl 1` offloads only the output head (606 MB/token, the largest single
matmul) and nothing else: 1 copy to the GPU (11 KB) and the logits back, checked on the Mac
(`sched_splits` ~5 per graph instead of 122). Upper bound ~5 ms/token at 1.2x.

**Option 4 (idle waits).** No GPU work can start before the CPU island ends (data dependency),
except the shared expert, which `--moe-flash-concurrent` now overlaps. The other waste: ggml's CPU
threadpool polls (`--poll` default 50 = 50 x 128k spin rounds) after each CPU split, so during
every GPU segment 5 CPU workers spin while 4 I/O threads also want cores (10 threads, 8 cores);
on a phone that is power and thermal budget taken from the GPU. `--poll 0` is in the phone config.

**Mac numbers.** Not usable for timing during M6: another agent ran 26B quality jobs on the same
machine, so decode fell to 3-5 tok/s in every mode (cold page cache, CPU contention), and on Metal
the M5 overlap layout is already concurrent. Metric sanity on Metal (26B, `-ngl 99`): 122 splits,
60 copies to the CPU (90 with `--moe-trace`), 31 to the GPU, 2.9 MB per token,
`sched_sync_rt_us` 0.1-0.2, copies 0.06 ms per token in total.

**Phone runs** (`bench/configs/26b-flash-gpu2.json`, all 4 GB, 2 repeats): M5 overlap with
metrics, `--moe-flash-concurrent`, no-overlap, `-ngl 1` (head only), `-ngl 0` control, concurrent
+ `--poll 0`, `-ngl 15` concurrent. Decision rule: if `sched_sync_rt_us` x hops is most of the gap
to CPU-only, the GPU core cannot win with ggml's per-split synchronisation and the remaining
lever is fewer splits; if `sched_wait_to_cpu_ms` is large with a small round trip, the Adreno is
simply slow on this core and the result is negative.

## Staging ring (2026-12-20)

**Problem.** The staging copy above holds a whole layer's experts, 128 x
3,345,408 bytes = 428 MB on the 26B, for the life of the engine (it is
allocated whenever the pool is smaller than all experts, i.e. at every pool
size a phone can have). With a 1 GB pool on an 8 GB phone it is about 13% of
the app's memory.

**How many experts a prompt ubatch uses.** Routing trace of a 5,444-token
prompt (`--moe-trace`, 26B, k = 8, 512-row ubatches): 110 of 128 experts per
layer on average (min 91, p90 119, max 123). Staging only the experts picked
would save about 14%, not more. Regrouping the same rows into smaller
ubatches gives the trade of the `-ub` lever:

| ubatch rows | distinct experts per layer (mean / p90) | expert reads per 1,000 prompt tokens per layer (empty pool) | vs 512 |
| --- | --- | --- | --- |
| 512 | 110.4 / 119 | 216 | 1.0x |
| 256 | 102.4 / 113 | 400 | 1.9x |
| 128 | 91.3 / 103 | 713 | 3.3x |
| 64 | 77.9 / 90 | 1,217 | 5.6x |
| 16 | 47.0 / 56 | 2,938 | 13.6x |

A smaller ubatch would need a staging buffer only 20-30% smaller and reads 2
to 14 times more bytes from flash per prompt token (and changes the output:
the ubatch size changes the numerics). Not used.

**What the ring does.** The matmul does not need the experts in one block:
it computes one expert after another, and each output row comes from one
expert. So the engine now hands the matmul a pointer per expert
(`ggml_mul_mat_id_gate.src0`, patch `0023`) and keeps only `n` slots per
expert tensor (`MOE_FLASH_STAGE_RING=n`, default 16; 0 = the old copy):

- Kick (`stage_ring()`) lists the ubatch's experts in ascending order. An
  expert already in the pool is read there in place (no copy). The others
  ("misses" q = 0, 1, 2, ...) go to ring slot `q % n`; the reads of the first
  `n` misses of each tensor are queued at once.
- The matmul takes the experts in ascending order on every thread (the gate's
  `ready` returns true). Each compute thread calls `enter(id)` when it starts
  an expert, which means it is done with the one before. When the last thread
  has left expert q, its slot is free and that thread queues the read of miss
  `q + n` into it (`ring_issue()`). `enter` then waits until the expert it is
  about to use has landed (per-miss counter, as hits first: spin 50 us, then
  sleep on the I/O threads' condition variable).
- The join does not wait: the matmuls wait per expert. Reads now overlap the
  matmuls of the same layer (before, the join waited for all of them).

The stage tensors stay in the graph (the matmul needs `as` with 128
matrices), but their buffer is only reserved address space (`mmap`
`PROT_NONE`, never touched): anything that would read them past the ring
crashes instead of computing on stale bytes.

**Why the output is identical.** Each output row is still computed by the
same kernel call (`vec_dot` per row) on the same weight bytes and the same
quantized input; only the address the weights are read from changes. The
order in which experts are computed never mattered (rows of different experts
are independent). The scale (`stage_scale`, `[n_expert]`, real ids) is
unchanged.

**Where it is off** (whole-layer copy instead): repacked experts
(`MOE_FLASH_REPACK=1`, files from `tools/moe-repack`: the repacked kernel
takes its own order), expert types the tiled kernel takes (K-quants, IQ),
`--moe-flash-concurrent`, and op offload with a GPU backend (the scheduler
may copy host weights to the GPU, `--no-op-offload` turns that off). The
default Q4_0 file with the plain pool, as the service runs it, uses the ring.

**Memory.** 16 slots x (2,230,272 + 1,115,136) bytes = 53.5 MB, against 428
MB: 375 MB less at every pool size (8 slots: 26.8 MB, 401 MB less). The
saving is in the peak as well as in steady state: the copy was allocated
lazily, so its pages became resident at the first prompt and stayed.

**Prompt cost, counted.** Bytes read from flash: the same (each staged expert
not in the pool is read once per ubatch and layer, as before). Copies from the
pool: none (before: every staged expert in the pool was copied, up to
`n_slot` per layer, e.g. 42 x 3.3 MB x 30 layers = 4.2 GB per ubatch at a 4
GB pool). Graph: no extra ops. New: one atomic add per thread and expert, and
waits when a read is late; the reads of the down tensors beyond the first 16
are only queued while the down matmul runs.

**Correctness.** `tests/test-remap.cpp`: the staged steps through rings of 1
and 2 slots (every slot reused within a step), 4 KiB read chunks, LRU / LFU,
1 / 4 I/O threads: byte-identical to the full-tensor reference. A ring that
queues every read at once (slots overwritten before the matmul is done with
them) fails it in every staged step. `scripts/test-engine.sh` `ring-*` and
`hs-ring*` rows (Granite: default 16, 1, 3 with one I/O thread, 2 with hits
first and with join help, the copy; the session tool with decode between
chunks, where staged experts are read from the pool in place; with the core
on Metal, the ring off under op offload and on with `--no-op-offload`).

26B on the Mac (same binary, 2 GB pool, `--no-repack`), copy vs ring 16 vs
ring 4, a 5,444-token prompt (11 staged ubatches) and a 42-token one, 16
generated tokens: text, routing trace (ids and fp32 router weights of every
prompt row in every layer, 13.3 MB) and the top-5 logits of every generated
token byte-identical. Same bytes read from flash (110.67 GB and 11.18 GB).

| peak RSS (Mac, 2 GB pool) | copy | ring 16 | ring 4 |
| --- | --- | --- | --- |
| 5,444-token prompt | 5.033 GB | 4.655 GB (-378 MB) | 4.614 GB (-419 MB) |
| 42-token prompt | 4.927 GB | 4.550 GB (-377 MB) | 4.512 GB (-415 MB) |

The 42-token prompt saves as much as the long one: its staged experts differ
from layer to layer, so most of the copy's pages were touched anyway.

**Open: prompt speed on the phone.** Not measured. The Mac was shared with
other jobs (load average 35-48), so its timings say nothing.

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
