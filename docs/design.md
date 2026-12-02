# Flash-to-RAM expert streaming engine — design

Status: proposed, 2026-12-02. Nothing here is compiled or run yet. Line
numbers refer to llama.cpp commit `111f429`. Model dimensions (`n_embd`,
`n_ff_exp`, fused vs split gate/up, presence of `.scale` tensors, tensor
alignment) are unverified until the 26B file is inspected (milestone M0).

## Shape

Our engine is a small patch to llama.cpp (about 60 lines) plus our own
files under `src/moe-flash/`. ggml keeps doing the maths.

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
and LoRA deltas already use real ids.

## Slot pool and cache

- One pool per layer, slot index shared across that layer's expert
  matrices. `--moe-flash-mib N` sets the budget;
  `n_slots = budget / (n_layers * expert_bytes)`, minimum 8.
- State per layer: `slot_of[expert]`, `expert_of[slot]`, slot state
  (free / loading / ready), and the token at which it was last pinned.
- Policy is swappable with `--moe-flash-policy lru|lfu|pinned`:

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
fully in RAM. Fixed binary records: token, layer, row, 8 expert ids, 8
router weights. This comes first because routing analysis on the Mac needs
it.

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
| M1 | `--moe-trace`: engine skeleton, identity op, reader script | patch 30, own 150 |
| M2 | `--moe-flash`: lazy experts, mmap fallback, RSS check | patch 10 |
| M3 | Pool, LRU, synchronous pread, slot remap, metrics, both tests | patch 20, own 300 |
| M4 | I/O thread pool, direct I/O, kick/join, router reorder | patch 15, own 200 |
| M5 | Policies: LFU, pinned, protect-current | own 150 |
| M6 | Predictor interface and first predictor | own 150 |
| M7 | Android CPU, then OpenCL core | scripts |

## Unknowns to settle in M0

1. Real dimensions, scales, fused vs split in the 26B file.
2. Whether `O_DIRECT` works on the phone's `/data/local/tmp`.
3. Kernel speed: the ARM-optimised Q4_0 path only applies to "repacked"
   buffers, so the pool and lazy experts would use the generic path. Needs
   an A/B before M3; may require making the pool repack-compatible.
4. Cold-token cost: 240 experts at about 3 MB is roughly 0.7 GB.
5. Whether Android's zram tries to compress the pool.
