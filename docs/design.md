# Flash-to-RAM expert streaming engine — design

Status: proposed, 2026-12-02. Nothing here is compiled or run yet. Line
numbers refer to llama.cpp commit `111f429`. Model dimensions (`n_embd`,
`n_ff_exp`, fused vs split gate/up, presence of `.scale` tensors, tensor
alignment) are unverified until the 26B file is inspected (milestone M0).

## Shape

Our engine is a small patch to llama.cpp (about 60 lines) plus our own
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
| M2 | `--moe-flash`: lazy experts, mmap fallback, RSS check | patch 10 |
| M3 | Pool, LRU, synchronous pread, slot remap, metrics, both tests | patch 20, own 300 |
| M4 | I/O thread pool, direct I/O, kick/join, router reorder | patch 15, own 200 |
| M5 | Policies: LFU, pinned, protect-current | own 150 |
| M6 | Predictor interface and first predictor | own 150 |
| M7 | Android CPU, then OpenCL core | scripts |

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
   buffers, so the pool and lazy experts would use the generic path. Needs
   an A/B before M3; may require making the pool repack-compatible.
4. Cold-token cost: 240 experts at about 3 MB is roughly 0.7 GB.
5. Whether Android's zram tries to compress the pool.
