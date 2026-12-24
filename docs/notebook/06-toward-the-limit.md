# 06 — Toward the hardware limit: output head, lookahead prefetch, pool size, experts per token

Branch `expert-kernel`, 2026-12-05. Follows note 05 (expert kernel, converted expert file). Owner's request:
push decode efficiency as close to the hardware limit as it goes.

## The floor

- A decoded token multiplies about 2.38 GB of weights at k = 8 experts (1.99 GB at k = 6, with the two-stage
  head below). Six threads read 45-48 GB/s (`tools/membw`, note 05). Floor for the matmuls alone:
  **~51 ms (k = 8), ~42 ms (k = 6)** per token.
- Flash: random 3 MB `O_DIRECT` reads reach ~3.9 GB/s with 4+ threads (`results/flash-bench/phone-2026-12-02.csv`),
  ~1.6-1.8 ms each at 1-2 threads. Misses at a 4 GB pool: ~18 experts per token at k = 6 (~60 MB): 15 ms if the
  reads do not overlap compute, ~0 if they all do.
- Start of this note (note 05 end): k = 8, 4 GB pool, converted expert file: 95.6 ms per token (10.36 tok/s).

## Method

All phone numbers through `bench/run.py` (configs `bench/configs/expk-l*.json`, results `results/expk-l*`),
CPU only, 6 threads, `--moe-flash-policy lfu --moe-flash-direct --moe-flash-io-threads 4`, the converted
(keyed) expert file, prose prompt, 128 tokens, cool (skin <= 38 C at start, big cores capped at 2515 MHz
as in note 05), n = 3 unless stated. Breakdown: `GGML_OP_PROFILE=1` + `tools/opprof/summarize.py`.
Mac checks: 26B on the Mac CPU build, one 26B process at a time.

## 1. Pool size and experts per token (l1)

| k | pool | decode tok/s | read wait ms/token | total ms/token | hit rate | RSS |
|---|---|---|---|---|---|---|
| 8 | 4 GB | 10.36 | 27.4 | 95.6 | 0.900 | 7.06 GB |
| 8 | 6 GB | 10.73 (n = 1) | 21.4 | 92.1 | 0.937 | 9.04 GB |
| 8 | 8 GB | - (3 of 3 killed by the low-memory watchdog) | | | | 9.28 GB |
| 6 | 4 GB | 11.65 | 22.6 | 85.1 | 0.900 | 7.06 GB |
| 6 | 6 GB | 12.11 | 19.4 | 81.6 | 0.928 | 8.83 GB |
| 6 | 8 GB | 12.00 | 19.8 | 82.4 | 0.930 | 9.16 GB |

k = 6 had no measurable quality loss on the 290 items (note 02). Doubling the pool cuts misses by a third
but read wait by only 3 ms: the wait does not scale with the bytes.

## 2. Read chunk size (l2, cut short)

2 MiB vs 512 KiB chunks, 4 I/O threads: 11.61 vs 11.59 tok/s, read p50 2.15 vs 2.02 ms. The rest of the
sweep (8 I/O threads, 128-1024 KiB) was lost to an adb disconnect and not rerun.

## 3. Lookahead prefetch (l3, l4)

Question left open in note 01: can a layer's experts be known early enough to read them before its router runs?

- Offline (`tools/route-ahead`, Mac, 600 tokens of chat text): layer L+1's router applied to layer L's router
  input predicts 59% of L+1's cache misses with its top-8 (k = 8); applied to layer L's output, 78%.
  With the prefetched experts entering the cache (LRU, 42 slots), blocking misses per token at k = 6:
  19.2 -> 9.6 (top-6, early) or 5.6 (top-6, late), at 1.7x the reads.
- Built: `MOE_FLASH_LOOKAHEAD=m` (engine + patch `0009`). The Gemma 4 graph computes the next layer's router
  on this layer's router input (one extra `ffn_gate_inp` matmul per layer, +1.3 ms per token);
  the kick of layer L queues the m best-scored non-resident experts of L+1 as low-priority reads (served
  only when no read of the current layer waits, newest first); L+1's join waits only for the early reads
  of experts it then uses. Text byte-identical on the 26B (Mac) for m = 4, 6, 9.
- Phone, k = 6, 4 GB:

| m | I/O threads | decode tok/s | hit rate | bytes read |
|---|---|---|---|---|
| 0 | 4 | 11.66 | 0.900 | 1.00x |
| 3 | 4 | 11.85 | 0.931 | 1.10x |
| 4 | 4 | 11.87 | 0.939 | 1.15x |
| 6 | 4 | 11.83 | 0.954 | 1.29x |
| 6 | 8 | 11.93 | 0.954 | 1.29x |
| 9 | 8 | 11.37 | 0.965 | 1.67x |

  Read wait 21.5 -> 14.4 ms per token (m = 6, 8 threads), but every matmul gets slower while early reads run
  (+5.3 ms in total): net +2%.
- I/O threads pinned to the two 2.0 GHz cores (`MOE_FLASH_IO_CPUS`, new) with or without compute masked to
  the six fast cores (l4): never better; masking compute is worse (11.27; with m = 6: 9.71, 7.83-11.21).
- With the larger pool and the two-stage head (section 5) m = 4 is worth +3% (13.34 vs 12.88 at 5 GB).

## 4. Two-stage output head (l5)

The head is Gemma 4's tied token embedding: 262,144 x 2,816 in Q6_K, 606 MB read every token (17 ms).

- Offline (`tools/head-screen`, Mac, 300 hidden states of chat text): rank of the exact top-1 / worst of the
  exact top-40 in a cheaper copy's ranking:

| screen | size | top-1 worst rank | all top-40 inside 4,096 |
|---|---|---|---|
| 1 bit per weight | 92 MB | 163,831 | 38.7% |
| 2 bit | 184 MB | 26,385 | 81.0% |
| Q4_0 | 396 MB | 8 | 100% |
| first quarter of the dimensions | 151 MB | 11,498 | 1.7% |

- Built: `MOE_FLASH_HEAD_SCREEN=n` (`engine/moe-flash/moe-flash-head.*`, hook in patch `0009`). At load the
  head is requantized to Q4_0 (repacked like the core; 140 ms Mac, 450 ms phone). Per token: Q4_0 matmul over
  all tokens, then per thread its best n / threads are rescored from the plain Q6_K rows with the same
  `vec_dot` and quantized activation as ggml's matmul, so their logits are bit-identical to stock; all other
  tokens keep the Q4_0 logit. `MOE_FLASH_HEAD_CHECK=1` also scores every token exactly and counts rows whose
  exact best token was not a candidate.
- Exactness: 0 misses in 774 checks on the phone and 126,138 on the Mac (290-item set); all 290 replies
  byte-identical with and without it; 26B text identical on the Mac.
- Phone, k = 6, 4 GB: **11.54 -> 12.58 tok/s** (4,096 candidates), 12.76 (1,024). Head 17.2 ms -> screen 8.0
  + rescore 1.1 (4,096) or 0.7 (1,024).
- The +0.58 GB RSS of the dotprod build (open since note 05) was the tied head held twice: a plain copy as the
  embedding and a repacked Q6_K copy as the output. `-ot token_embd\.weight=CPU` cannot undo it, because an
  override to CPU picks the repack buffer again. With the head screen the output is never multiplied whole,
  so the loader now keeps it as the same tensor as the embedding (patch `0010`): repacked buffer 1460 -> 882
  MiB (Mac), phone RSS 7.06 -> 6.88 GB at a 4 GB pool even with the 396 MB screen.

## 5. Combined sweep (l6), head screen on, no duplicate head

| k | pool | lookahead | decode tok/s | hit rate | RSS |
|---|---|---|---|---|---|
| 6 | 4 GB | 0 | 12.94 | 0.900 | 6.88 GB |
| 6 | 4 GB | 4 | 12.99 | 0.939 | 6.88 GB |
| 6 | 5 GB | 0 | 12.88 | 0.920 | 7.91 GB |
| 6 | 5 GB | 4 | 13.34 | 0.953 | 7.92 GB |
| 6 | 6 GB | 0 | 13.21 | 0.927 | 8.65 GB |
| 6 | 6 GB | 4 | 13.53 | 0.960 | 8.72 GB |
| 8 | 4 GB | 0 | 11.09 | 0.900 | 6.88 GB |
| 8 | 5 GB | 0 | 11.90 | 0.927 | 7.93 GB |
| 8 | 6 GB | 0 | 12.11 (1 of 3 killed, low memory) | 0.937 | 8.94 GB |

## 6. Final numbers (l7)

Three prompts, n = 5 each, cool start (skin 37.7-38.1 C), binaries in `opencl-a86c`, head screen 4,096
candidates; decode tok/s, median (min-max). Results `results/expk-l7-final-cool-20261205-220900`.

| config | prose | code | JSON | prompt tok/s (prose) | RSS |
|---|---|---|---|---|---|
| note 05 end: k = 8, 4 GB, no head screen | 10.26 | 8.91 | 9.18 | 18.2 | 7.06 GB |
| A: k = 8, 4 GB | 11.09 (11.03-11.13) | 9.44 (9.38-9.46) | 9.79 (9.78-9.82) | 17.8 | 6.88 GB |
| B: k = 6, 4 GB | 12.68 (12.67-12.69) | 10.51 (10.25-10.54) | 11.68 (11.62-11.68) | 20.6 | 6.88 GB |
| C: k = 6, 5 GB, lookahead 4 | **13.45** (13.42-13.46) | **11.75** (11.71-11.78) | **12.48** (12.45-12.52) | 20.4 | 7.93 GB |

Same-k gain over note 05 (A vs note 05): +8% / +6% / +7%. Spread across repeats under 1% except B code (3%).

Hot: config B, prose, 40 back-to-back runs, no cooldown (`results/expk-l7-final-hot-20261205-231117`):

| repeat | decode tok/s | skin max C | big-core median MHz (p7 / p5 / p2) |
|---|---|---|---|
| 1 | 12.71 | 37.7 | 3168 / 2803 / 3014 |
| 10 | 11.04 | 45.7 | 1920 / 1824 / 2074 |
| 20 | 10.45 | 49.5 | 1920 / 1632 / 1920 |
| 30 | 10.12 | 51.3 | 1853 / 1517 / 1920 |
| 40 | 9.93 | 52.3 | 1670 / 1402 / 1824 |

Repeats 31-40: 10.03 median (9.93-10.20), still drifting down about 0.1 per 10 runs. Note 05's hot number
(k = 8, no head screen, repeats 31-40 at 51-54 C): 8.00. The harness flagged one run (27) as throttled.

## Where the time goes now (k = 6, 4 GB, head screen, 1,024 candidates)

| slice | ms/token | bandwidth floor |
|---|---|---|
| read wait (kick + join) | 21.5 | 0-15 |
| attention | 17.1 | 13.3 |
| routed experts | 14.8 | 12.8 |
| shared expert | 8.9 | 6.4 |
| head screen + rescore + tanh | 9.8 | 8.8 |
| other | 5.2 | |
| total | 77.3 | 42-58 |

### Read wait, taken apart (l9)

Engine timers on thread 0 for decode only (`decode_kick_*`, `decode_join_hit_*`, `decode_join_miss_*`) and
read-path counters (`read_bounce_*`, `read_direct_bytes`). Phone, k = 6, 4 GB, head screen 1,024, no
lookahead, prose, n = 3, `results/expk-l9-join-timers-20261206-131813` (12.61 tok/s, text as l8):

| part | ms/token |
|---|---|
| kick: policy, slot choice, queueing, waking the I/O threads (30 per token) | 0.68 |
| join of a layer with no miss (19 per token) | 0.01 |
| join of a layer with a miss (11 per token, 5.5 MB each) | 21.1 |
| rest of the opprof kick + join time (barrier, wake-up) | 0.8 |
| opprof kick + join | 22.6 |

Fit of the wait per decode join against the bytes it waited for: **a = 0.20-0.25 ms + bytes at 3.23-3.28
GB/s** (Mac: 0.21 ms + 3.69 GB/s). The device reaches 3.9 GB/s with 4+ readers, so the join is a flash
transfer at 84% of the device's rate. 60 MB per token at 3.9 GB/s with nothing overlapped: 15.4 ms.

An earlier version of the fit (commit `f23e8ef`) counted the prompt's 5.8 GB of staged reads in the first
decode join, which gave 9.7 MB per join and "a fixed ~1.9 ms per join, no slope". That was wrong.

99.6% of the bytes go through the 4096-aligned bounce buffer and a copy (5.25 GB/s on the phone, 2.6 s of
I/O-thread time per run): an expert is 2,230,272 + 1,115,136 bytes, not a multiple of 4096, so neither
file offset nor slot address can be aligned for every expert. Reading straight into the slot would need
slots tied to experts by offset mod 4096 (4 classes of ~10 slots), which costs hit rate; not tried. 8 I/O
threads, which keep 4+ reads at the device while others copy, did not help (note 05; section 3 here), so
the copy is not what limits the join.

## 7. Compute threads serve reads during the join (l8)

`MOE_FLASH_JOIN_HELP=1`: the join op runs on all compute threads; each one takes queued reads (its own
bounce buffer) until the queue is empty, then thread 0 waits for the I/O threads' reads in flight.
Phone, k = 6, 4 GB, head screen 4,096, no lookahead, n = 3, `results/expk-l8-join-help-20261206-130547`:

| | prose tok/s | code tok/s | thread-0 wait per join | kick + join ms/token (opprof, prose) |
|---|---|---|---|---|
| off | 12.69 (12.59-12.73) | 10.18 (9.73-10.21) | 1.89-2.00 ms | 22.64 |
| on | 12.61 (12.59-12.62) | 10.36 (10.32-10.43) | 1.11-1.26 ms | 22.47 |

Text identical (md5 of stdout). Thread 0's wait falls by 40%, but the threads that were spinning now spend
the same time in `pread`: kick + join per token does not move. More threads issuing reads do not make the
device faster; the join is a transfer at ~3.3 GB/s (l9 below). Mac: 30.87 -> 31.51 tok/s, join wait 3014 -> 1163 ms per
run. Kept as an option, off by default. The harness flagged all 6 `on` runs and 2 of the 6 `off`
runs as throttled (clock below cap in a sample); the decode spread stays under 1% except `off` code.

## 8. Prefault the pool (l11)

The pool is allocated at load but its pages are first touched when a read lands in a slot, during decode:
the copy out of the bounce buffer took the page faults. `MOE_FLASH_PREFAULT` clears the pool buffers at load
(4 GB: 0.85 s on the phone, 0.45 s on the Mac), now on by default (`=0` turns it off). Suggested by the
orchestrator's review of notes 05/06. Phone, k = 6, 4 GB, head screen 1,024, no lookahead, prose, n = 3,
`results/expk-l11-prefault-20261206-133528`:

| prefault | decode tok/s | kick + join ms/token | join fit | bounce copy, I/O-thread s per run |
|---|---|---|---|---|
| off | 12.55 (11.94-12.58) | 22.5-24.1 | 0.24-0.40 ms + 3.15-3.37 GB/s | 2.57-2.61 |
| on | **13.08** (13.06-13.08) | 20.4-20.6 | 0.31-0.36 ms + 3.89-4.00 GB/s | 1.09-1.12 |

Text identical, peak RSS unchanged (6.88 GB: the pool is full by the end of a 128-token run either way). The
join now moves bytes at the device's 3.9 GB/s. A long-running process (the Android service) would have
paid the faults only once per slot; the gain there is in the first minutes.

## 9. Why early reads slow the matmuls (l10)

With lookahead m = 6 (section 3) every matmul got slower, +5.3 ms per token in all. To find out why,
`MOE_FLASH_LOADGEN=MODE:MB` makes the I/O threads do background work during decode that the model never
uses, as low-priority jobs like the early reads: 77 MB per token (what m = 6 read), 2 MiB pieces, 4 threads.
Phone, k = 6, 4 GB, head screen 1,024, no lookahead, **no prefault** (as in section 3), prose, n = 3,
`results/expk-l10-loadgen-*`; text identical in every run. Matmul = attention + experts + shared + router.

| background work | decode tok/s | matmul ms/token | kick + join ms/token |
|---|---|---|---|
| none | 12.62 | 42.37 | 22.68 |
| A: O_DIRECT read of random file blocks, no copy | 12.08 | 44.48 (+2.1) | 23.43 (+0.8) |
| B: read + copy to a scratch buffer (what early reads do) | 11.77 | 46.34 (+4.0) | 23.76 (+1.1) |
| C: copy only, same bytes | 12.23 | 43.36 (+1.0) | 23.93 (+1.3) |
| D: spin for B's thread time (1,686 us per 2 MiB) | 12.15 | 42.42 (+0.05) | 25.84 (+3.2) |
| D: spin 2,500 us per 2 MiB | 11.72 | 43.82 (+1.5) | 27.45 (+4.8) |

- The I/O threads taking CPU time do not slow the matmuls (D at B's thread time: +0.05 ms). They do delay
  the real reads queued behind them (kick + join +3.2 ms): jobs are not pre-empted.
- B is about A + C: the matmuls lose memory bandwidth to the DMA of the reads (+2.1) and to the copy out of
  the bounce buffer (+1.0, plus the extra in B). 4.0 of the 5.3 ms.
- The UFS interrupt fired 128 times during the A runs, all on CPU 0: interrupts are not the cause.
- What can go: the copy (direct-to-slot reads for early reads). What cannot: the bytes the flash writes into
  RAM while the matmuls read it. An early read costs memory bandwidth whenever it runs during compute.

## 10. Lookahead again, with prefault (l12)

Phone, k = 6, 4 GB, head screen 1,024, prefault on, prose, n = 3, `results/expk-l12-lookahead-prefault-*`;
text identical:

| m | decode tok/s | kick + join | attention | experts (gate_up + down) | router | hit rate |
|---|---|---|---|---|---|---|
| 0 | 13.18 (13.09-13.19) | 20.4 | 17.1 | 14.8 | 1.4 | 0.900 |
| 4 | **13.58** (13.50-13.60) | 15.4 | 17.9 | 15.5 | 2.6 | 0.939 |
| 6 | 13.51 (13.47-13.52) | 14.7 | 18.5 | 15.8 | 2.7 | 0.954 |

Lookahead now gives +3.0% at a 4 GB pool (was +2% without prefault). It removes 5-6 ms of read wait and adds
2.7-3.8 ms elsewhere: the second router matmul (+1.2 ms) and slower matmuls while early reads run (section 9).
m = 4 used 910 of 1,496 early reads (61%), m = 6 1,193 of 2,412 (49%).

## 11. Lookahead v2: cheaper predictor, gated early reads (l14)

Two switches, on top of hits first (note 07):

- `MOE_FLASH_LOOKAHEAD_Q8=1`: the lookahead matmul uses a Q8_0 copy of the next layer's router (built at load,
  30 x 128 x 2,816 bytes = 10.8 MB). Real routing stays F32, so the text cannot change. Patch `0012`: the
  graph asks the engine which router to use. Offline (`tools/route-ahead`, Mac, 600 tokens): the Q8_0 copy
  picks the same experts as F32 99.4% of the time (same top-6 set 96%); Q4_0: 95% / 71%, not used.
- `MOE_FLASH_LOOKAHEAD_MIN_P=p`: an early read only for an expert with predictor softmax probability >= p.
  Offline, k = 6, LRU 42 slots: top-6 with p >= 0.04 leaves 13.87 blocking misses per token (lookahead 4:
  11.92, none: 19.2) with 6.97 early reads per token instead of 14.43, 82% of them used instead of 60%.
  Between p = 0.02 and 0.05 the curve falls off a cliff.

Phone, k = 6, 4 GB, head screen 1,024, prefault, hits first, prose and code, n = 3,
`results/expk-l14-lookahead-v2-20261206-223226`; text identical in every arm:

| arm | prose tok/s | code tok/s | ms/token (prose) | router ms | early reads (used), prose |
|---|---|---|---|---|---|
| no lookahead | 13.59 (13.34-13.87) | 11.29 | 72.5 | 1.37 | - |
| lookahead 4 | 13.48 (13.46-13.54) | 11.60 | 73.0 | 2.69 | 1,496 (61%) |
| lookahead 6, p >= 0.04 | 13.64 (13.54-13.78) | 11.81 | 72.1 | 2.60 | 633 (90%) |
| lookahead 4, Q8_0 router | **14.11** (14.10-14.14) | **11.94** | 69.7 | 1.48 | 1,502 (61%) |
| both | 14.07 (14.03-14.07) | 11.83 | 69.9 | 1.42 | 634 (90%) |

- The Q8_0 router makes lookahead pay with hits first: the second router costs 0.1 ms instead of 1.3.
- The gate alone: +0.16 / +0.21 tok/s over lookahead 4; on top of the Q8_0 router it gives nothing
  (fewer early reads, but the hit rate drops 0.940 -> 0.925).
- With hits first the plain lookahead 4 is no better than none on prose (13.48 vs 13.59).
- The no-lookahead arm ran first and was the only one not flagged as throttled; its prose spread is 4%.

## 12. Where the wait went under hits first (l15)

Counters in the gate (decode only): thread-0 wait per tensor phase, all threads' spin time, waits on slots
filled by early reads, and each blocking miss classed as never predicted / predicted but not issued /
issued and evicted. Phone, hits first, prefault, k = 6, 4 GB, head screen 1,024, arms interleaved for 4
rounds, `results/expk-l15-wait-split-*`; text identical. Per decoded token, medians:

| | lookahead 4 + Q8_0 router, prose | none, prose | lookahead 4 + Q8_0, code | none, code |
|---|---|---|---|---|
| decode tok/s | 13.77-14.01 | 13.41-13.90 | 11.73-11.83 | 11.33-11.58 |
| thread-0 wait, gate_up phase | 11.75 ms (10.3 waits) | 16.19 ms (14.3) | 21.77 ms (19.0) | 28.26 ms (24.7) |
| thread-0 wait, down phase | 0.44 ms | 0.38 ms | 0.92 ms | 0.75 ms |
| all threads spinning, gate_up | 68.9 thread-ms | 95.3 | 127.8 | 166.8 |
| waits on slots of early reads | 2.59 ms (1.4) | - | 4.79 ms (2.7) | - |
| blocking misses | 10.87, all never predicted | 18.05 | 21.18, all never predicted | 33.96 |
| hits whose early read was still running | 3.23 | - | 6.04 | - |

- When a slot is not ready the whole team waits (spin ~6x thread 0's wait): the matmul splits each
  expert's rows over the threads.
- No blocking miss was predicted and then not issued or evicted: the lookahead's limit is recall.
- Down-phase waits are under 1 ms: running gate_up, GLU and down for resident experts before waiting
  (two-phase) cannot win much.
- The first round ran with big-core caps 3,206 / 2,803 MHz, later rounds at 2,515 / 2,611.

## 13. Second-chance lookahead (l16): more misses covered, no less waiting

`MOE_FLASH_LOOKAHEAD_LATE=m2` (patch `0013`): after each layer the graph runs the next layer's router (Q8_0
copy) on the layer's output, and the engine reads its top m2 that are still not resident. Offline
(`tools/route-ahead`, LRU 42, k = 6, misses that no read covered, per token): early 4 11.93; early 4 + late 4
7.78 (22.4 reads ahead, 61% used); late 4 alone 8.88 (15.6, 75%); late 6 alone 5.58; two layers ahead (top 2)
adds nothing (11.90). Misses are spread over all layers (0.1-0.8 per layer per token; layer 1 and the last
three highest), so a per-layer slot split has little to move.

Phone, on hits first + lookahead 4 + Q8_0 router, k = 6, 4 GB, head screen 1,024, arms interleaved, 3 rounds,
`results/expk-l16-late-*`; text identical:

| late | prose tok/s, rounds 1 / 2 / 3 | code tok/s | blocking misses (prose) | thread-0 gate wait (prose) |
|---|---|---|---|---|
| 0 | 14.24 / 13.71 / 13.72 | 12.00 / 11.61 / 11.80 | 10.87 | 11.97 ms |
| 2 | 13.95 / 13.54 / 13.79 | 11.66 / 11.56 / 11.90 | 9.54 | 11.24 ms |
| 4 | 13.59 / 13.41 / 13.81 | 11.52 / 11.45 / 11.76 | 7.21 | 11.13 ms |

Round 3 ran all arms at the same cap (2,515 / 2,611 MHz): flat. A late read starts ~1 ms before its
layer's experts run, less than a read takes when several are in flight, so the misses it covers are still
waited for; the extra reads cost memory bandwidth (section 9). Kept as an option, off.

## 14. Gate_up first (l17): the wait moves from gate_up to down

With hits first, what a blocking miss costs is how soon its first tensor (gate_up, 2.23 MB) lands.
`MOE_FLASH_GATE_FIRST=1` queues the gate_up of every blocking miss ahead of all other reads (down, then early
reads, follow); `MOE_FLASH_GATE_CHUNK_KIB=n` cuts it into n KiB pieces so several I/O threads read it at once.
A blocking miss's gate_up is now its own fill, timed queue-to-ready (`gate_up_fill_ms_p50/p90`).
Phone, hits first + lookahead 4 + Q8_0 router, k = 6, 4 GB, head screen 1,024, 5 arms interleaved, 3 rounds,
`results/expk-l17-gate-first-*`; text identical. Prose (code in brackets), medians:

| arm | tok/s | vs control, same round | gate_up wait ms/token | per miss | down wait | gate_up fill p50 / p90 ms |
|---|---|---|---|---|---|---|
| control | 14.08 (11.85) | - | 11.50 (21.95) | 1.06 | 0.45 (0.86) | 1.85 / 5.34 |
| gate_up first | 13.97 (11.85) | -0.09 (-0.02) | 11.20 (20.91) | 1.03 | 1.12 (2.63) | 1.74 / 4.09 |
| + 512 KiB pieces | 14.02 (11.84) | +0.01 (+0.01) | 9.82 (18.58) | 0.90 | 2.26 (4.57) | 1.59 / 4.03 |
| + 768 KiB pieces | 14.10 (11.86) | +0.07 (+0.06) | 10.33 (18.76) | 0.95 | 1.77 (3.90) | 1.61 / 4.01 |
| + 512 KiB, 6 I/O threads | 14.30 (12.11) | +0.13 (-0.03) | 8.95 (17.17) | 0.82 | 1.62 (3.54) | 1.59 / 3.87 |

- Gate_up waits fall, down waits rise by about the same: the bytes still come off the device at its rate,
  and putting one tensor first only moves the wait to the next.
- A missed gate_up still takes 1.6 ms from queue to ready with 3-4 pieces in flight (2.23 MB at 3.95 GB/s
  would be 0.56 ms): the reads of the other misses of the same layer share the device.
- Round 1's control ran at a 3,206 MHz cap, every other run at 2,515; the 6-thread arm's code run in round 3
  was 11.14 (the others 12.11 / 12.28).
- The read wait is the device's transfer of the bytes the predictor cannot know early; closed.

## 15. Low-rank head screen (l18, offline): the head has no low-rank structure

Idea: screen with the head projected on its top r right-singular directions (`tools/head-lowrank`, Mac:
eigenvectors of E^T E with Accelerate, screen = Q8_0 / Q4_0 of E V_r times V_r^T h, 600 final hidden states
of chat text; exact = float dot product with the dequantized Q6_K rows).

- Spectrum: the top r directions hold 19% (r = 64), 29% (256), 39% (512), 57% (1,024), 85% (2,048) of the
  head's energy; of the hidden states' energy 17% (256), 23% (512), 33% (1,024). Flat.
- Best plain case, r = 1,024 Q8_0 (285 MB): worst rank of the exact top-1 187,464; all of the exact top-40
  inside 16,384 candidates in 61% of states (inside 4,096: 32%). r = 512 Q4_0 (76 MB): 43% / 15%.
- Adding the residual bound |h_perp| |e_perp| (to rank no row below its exact score) makes it worse: the
  residual is most of the vector, so the bound reorders by row norm (top-40 inside 16,384: <= 0.5%).
- Bar was the exact top-1 always and top-40 always inside n at <= 200 MB. Closed.

## 16. Eviction policy at k = 6, 42 slots (offline)

`tools/trace/policy_k6.py` replays the twelve 26B traces of note 01 (232-1,499 generated tokens each) with each
token's 6 highest-weight experts, 42 slots per layer, no lookahead. Misses per generated token, all layers:

| policy | cold | warm (tokens >= 100) |
|---|---|---|
| LRU | 22.72 | 21.20 |
| LFU-aging, halve every 16 / 32 / 64 (engine) / 128 / 256 tokens | 20.59 / 20.15 / 20.27 / 20.70 / 21.07 | 18.86 / 18.30 / 18.40 / 18.86 / 19.31 |
| LFU-aging 64 counting router weight instead of 1 | 21.26 | 19.32 |
| Belady (offline optimum, a bound) | 11.73 | 9.51 |

The engine's policy is within 0.1 miss of the best simple setting; weighting by router score is worse.
The gap to Belady (about half the misses) is knowledge of the next use, which only a predictor supplies:
the lookahead already brings the measured misses to 10.9 per token (l15). Simple policy changes: closed.

## 17. Decode at long context (l19)

Phone, best build (hits first, lookahead 4 + Q8_0 router, k = 6, 4 GB, head screen 1,024), 128 tokens after
the 2,674-token `long-research` prompt vs the short prose prompt, 3 rounds, `results/expk-l19*`:

| | short prompt | 2,674-token prompt |
|---|---|---|
| decode tok/s | 14.1 (70 ms/token) | **8.3** (119 ms/token; the old build: 5.0) |
| FLASH_ATTN_EXT ms/token | 2.05 | 40.35 |
| expert gate_up (incl. waits) | 20.75 | 24.15 (hit rate 0.94 -> 0.91) |
| attention q/k/v/o matmuls | 16.2 | 18.3 |
| head screen | 8.2 | 9.4 |

- Layout (GGUF): 25 sliding-window layers (window 1,024, own 1,536-cell cache, 8 KV heads x 256) and 5
  global layers (2 KV heads x 512). Masked cells are skipped; K.Q is an 8-lane F16 NEON dot.
- `tools/fa-bench` (one decode FLASH_ATTN_EXT at these shapes, cache strides, 6 threads): phone local 0.49 ms
  (17 GB/s of K+V), global 2.1 ms (5 GB/s): ~23 ms per token, against 40 in the model, where the K/V rows
  come cold after the expert reads.
- Tried, text identical, no gain on the phone: kv_rows off (`LLAMA_KV_ROWS_DISABLE`, which turns the KV-split
  path back on): 39-42 ms; q heads sharing a KV head in one pass: 42.3 vs 42.3 ms; two-pass V accumulation
  with the accumulator in registers (patch `0014`, bit-identical; `GGML_FA_TWO_PASS=0` turns it off):
  fa-bench global 2.09 -> 1.84 ms, local unchanged, model 38.4-41.1 vs 39.6-40.6 ms. On the Mac the same
  patch cuts attention 12.4 -> 8.5 ms per token at long context; it stays on.
- Not tried: KV cache quantization (changes the text), prefetching the next layer's K/V rows.

## 18. Long-context attention kernel (l20)

- Memory is not the limit on the phone: `fa-bench` with 64 MB of other memory written before every call
  (`FA_BENCH_COLD=64`) is no slower (local 0.43-0.55 ms, global ~1.95 ms); software prefetch 4 / 8 / 16 cells
  ahead (`GGML_FA_PREFETCH`) changes nothing; transparent huge pages are already `always`.
- Timers inside the op (`GGML_FA_TIMERS=1`): per head and cell, scores and V accumulation take about the same
  time; 137 / 242 ns (256 / 512-d) in fa-bench, 211 / 336 ns in the model at long context.
- The global layers (no kv_rows, KV-split path) walked each thread's chunk of K and V once per q head, 8 q
  heads per KV head. `ggml_compute_forward_flash_attn_ext_f16_group` takes the q heads of one KV head through
  each chunk together: dots against each K row while it is in L1, each V value loaded once for all heads'
  accumulators (registers, cells in blocks of 128); the same operations per head and element in the same
  order, so bit-identical (fa-bench dumps against the original loop, masked and unmasked; 26B text long and
  short). Patch `0014` (with the two-pass accumulation of l19), `GGML_FA_GROUP=0` turns it off.
  fa-bench global call (phone): 2.29 ms (original) -> 2.05 (two-pass) -> **1.51** (grouped).
- Model, phone, 3 rounds, text identical: FLASH_ATTN_EXT at long context 40.0-40.5 -> 35.7-38.1 ms per token,
  decode 8.29 -> 8.46 tok/s; short prompt unchanged. On the Mac the grouped path is slower (8.5 -> 10.7 ms).
- The same grouping on the per-row path (the 25 local layers, with kv_rows: 8 units of 2 heads over 6 threads)
  is slower (long 36.7 -> 38.0 ms, short 2.5 -> 3.5 ms): off by default, `GGML_FA_GROUP_ROWS=1`.
- Target was attention <= 25 ms and >= 9.2 tok/s at long context: not met. What remains is the local layers'
  per-cell cost (about 211 ns per head and cell in the model): a dot and an exp per cell per head.

## 19. Even work split on the per-row path (l21): slower, not kept

- Idea: the local layers give 8 KV-head units to 6 threads (2 threads take 2 units). A three-phase decode
  kernel split each phase evenly over the threads: scores over the head x cell grid, a per-head softmax scan,
  then V accumulation by (head, 32-value slice); barriers between phases. Bit-identical on the Mac (fa-bench
  dumps; 26B text long and short).
- Phone, 1 round each, warm (cooldown to 38 C reached only before the first run): FLASH_ATTN_EXT at long
  context 36.28 -> 39.67 ms per token (other ops within 0.2 ms), decode 8.53 -> 8.26 tok/s; short 13.63 ->
  13.58. The two barriers and the scratch round trip cost more than the idle threads. Code not committed.
- For this run set the harness recorded no power source (as from l19c at 11:08; see `bench/README.md`) and
  the battery level falling 18% -> 4% at 10-16 W; the phone shut down (`shutdown,battery`), not a crash. The last run (long, 9% -> 4%) gave 5.49 tok/s: not used.

## 20. Sustained decode and sleeping in the gate wait (l22)

- With hits first, compute threads 1.. spun through every per-slot read wait. `MOE_FLASH_GATE_SPIN_US=N`
  (commit 3066925) lets them spin N us and then sleep on the I/O threads' condition variable (a futex on
  Android), as thread 0 already does. Default `inf` (spin). Text identical (Mac, inf / 50 / 0; phone, all 50
  repeats).
- Phone: k = 6, 4 GB, head screen, la4 + Q8_0, hits first, prose, 128 tokens; 25 repeats back to back, no
  cooldown between them. On the charger (AC): energy per token not measured. Start skin 32.3 / 33.4 C.

  | | cool, repeats 1-3 | hot, repeats 16-25 | hot / cool | end skin | gate wait, ms / token (thread 0) | gate thread-ms spun / token |
  |---|---|---|---|---|---|---|
  | spin (inf) | 11.59 | 9.40 | 0.81 | 50.5 C | 10.24 | 61.7 |
  | 50 us, then sleep | 11.21 | 9.17 | 0.82 | 50.4 C | 11.95 | 14.4 (57.6 asleep) |

- Sleeping cut the spinning by 77% but every wait got longer (wake-up latency: +1.7 ms per token on thread 0)
  and tok/s fell 3.3% cool, 2.4% hot; end temperature and big-core frequency cap (1.92 GHz hot) unchanged.
  Bar was hot +3% or J/token -5% with cool >= -0.5%: not met on speed; J/token not measured. 0 us not run.
- Sustained: 25 short runs back to back lose 19% (12.07 -> 9.2 tok/s) on the charger. Cool here (11.6) is below
  the 14.0-14.1 of l14 and l19 with the same settings, also on the charger. Not isolated: l22 runs a later build,
  has no cooldown between repeats and started about 50 min after a reboot. Thermal is the next limit.

## 21. Thread count and cores when hot (l23)

- Hot caps (l22 spin arm, repeats 16-25 against 1-3): X4 (cpu 7) 3.21 -> 1.92 GHz, A720 cpu 2-4 3.01 -> 2.21,
  cpu 5-6 2.80 -> 2.07, cpu 0-1 2.02 -> 1.52. Every cluster is capped, not only the X4.
- Same set-up as l22 (spin, on the charger, 25 back-to-back repeats, start skin 31-33 C), text identical in
  every repeat:

  | arm | cool, repeats 1-3 | hot, repeats 16-25 | hot / cool | end skin |
  |---|---|---|---|---|
  | 6 threads, default (rerun, same evening) | 11.88 | 9.70 | 0.82 | 48.7 C |
  | 6 threads, X4 excluded (`taskset 7f`) | 11.97 | 9.96 | 0.83 | 48.2 C |
  | 5 threads | 11.76 | 9.48 | 0.81 | 48.1 C |
  | 4 threads | 11.61 | not valid | | |

- X4 excluded: +2.7% hot, +0.8% cool against the rerun default. Under the +3% bar, and the default itself
  moved 9.40 (l22) -> 9.70 between two evenings: a difference of this size is inside the run-to-run spread.
  Not adopted.
- 4 threads: the Mac slept during the arm; each repeat took ~15 min instead of ~20 s, so the phone cooled
  between repeats (end skin 28 C) and its "hot" 11.75 is a cool number. Cool, 4 threads is 2% below 6.
- Placement (one repeat each, `tasks`): default puts the 6 compute threads on cpu 2-7 (moving onto the X4
  ~20% of samples) and the 4 I/O threads on cpu 0-1. With the X4 excluded, one compute thread runs on cpu
  0-1 most of the time, beside the I/O threads.

## 22. Cheaper head screens: Q3_K and Q2_K (l24, Mac)

Goal: shrink the 396 MiB Q4_0 screen (anonymous memory) without losing the guarantee. Section 4's "2 bit"
screen had one scale per row; ggml's K-quants have a scale per 16 weights. `MOE_FLASH_HEAD_SCREEN_TYPE=t` picks
any ggml type that needs no importance matrix (default `q4_0`); `MOE_FLASH_HEAD_SCREEN_CACHE=file` stores the
screen once and reads it back at later loads (Q2_K takes 4.1 s to build on the Mac, 0.05 s to read).

Offline (`tools/head-screen/head-screen-quant.cpp`): 4,208 final hidden states of the 26B over 12 texts:
the model's own replies (temperature 0.8) in Chinese (2), Japanese, Korean, Russian, German, Spanish, English
role-play and code, plus three English prompts. Exact = the Q6_K rows with the Q8_K activation, as the engine
rescores. Candidates as in the engine: 6 vocabulary chunks, each keeps its best n / 6. Columns: miss1 = exact
top-1 not a candidate; chunk = the engine's `MOE_FLASH_HEAD_CHECK` counter (of 25,248); smiss = states where a
token of the exact sampling set (top-k 40, top-p 0.95, min-p 0.05; 4.25 tokens on average) is not a candidate;
TV = total variation distance of the final sampling distribution (temperature 0.8) from the exact one.

| screen | MiB | n | miss1 | chunk | smiss | TV max |
|---|---|---|---|---|---|---|
| Q4_0 (today) | 396 | 256-4,096 | 0 | 0 | 0 | 0 |
| Q4_K / IQ4_XS | 396 / 374 | 512-4,096 | 0 | 0 | 0 | 0 |
| Q3_K | 302 | 512 | 0 | 0 | 10 (0.24%) | 0.014 |
| **Q3_K** | **302** | **1,024-4,096** | 0 | 0 | 0 | 0 |
| IQ3_XXS | 270 | 1,024-4,096 | 0 | 0 | 0 | 0 |
| Q2_K | 231 | 1,024 | 0 | 2 | 4 (0.10%) | 0.011 |
| **Q2_K** | **231** | **2,048-4,096** | 0 | 0 | 0 | 0 |
| IQ2_S (imatrix from h^2) | 226 | 1,024 | 0 | 0 | 0 | 0 |
| Q1_0 | 99 | 4,096 | 183 | 974 | 738 (17.5%) | 1.0 |

- Importance weights: the output norm's scale squared makes Q3_K / Q2_K worse (Q2_K n = 1,024: smiss 177);
  mean h^2 from half the states, scored on the other half, helps a little (Q2_K n = 1,024: 1 of 2,104) but
  needs data shipped with the model. IQ3_XXS takes 47 s to quantize; IQ2_* need an importance matrix. Not used.
- 26B end to end (Mac, 2 GB pool, greedy, 128 tokens, English prose and a Chinese role-play prompt): text
  byte-identical to stock for Q4_0 1,024, Q3_K 1,024, Q2_K 1,024 and Q2_K 2,048; `head_missed` 0 of 774 per
  run except Q2_K 1,024 on prose (1 of 774, a chunk-level miss; the text was still identical).
- Compute (isolated matmul `[2,816 x 262,144] x 1`, Mac, `head-screen-quant bench`; machine shared, so the
  minimum of 35 runs): 1 thread Q4_0 (repacked) 10.1 ms, Q2_K 18.3, Q3_K 23.6, Q6_K (stock head, repacked)
  18.1; 6 threads Q4_0 3.6, Q2_K 5.4, Q3_K 7.2, Q6_K 6.0. Q2_K and Q3_K have no repacked ARM kernel, so they
  do more work per byte than Q4_0; on the phone the screen is bandwidth bound (Q4_0: 396 MiB in 8.0 ms), so the
  phone has to show whether 231 MiB of Q2_K is faster or slower than 396 MiB of Q4_0. Rescoring 2,048 instead
  of 1,024 rows adds about 0.2 ms (section 4: 0.7 ms at 1,024, 1.1 ms at 4,096).
- Screen off instead: saves the 396 MiB screen but, without the screen, the loader keeps the tied head twice
  (section 4, patch `0010`): +606 MB repacked Q6_K, phone RSS 6.88 -> 7.06 GB, and the head takes 17.2 ms per
  token instead of 9.1 (11.54 vs 12.58 tok/s). Keeping one copy with the screen off would save 0.40 GB of
  anonymous memory, but then all 606 MB of the file-backed head are read every token and must stay in the page
  cache, more than the 396 MiB screen; under memory pressure each token would reread them from flash. Not built.
- Candidate for the low-memory profiles: Q2_K with n = 2,048 and a cache file (-165 MiB against Q4_0); Q3_K
  with n = 1,024 (-94 MiB) if Q2_K is slow on the phone. Pending phone numbers; the service default stays Q4_0.

## Negative results (do not repeat)

- OpenMP workers sleeping during the join (`KMP_BLOCKTIME=0`: 2.9 tok/s; `=1`: 8.2-8.8), note 05.
- Core mask of the compute threads to cores 2-7 (note 05), to the six fast cores (here): no gain / worse.
- I/O threads pinned to the small cores: no gain (11.53 vs 11.60).
- 8 I/O threads instead of 4 (note 05; and with lookahead: +0.8%).
- Read chunks 512 KiB instead of 2 MiB: no change.
- Lookahead m >= 9: slower than none.
- Compute threads doing the reads during the join (`MOE_FLASH_JOIN_HELP`): kick + join unchanged on the phone.
- Probability gate on early reads (`MOE_FLASH_LOOKAHEAD_MIN_P`) on top of the Q8_0 router: no gain (l14).
- Second-chance (late) lookahead and reads two layers ahead: misses covered, wait unchanged (l16).
- Gate_up of a blocking miss first, in 512 / 768 KiB pieces, 6 I/O threads: wait moves to down (l17).
- 1-bit, 2-bit with one scale per row, Q1_0, or reduced-dimension head screens: miss the true top token
  (Q2_K / Q3_K with per-block scales do not, section 22).
- Importance weights from the output norm for the head screen: worse (section 22).
- Low-rank (SVD) head screen, r <= 1,024, with or without a residual bound: spectrum flat (l18).
- Attention at long context: KV rows off, software prefetch, cold-cache effects, grouping on the per-row
  path, an even three-phase split of the per-row path: no gain on the phone (l19, l20, l21).
- Compute threads 1.. sleeping in the per-slot gate wait after 50 us (`MOE_FLASH_GATE_SPIN_US=50`): -3% cool,
  -2% hot, same temperature (l22; energy not measured).
- Hot decode with the X4 excluded or with 5 threads: +2.7% / -2.3%, inside the run-to-run spread (l23).
- Long phone runs while the Mac can sleep: adb stalls, repeats are no longer back to back (l23).
- Phone runs below ~20% battery: voltage sags, numbers drop, and the phone shuts down (l21).
- Custom expert kernel: not built; expert matmuls at 70-90% of read bandwidth (note 05).
- 8 GB pool at k = 8 and 6 GB at k = 8: killed by the low-memory watchdog (all / 1 of 3).

## Limits

- One prompt (prose) and 128 tokens for every sweep; n = 3. Longer contexts make attention grow (STATE).
- Head screen: exact for the candidates, approximate (the screen's type) for every other token; greedy decoding and the
  top-40 of sampling are unaffected when the true top tokens are candidates (always, in 126,912 checks), but
  a sampler that reads the full distribution (e.g. min-p on the tail) sees Q4_0 logits in the tail.
- Head screen and lookahead hook only into the Gemma 4 graph. The Granite engine tests do not exercise them;
  evidence is the 26B runs here.
- The quality comparisons are on the Mac, not on the phone build.
