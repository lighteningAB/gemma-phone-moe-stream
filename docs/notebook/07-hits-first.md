# 07. Hits first: start the expert matmuls before the reads are done

Status: built and tested on the Mac (branch `hits-first`, on top of 5fd38ed, pool prefault on). Not yet run on the phone.
Off by default: `MOE_FLASH_HITS_FIRST=1` turns it on. Source of the design: item 1 of the three-model debate
of 2026-12-06 (expected gain on the phone 1.8-2.2 ms per token of 77).

## What it does

Before: kick (queue the reads of the missing experts) -> shared expert -> **join: wait for every read** ->
`gate_up` matmul over all selected experts -> GLU -> `down` matmul. In a layer with a miss, 4.4 of the 6
selected experts are already in the pool, and nothing touches them while thread 0 waits.

With the switch on, the join of a one-row graph returns at once. Each expert matmul (`MUL_MAT_ID` on the pool)
gets a readiness gate: it first multiplies the selected experts whose slot is ready, and waits for a slot only
when nothing else is left to do. The `down` matmul has its own gate, so `gate_up` and the GLU of a missing
expert do not wait for that expert's `down` bytes.

### Pieces

- `patches/0011`: `ggml_mul_mat_id_set_gate(node, gate)`; the gate is two callbacks, `ready(id)` and
  `wait(id, ith)`, kept as a pointer in the node's `op_params`. `build_lora_mm_id` sets the gate that the
  engine hands out (`gate_of(w)`); with no gate the code path is the old one.
  - Repacked kernels (`repack.cpp`, `forward_mul_mat_id`; the path of the converted file, i.e. the phone):
    each thread has a fixed row range of every expert and there is no barrier between experts, so each thread
    takes its own order: ready experts first, then whichever of the others becomes ready first.
  - Plain kernels (`ggml-cpu.c`): thread 0 fixes one order before the op's barrier (ready first, the rest in
    slot order) and all threads follow it, because the tiled kernels have barriers inside an expert.
- `engine/moe-flash/moe-flash-io.*`: a counter per (layer, tensor, slot). `read()` adds one per piece when
  the read is staged (on the compute thread, before any piece can run); the thread that ran a piece takes one
  off after its last byte is in the slot. Zero means ready. Early reads (lookahead) carry the same counter.
- `engine/moe-flash/moe-flash.cpp`: `gate_ready` / `gate_wait`, `hf_graph()` (which graphs run this way), the
  join's early return, counters.

### Why the result cannot change

- `MUL_MAT_ID` writes the output row of expert slot `s` and token row `t` at a fixed place
  (`dst + i1*nb1 + i2*nb2`); the row is produced by the same kernel call on the same bytes whatever the order
  of the experts (checked in `repack.cpp` `forward_mul_mat_id` and in `ggml-cpu.c`
  `ggml_compute_forward_mul_mat_id` / `_one_chunk`; the per-expert chunk counters of the plain path are
  per expert, so the order of experts does not change which thread computes which chunk's values).
- The weighted sum over the experts is a later node that reads those rows by position. Its order of
  accumulation is not touched.
- Memory ordering: the I/O thread's `fetch_sub` on the slot's counter comes after its last store into the
  slot; a compute thread reads the slot only after an atomic load of that counter returned zero (plain path:
  thread 0 loads, the op's barrier passes it on). In the blocking join this was `wait()` plus the graph's
  barrier.

### Which thread waits, and how

All compute threads need the missing expert (each has its own rows of it), so once the resident experts are
done every thread waits for the same slot. What was chosen:

- Threads 1..n-1 spin on the slot's counter. Without the switch they spin in the barrier behind the join for
  the same time, so this adds no heat; and note 05 measured that letting the workers sleep there costs far more
  than it saves (`KMP_BLOCKTIME`).
- Thread 0 spins for `MOE_FLASH_HITS_FIRST_SPIN_US` (default 100) and then sleeps on the I/O threads'
  condition variable until the counter is zero, as it does in the blocking join. Note 06: thread 0 spinning
  through the whole read gained nothing (inside join help: 0.17 ms per token) and keeps one more core hot and
  away from the I/O threads. `=0` sleeps at once, `=-1` never sleeps; both are there for the phone A/B.
- No thread sleeps while a resident expert is left to multiply; the waiting starts only when the reads are the
  only thing left.

## What the switch covers, and where it falls back

| case | behaviour with `MOE_FLASH_HITS_FIRST=1` |
|---|---|
| decode (one row), pool | hits first |
| prompt fed one row at a time (`-ub 1`) | hits first |
| ubatch of 2+ rows that fits the pool | blocking join (a batched matmul may be offloaded to a backend that knows nothing of the gate) |
| prompt ubatch on the staging copy | blocking join (unchanged) |
| converted (keyed) expert file | hits first; this is the repacked-kernel path |
| lookahead prefetch (`MOE_FLASH_LOOKAHEAD=m`) | hits first; the early reads carry the same per-slot counters, so the matmul waits for an early read of a slot it uses exactly as for a normal one (this replaces the join's `join_also` list) |
| `MOE_FLASH_REPACK=1` (repack after each read) | blocking join: the repack jobs are queued by the join after the reads |
| `MOE_FLASH_JOIN_HELP=1`, `--moe-flash-concurrent` | blocking join |
| head screen, `--moe-flash-no-overlap`, trace | unaffected, work with it |

With the switch off no counter is allocated or touched, no gate is set, and the join is the old code.

## Counters

All in the `metric: name=value` lines. Thread 0 only.

- `hits_first`, `hf_spin_us`: the effective settings (`hits_first=0` if it fell back for the whole run).
- `hf_joins`: joins that returned without waiting.
- `hf_waits`, `hf_sleeps`, `hf_wait_ms`: per-slot waits that found the slot not ready, how many of them went
  to sleep after the spin, and their time. `decode_hf_waits`, `decode_hf_wait_ms`, and both per decoded token
  (`decode_hf_waits_per_token`, `decode_hf_wait_ms_per_token`).
- `join_wait_ms`, `decode_join_hit_ms`, `decode_join_miss_ms` keep their meaning "thread 0 blocked on reads":
  with the switch on they are the per-slot waits (the join itself takes about no time), filed under hit or
  miss by whether the layer's kick had a miss. `decode_join_*_n` still count joins.
- `decode_blocked_ms_per_token` = (kick + join + per-slot waits) per decoded token, the number to compare
  between the two arms. The join fit (`join_fit_*`) is not printed with the switch on.
- With `GGML_OP_PROFILE=1` the waits appear inside the `MUL_MAT_ID` lines, so compare the sum
  `kick+join` + `expert gate_up` + `expert down` of `tools/opprof/summarize.py`, not `kick+join` alone.

## Tests (Mac only)

1. **Engine tests** (`scripts/test-engine.sh`, extended): pass.
   - Unit: new `test_gate()` runs `MUL_MAT_ID` with a gate whose matrices are poisoned and released one by one
     by another thread in random order, on the plain and on the repacked kernel path: 200 steps each, 818
     matrices late, about 1,500 waits, 0 results differ from the op without a gate. The remap test runs again
     with `MOE_FLASH_HITS_FIRST=1` (and with 4 KiB chunks and thread 0 sleeping at once): 0 of 305 steps differ
     in all 8 policy / direct / thread combinations; 154 joins skipped per combination, 170-290 per-slot waits.
   - End to end, Granite 1B: 10 new `hf-*` rows, all byte-identical to stock: plain pool (1 and 4 I/O
     threads, direct + LFU, `-ub 1`, no-overlap, sleep-at-once, spin-only) and the converted file (3 rows);
     2,282-3,225 joins skipped and 4,100-7,900 per-slot waits per run. `MOE_FLASH_REPACK=1` and
     `--moe-flash-concurrent` with the switch on fall back (0 joins skipped), also identical.
2. **ThreadSanitizer: not run.** Apple clang 17's TSan runtime still crashes on this Mac for a five-line
   program (exit 139), there is no other toolchain and no running Docker. In its place: the unit test above
   30 times with 4 KiB chunks and the three wait modes (30 of 30 pass), and the ordering argument above. This
   is weaker than TSan; a Linux host should run it.
3. **26B, text identity** (Mac CPU build, 8 threads, prose-turn, 128 tokens, seed 1, temp 0, direct reads,
   LFU, 4 I/O threads, head screen 1,024, the plain 26B file, so the plain-kernel path):

   | setting | off | on | stdout |
   |---|---|---|---|
   | k = 6, 4 GB pool (hit rate 0.900) | 7 runs | 8 runs (default, sleep-at-once, spin-only) | identical |
   | k = 8, 4 GB pool (0.900) | 1 | 1 | identical |
   | k = 6, 5 GB, `MOE_FLASH_LOOKAHEAD=4` (0.953) | 4 | 3 | identical |
   | k = 8, 5 GB, `MOE_FLASH_LOOKAHEAD=4` (0.949) | (k = 8 reference) | 1 | identical |

   With the switch on every decode join is skipped (3,812 per run) and thread 0 meets 21-22 per-slot waits per
   token at k = 6 (13 with lookahead, 27 at k = 8).
4. **Android**: the CPU variant compiles with the NDK (`ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16`); nothing was
   pushed or run.

## Mac numbers (26B, one process at a time, alternating off / on)

Decode tok/s and thread 0's blocked time per token (`decode_blocked_ms_per_token`: kick + join + per-slot
waits). Another session was building and testing on the same Mac; runs during which another llama process
was seen are left out, but the spread is still large.

| setting | arm | decode tok/s (runs) | blocked ms/token (runs) |
|---|---|---|---|
| k = 6, 4 GB | off | 29.65, 31.86, 29.64, 29.74 | 16.4, 17.3, 16.7, 16.7 |
| | on | 32.79, 31.43, 30.98, 26.54 | 15.6, 15.4, 15.7, 22.7 |
| k = 6, 5 GB, lookahead 4 | off | 32.54, 34.32, 34.67 | 15.1, 11.6, 11.5 |
| | on | 34.40, 32.01, 38.08 | 11.1, 15.4, 11.2 |
| k = 8, 4 GB (n = 1) | off / on | 27.14 / 28.51 | 21.2 / 19.6 |

Op profile (`GGML_OP_PROFILE=1`, k = 6, 4 GB, two pairs), ms per token:

| | kick+join | expert gate_up | expert down | sum | graph total |
|---|---|---|---|---|---|
| off | 17.05, 16.98 | 2.54, 2.40 | 1.61, 1.59 | 21.20, 20.97 | 30.98, 30.66 |
| on | 0.47, 0.49 | 17.16, 17.99 | 2.46, 2.62 | 20.09, 21.10 | 29.90, 31.59 |

Reading: in the undisturbed runs the blocked time falls by about 1.0 ms per token (16.6 -> 15.5 at k = 6;
11.5 -> 11.2 with lookahead), which is the size the arithmetic gives for the Mac (11 joins with a miss x about
4.4 resident experts x about 20 us). In tok/s this is inside the run-to-run spread (medians 29.7 -> 31.2 and
34.3 -> 34.4): **no measurable gain on the Mac, no loss**. One `on` run in each setting was slow by 4-7 ms
per token with the wait itself longer; an `off` run shows the same jump (15.1), so it is taken as
interference, but it is not proven to be. `expert down` grows by 0.9 ms with the switch on: it now waits for
its own bytes.

## Not covered

- The phone. All numbers here are from the Mac, whose flash and cores differ.
- The repacked-kernel path (what the phone runs with the converted file) is tested with the unit test and
  the small Granite model only: there is no room on the Mac for a converted copy of the 26B, and
  repack-after-read falls back. The 26B runs here use the plain kernels.
- ThreadSanitizer (see above).
- Ubatches of 2+ rows, the staging copy, `MOE_FLASH_REPACK=1`, join help, `--moe-flash-concurrent`: blocking join.
- Two-phase expert FFN (GLU and `down` of the resident experts before the wait): not built; the debate's rule
  is to build it only if this gives at least 1.5 ms per token on the phone.
- Workers' time in the per-slot waits is not counted (thread 0 only).

## Phone A/B to run

Build this branch for the phone as usual and push it as a new variant directory (the config below calls it
`opencl-a86i`). Config: `bench/configs/expk-l13-hits-first.json`. Against `expk-l11-prefault.json` (arm `pf1`):

- `variant`: `opencl-a86g` -> `opencl-a86i`; `prompts`: `prose-turn` and `code-turn`; head screen 4,096 as in l7;
  prefault left at its default (on) in every arm.
- arms (env added to `pf1`):

| id | pool | env |
|---|---|---|
| `hf0` | 4096 | `MOE_FLASH_HITS_FIRST=0`, `MOE_FLASH_LOOKAHEAD=0` |
| `hf1` | 4096 | `MOE_FLASH_HITS_FIRST=1`, `MOE_FLASH_LOOKAHEAD=0` |
| `hf1-sleep` | 4096 | `MOE_FLASH_HITS_FIRST=1`, `MOE_FLASH_HITS_FIRST_SPIN_US=0`, `MOE_FLASH_LOOKAHEAD=0` |
| `hf0-la4` | 5120 | `MOE_FLASH_HITS_FIRST=0`, `MOE_FLASH_LOOKAHEAD=4` (arm C of l7) |
| `hf1-la4` | 5120 | `MOE_FLASH_HITS_FIRST=1`, `MOE_FLASH_LOOKAHEAD=4` |

All with `GGML_OP_PROFILE=1`, k = 6, n = 3, cool.

Decide by (debate, item 1): md5 of stdout equal in all arms; `hf_joins` > 0 and `hits_first=1` in the `hf1`
arms; then the opprof sum `kick+join` + `expert gate_up` + `expert down` per token and tok/s. Go at 1.5 ms per
token or more on prose (about +2% tok/s); below 0.7 ms stop and do not build the two-phase FFN.

What is most likely to go wrong there: in the blocking join thread 0 sleeps, which leaves a fast core to the
four I/O threads for the whole read (the bounce copy at about 5 GB/s is CPU work). With hits first all six
compute threads are busy with the resident experts during the first 0.2 ms of the read and the I/O threads
are left with the two small cores, so the read may end later by about what the matmul saved. The lookahead
slowdown of matmuls under running reads (+5.3 ms, note 06) is the same effect seen from the other side. If
`hf1` shows no gain, compare `read_bounce_copy_ms` and `io_busy_ms` between the arms before anything else.

## Phone result (l13)

Run through the harness on the phone with the converted (keyed) expert file, prefault on, k = 6, head screen
4,096, prose and code, n = 3 per arm, cool start; `results/expk-l13-hits-first-20261206-140933`. The two
lookahead arms used a 5 GB pool (as l7 config C), the others 4 GB. Text byte-identical to `hf0` for every arm
and prompt (md5 of stdout), so the repacked-kernel path is covered on the 26B.

| arm | prose tok/s | code tok/s | kick + join ms/token (prose / code) | graph ms/token (prose) |
|---|---|---|---|---|
| hf0, 4 GB | 13.14 (13.02-13.21) | 10.84 (10.75-10.88) | 20.7 / 35.1 | 75.0 |
| hf1, 4 GB | **13.90** (13.86-13.97) | **11.64** (11.64-11.74) | 1.8 / 2.2 | 70.9 |
| hf1, thread 0 sleeps at once | 13.89 (13.81-13.92) | 11.69 (11.67-11.70) | 1.9 / 2.2 | 70.9 |
| hf0, 5 GB, lookahead 4 | 14.09 (14.06-14.10) | 12.16 (12.11-12.22) | 13.0 / 22.4 | 69.8 |
| hf1, 5 GB, lookahead 4 | **14.70** (14.65-14.73) | **12.85** (12.84-12.89) | 1.8 / 2.1 | 66.9 |

- +5.8% prose, +7.4% code at 4 GB; +4.3% / +5.7% with lookahead at 5 GB. Prose saves 4.2 ms per token, about
  twice the 1.8-2.2 ms the review expected; the gate for the two-phase follow-up (>= 1.5 ms) is met.
- The predicted failure did not happen: I/O-thread busy time (15.2-15.3 s per prose run) and bounce-copy time
  (1.13-1.15 s) are the same off and on.
- `MOE_FLASH_HITS_FIRST_SPIN_US=0` makes no difference.
- The harness flagged every run as throttled (clock below cap in a sample), as in l8-l12; spread stays
  under 1.5%.
