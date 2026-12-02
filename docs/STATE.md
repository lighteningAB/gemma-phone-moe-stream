# Project state

Working notes for whoever picks this up next (human or agent). Updated
2026-12-02, end of day 1.

## What exists

| Piece | Where | Status |
| --- | --- | --- |
| Prior-art survey | `docs/research/2026-12-02-prior-art.md` | done |
| Android build (CPU, OpenCL) | `scripts/build-android.sh`, `scripts/push.sh` | works, NDK 27.1 |
| Benchmark harness | `bench/` | works; on-device watchdog added |
| Storage micro-benchmark | `tools/flash-bench/` | run on Mac and phone |
| Engine design | `docs/design.md` | kept in sync with code |
| Engine (M1–M3) | `engine/moe-flash/`, `patches/` | trace, lazy experts, slot pool, LRU / LFU-aging, sync pread, direct I/O |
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
| 26B, stock llama.cpp default (repack) | hung the phone; needed a reboot |
| 26B, stock `--repack 0`, 16-token run | ~3 tok/s warm, 1.6 cold |
| 26B, stock `--no-repack`, same prompt as engine sweep (128 tokens) | 3.75 then 5.02 tok/s decode (page cache warming), 7.9 / 7.4 tok/s prompt, RSS ~11.5 GB |
| Hottest CPU zone during runs | ~107 °C |
| Simulated vs measured hit rate (Mac) | within 0.3 points (LRU) |

All phone numbers are n ≤ 2, one prompt, short generations.

## Known problems

- Reads are synchronous on one thread (about a third of decode time at 4 GB).
- Prompt batches fall back to mmap unless `-ub` is small.
- Energy cannot be measured while charging over USB; needs adb over Wi-Fi.
- Metal/GPU with the pool is slow (8 tok/s on the Mac) and one config's
  output diverged, unexplained.
- Commit `f3d3ad4` does not build on its own.
- Abliterated-model routing comparison not run (download was slow).

## Next

1. M4: I/O thread pool, kick/join overlap, small prompt chunks by default (in progress).
2. Longer steady-state stock baseline (the same-prompt run still drifts, n=2).
3. Wi-Fi adb, then unplugged energy and 10-minute thermal runs.
4. Core on Adreno GPU with experts on CPU.
5. Abliterated routing comparison.
6. Write-up and README.
