# Plan of the fast burst test (written and committed before its first run)

**Question:** the same as in [burst-plan.md](burst-plan.md), at the speed and engine state of the earlier engine kills: does the new build (tables mapped from the file) lose its model more often than base (private copy)?

**Everything in burst-plan.md holds** (builds, 64 runs, blocks and order, steps of a run, safety stops, outcomes, statistics, verdict rules, no runs added or removed), with only these changes.

## 1. Speed
The amount (2,560 or 4,096 MiB) is spread over **1.0 s** instead of 2.5 s and held 10 s: `mapkit burstp MIB 1000 10 2`.

Checked with no engine running: one thread takes 2,560 MiB in 999 ms, but 4,096 MiB only in about 1,470 ms. With 2 threads: 1,001 ms and 1,010 ms. So **both amounts and both builds use 2 threads**.
With the engine loaded the fill can take longer. The fill time that was reached is recorded for every run. A slow fill does not make a run invalid.

## 2. Reply runs: engine at adj 100
Android ranks the engine at adj 50 for 15 s after its own screen was in front (`top_to_fgs_grace_duration=15000` on this phone). After that, the next message in the chat runs at **adj 100**. That is the normal state for any later message.
A reply run therefore sends a first message (same prompt, 16 tokens), waits for it to end and 9 s more, then sends the second message in the same chat, without a reset. The burst starts about 50 tokens into that second reply. Nothing writes to oom_score_adj.
**Extra validity rule:** adj 100 at the burst start. Idle runs: adj 200, as before.
Harness check with 64 MiB bursts: adj 100 in 3 of 3 (2 new, 1 base). It says nothing about the question.

## 3. Reported separately
- Android kills of the engine, apart from guard unloads. A kill ends the reply without a message from the engine; the guard sends one.
- The 2,560 MiB cells. Base has room there, so a kill of the new build there would be a plain regression.

These do not change the verdict rules. Kills alone get the same tests (counts, exact ranges, Fisher p), per cell and pooled.

Runs are named F01-1-... and stored in `logs/burst-fast/`. Command: `FAST=1 scripts/burst.sh all`.
