# Plan of the fixed-amount burst test (written and committed before the first run)

**Question:** when another app suddenly takes a fixed amount of memory, does the new build (tables mapped from the file) lose its model more often than base (private copy)?

This follows the kills in `logs/squeeze` and `logs/burst10g`, which were never compared like for like.

## What was done before this plan
Tool check only, no engine running: `mapkit burst` took 2,560 MiB in 2,488 ms and 4,096 MiB in 2,513 ms. That was without the engine.
Harness check: 64 MiB bursts on the new build, idle and reply, to see that the script and the validity check work (the first try had a script bug and was caught as invalid). 64 MiB says nothing about the question.

## Runs
- **Builds:** base.apk (`d1e5cb47`, sha256 bcb6dde692c8) and new.apk (`932d883e`, 5e99cdb93a9a).
- **Conditions:** *idle* = model loaded, home screen in front, engine adj 200, no job ever sent. *reply* = demo-chat in front, a 256-token greedy reply running (prompts/p600.txt), burst about 50 tokens in.
- **Burst:** `mapkit burst MIB 2500 10`. Random pages, 2,560 or 4,096 MiB spread evenly over 2.5 s, held 10 s, then released. It never looks at what is left. Same binary and arguments for both builds. It has adj -1000 (adb shell), so Android cannot kill it; a real app could be killed.
- **64 runs:** 8 per build x condition x amount.
- **Order:** 16 blocks of 4 runs. A block is one build and has each condition x amount once. Builds: base new new base new base base new base new new base new base base new. Each pair of neighbouring blocks (one base, one new) uses the same order of the 4 cells; the 4 pairs use a balanced square (each cell once in each position), then repeat.
- **Every** block starts with `adb install -r` of the engine and the chat app, also when the build does not change.
- Before the blocks: one checked load per build, so the runs do not include the NPU check. It is not a run.

## Every run
1. Force-stop demo-chat and the engine. A restarted chat app resends its last request, so this also clears old requests.
2. Wait until MemAvailable is at least 10.0 GB and the battery is at most 38.0 C (same band for both builds).
3. Start the engine, load E4B (Auto = NPU). idle: open Settings, then home, wait for adj 200, 2 s more. reply: send the prompt, wait for the first token, 3.3 s more.
4. Burst. Watch until 5 s after the release. That span is the **burst window**.

## A run is invalid (recorded, marked, repeated at the end of its block, at most twice) when, at the burst start,
- the start state of step 2 was not met, or the model is not on the NPU with this build's status text;
- idle: any job in the engine log since the load, adj not 200, or the home screen not in front;
- reply: not exactly one job running, fewer than 30 or more than 80 tokens out, or the chat not in front;
- or the burst did not finish for a reason other than a safety stop.

Outcome never makes a run invalid.

## Safety stops
45.0 C stops the filler and the engine. MemAvailable under 500 MB for 1 s stops the filler. Such a run counts, is not repeated, and is listed. "Lost" then counts only if the engine lost its model by a kill or the guard, not by my stop.

## Outcomes
- **Main:** the engine lost its model (killed by Android, or unloaded by its own memory guard) in the burst window. New against base, per cell and pooled: counts, exact 95% ranges (Clopper-Pearson), two-sided Fisher p. For the pooled difference also a 95% range (Newcombe).
- **Also:** kills of other apps at adj 200 or lower and above; time, adj, available and free memory, amount taken and lmkd's reason at each engine kill; reply completed or cut; longest token gap; lowest MemAvailable.

## Verdict, fixed now
- **Regression:** pooled p < 0.05 with new worse, or a cell with p < 0.05 with new worse.
- **No regression:** none of that, and the pooled 95% range for new minus base stays under +15 points.
- **Cannot tell:** anything else.

With 32 runs per build, 0 against 6 lost is the smallest pooled gap from zero that reaches p < 0.05. In one cell it takes 0 against 5 of 8. A smaller real effect can be missed.

No runs are added or removed after seeing results.
