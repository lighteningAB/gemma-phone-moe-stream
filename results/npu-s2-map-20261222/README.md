# E4B on the NPU: map the embedding tables from the file instead of copying them

**Answer: no regression in either of the two tests that decide it. Keep the change.**
Another process suddenly took 2.5 or 4 GiB, over 2.5 s in the first test and over 1.0 s in the second. Each test had 32 runs per build.

| Engine lost its model | Base | New |
|---|---|---|
| Slow grab (2.5 s) | 7 of 32: 7 unloads by its own memory guard, 0 kills by Android | **0 of 32** |
| Fast grab (1.0 s) | 4 of 32: 3 unloads by its own memory guard, 1 kill by Android | **0 of 32** |

All of base's losses came with the engine idle and 4 GiB taken. No reply was lost in either build.

**What stays unexplained:** in the first round Android killed the new build's engine 9 times: 6 times under grabs that ran on to about 10 GiB, and 3 times in the background when another app held about 7 GiB. The fast test did not reproduce that. So nothing here speaks against the new build up to 4 GiB. Bigger grabs were not compared fairly between the builds.

**The gain:** about **2.5 GB more memory available** while Gemma 4 E4B is loaded on the phone's neural chip. Loads take about 1.2 s less. Speed did not change, and all completed replies are byte-identical in both builds. The feared slow case ("1 word in 80 s") did not occur in any run.

All runs: Phone 3 (Nothing Phone (3), 16 GB), 2026-12-22 and 23, in the real app unless a section says otherwise.
**Base** = the app built from `d1e5cb47`. **New** = the same source plus this change.
GB = 1,000,000 kB and GiB = 1,048,576 kB, both from the phone's kB counters.

## The parts

| Word | Meaning | Example |
|---|---|---|
| NPU | The phone's neural chip. It runs the model's layers. | Reads a prompt at 73 tokens a second |
| Token | A piece of a word. | "tides" may be one token, "unbelievable" three |
| Embedding tables | Two look-up tables that turn a token into numbers. They stay on the CPU side: 2,730 MiB (2.86 GB). | A token reads one row of each: about 11 KB |
| Private copy | The app's own memory. Android cannot throw it away, only squeeze it into swap or kill the app. | Base: 2.99 GB private |
| Mapped | The app reads the table straight from the model file. Android can drop pages and read them back later. | New: 0.20 GB private, 2.90 GB mapped |
| MemAvailable | Android's estimate of memory an app could still get. It counts mapped file pages as available. | New: 7.4 GB while loaded |
| lmkd, adj | Android's low-memory killer, and its priority number. A higher adj is killed sooner. | Engine on screen 0, behind the chat app 50 to 100, behind another app 200 |
| Memory guard | The engine's own rule: under 1.0 GB MemAvailable it stops the job and unloads. | "memory guard: MemAvailable ..." in the log |

## The two deciding tests: a sudden grab of a fixed amount

**Question:** when another app suddenly takes memory, does the new build lose its model more often than base?

### Test 1: spread over 2.5 s

The rules were committed before the first run: [burst-plan.md](scripts/burst-plan.md). 64 runs, 8 per build and case, builds in alternating blocks with a balanced order.
Every run started fresh: both apps stopped, at least 10.0 GB available, battery at most 38.0 C (runs began at 34 to 38 C), model loaded again.
All 64 runs were valid. None was repeated, and no safety stop fired.

- **Idle:** model loaded, home screen in front, engine adj 200, no job ever sent.
- **Reply:** demo-chat in front, a 256-token reply running, the grab about 50 tokens in, engine adj 50 when it began.

**Main result: engine lost its model** (killed by Android or unloaded by its own guard), with the exact 95 % range:

| Case | Base | New | Fisher p |
|---|---|---|---|
| Idle, 2.5 GiB | 0 of 8 (0 to 37 %) | 0 of 8 (0 to 37 %) | 1 |
| Idle, 4 GiB | **7 of 8** (47 to 100 %), all by the guard | 0 of 8 (0 to 37 %) | 0.0014 |
| Reply, 2.5 GiB | 0 of 8 (0 to 37 %) | 0 of 8 (0 to 37 %) | 1 |
| Reply, 4 GiB | 0 of 8 (0 to 37 %) | 0 of 8 (0 to 37 %) | 1 |
| **All** | **7 of 32** (9 to 40 %) | **0 of 32** (0 to 11 %) | 0.011 |

New minus base, all runs: -22 points (95 % range -39 to -7). By the rule fixed in the plan, this is **no regression**.
Killed by Android alone: 0 of 32 in both builds. A true kill rate of up to 11 % would still fit that.

**The rest, 8 runs per cell:**

| Case | Build | Available / free at the start, mean (GB) | Lowest available / free (GB) | Other apps killed: adj over 200 / 200 or lower | Longest wait between two tokens (ms) |
|---|---|---|---|---|---|
| Idle, 2.5 GiB | base | 4.93 / 0.28 | 1.93 / 0.07 | 15 / 0 | |
| | new | 7.59 / 1.07 | 4.72 / 0.05 | 40 / 0 | |
| Idle, 4 GiB | base | 4.95 / 0.40 | 0.74 / 0.01 | 94 / 3 | |
| | new | 7.62 / 1.04 | 2.97 / 0.01 | 54 / 0 | |
| Reply, 2.5 GiB | base | 4.97 / 0.43 | 2.16 / 0.07 | 4 / 0 | 87 |
| | new | 7.62 / 1.08 | 4.96 / 0.05 | 43 / 0 | 105 |
| Reply, 4 GiB | base | 5.02 / 0.46 | 0.97 / 0.01 | 110 / 14 | 140 |
| | new | 7.72 / 1.42 | 3.39 / 0.01 | 90 / 16 | 146 |

- All 32 replies finished with the same text.
- **Other apps, all cases:** base 223 / 17 killed, new 227 / 16. No gain there.
- **Worse in the new build here, but not in test 2:** with 2.5 GiB it lost more idle background apps, 83 against 19. Most came from a few runs (25, 16, 15 and 13 in one run each). I did not test this difference, as it was not in the plan.

Every run: [burst-table.txt](logs/burst-table.txt).

### Test 2: spread over 1.0 s, replies at adj 100

Same rules, committed before its first run: [burst-fast-plan.md](scripts/burst-fast-plan.md). Two things changed, to match the state of the earlier kills:

- **Speed:** the same amounts in 1.0 s, so 2.5 to 4 GiB/s. The time really needed was 1.00 to 1.15 s idle and 1.00 to 1.51 s during replies.
- **Replies at adj 100:** Android ranks the engine at 50 for 15 s after its own screen was in front, then at 100. So the grab came during the **second** message of a chat. Nothing was forced.

**Main result: engine lost its model**, with the exact 95 % range:

| Case | Base | New | Fisher p |
|---|---|---|---|
| Idle, 2.5 GiB | 0 of 8 (0 to 37 %) | 0 of 8 (0 to 37 %) | 1 |
| Idle, 4 GiB | **4 of 8** (16 to 84 %): 3 guard unloads, 1 kill by Android | 0 of 8 (0 to 37 %) | 0.077 |
| Reply, 2.5 GiB | 0 of 8 (0 to 37 %) | 0 of 8 (0 to 37 %) | 1 |
| Reply, 4 GiB | 0 of 8 (0 to 37 %) | 0 of 8 (0 to 37 %) | 1 |
| **All** | **4 of 32** (4 to 29 %) | **0 of 32** (0 to 11 %) | 0.11 |

New minus base, all runs: -12 points (95 % range -28 to +1). By the fixed rule this is **no regression**. It is not proof that the new build is better at this speed.

**Killed by Android alone:** base 1 of 32 (0 to 16 %), new 0 of 32 (0 to 11 %), p = 1. In the 2.5 GiB cells: 0 of 16 in both builds.
Base's kill came 0.61 s after the grab began, with 2,080 MiB taken, 3.28 GB available and 0.01 GB free. The reason was the same as in the earlier kills.

**The rest, 8 runs per cell:**

| Case | Build | Available / free at the start, mean (GB) | Lowest available / free (GB) | Other apps killed: adj over 200 / 200 or lower | Longest wait between two tokens (ms) |
|---|---|---|---|---|---|
| Idle, 2.5 GiB | base | 5.00 / 0.33 | 1.87 / 0.01 | 20 / 0 | |
| | new | 7.72 / 1.13 | 4.80 / 0.01 | 33 / 1 | |
| Idle, 4 GiB | base | 4.95 / 0.30 | 0.82 / 0.01 | 88 / 5 | |
| | new | 7.70 / 1.11 | 3.34 / 0.01 | 78 / 3 | |
| Reply, 2.5 GiB | base | 5.10 / 0.37 | 2.30 / 0.01 | 85 / 15 | 94 |
| | new | 7.64 / 0.87 | 4.99 / 0.01 | 60 / 0 | 110 |
| Reply, 4 GiB | base | 5.08 / 0.43 | 1.14 / 0.01 | 90 / 5 | 87 |
| | new | 7.78 / 1.33 | 3.57 / 0.01 | 136 / 42 | 158 |

- All 32 replies finished with the same text.
- **Other apps, all cases:** base 283 / 25 killed, new 307 / 46. No gain there either. Most of the new build's 46 came from two reply runs with 4 GiB (19 and 22). In those runs Android killed apps at adj 100 but left the engine, which was also at 100.
- **3 more runs were invalid and repeated** (2 base, 1 new, all replies). The phone's log had lost one "job started" line in each, so the check could not prove that a reply was running. All three kept the model and finished the reply. Counting them changes no conclusion.
- **Second source:** because the log can lose lines, I also checked the engine's process in the memory samples. The new build's process never changed in either test. Base's losses are the same runs in both sources: [burst-pids.txt](logs/burst-pids.txt).
- No safety stop fired. All runs started at 37 to 38 C.

Every run: [burst-fast-table.txt](logs/burst-fast-table.txt).

### Both tests together

New: 0 of 64 runs lost the model, so a true loss rate of up to 5.6 % would still fit. Base: 11 of 64, of which 10 were guard unloads and 1 was a kill by Android.
I added the two tests up afterwards. That sum was not in the plans.

### What neither test covers

- **More than 4 GiB.** The kills in the table below came under grabs that ran on to about 10 GiB. Android killed after an estimated 1,900 to 4,300 MiB, but the grab was still going on. The 3 background kills (4d) came at about 7 GiB.
- **An engine that worked before it went idle.** The idle engines here had never answered anything. The ones in the table below had.
- **A second grab soon after the first.** Each run here began with both apps freshly started and at least 10.0 GB available.
- **A real app.** The filler has adj -1000, so Android cannot kill it instead of the engine.
- **Other phones,** above all with 12 GB or less.
- **Rare kills.** With 8 runs per cell, a kill rate of up to 37 % in one cell could be missed.

### The earlier engine kills, from squeeze and burst10g: not reproduced

Test 2 was built to reproduce these and did not, for the new build. Which of the differences listed above made these runs deadly is not known. Base never ran burst10g.

| Run | State | Seconds after the grab began | Available: before, at the kill (GB) | Free at the kill (GB) | Taken by then, estimated (MiB) |
|---|---|---|---|---|---|
| squeeze new 2 | **mid-reply, adj 100** | 2.4 | 7.77, 5.10 | 0.01 | about 4,300 |
| squeeze new 2 | idle, adj 200 | 0.7 | 7.68, 6.33 | 0.06 | about 1,900 |
| burst10g new 1 | idle, adj 200 | 1.0 | 7.53, 5.85 | 0.06 | about 2,400 |
| burst10g new 1 | idle, adj 200 | 1.5 | 7.69, 4.08 | 0.02 | about 3,900 |
| burst10g new 2 | idle, adj 200 | 0.8 | 7.72, 5.81 | 0.02 | not known, 1.9 GB less available |
| burst10g new 2 | idle, adj 200 | 1.9 | 7.57, 3.45 | 0.01 | about 3,800 |
| squeeze base 1 | idle, adj 200 | 1.4 | 4.92, 1.35 | 0.02 | about 3,600 |

The estimate is the time times the average speed of the whole grab, because that tool did not log the amount step by step.
The kills came long before the 10 GB these fillers held in the end.
Tables: [engine-kills.txt](logs/engine-kills.txt), [squeeze-table.txt](logs/squeeze-table.txt), [burst10g-table.txt](logs/burst10g-table.txt).

### Why Android picks the engine with gigabytes "available"

- **It looks at free memory, not available memory.** lmkd's own reason at all 7 kills above, and at base's kill in test 2, was `min watermark is breached even after kill`. Free memory was 0.01 to 0.06 GB.
- **"Available" was file cache not yet given back.** At those kills, 4 to 7 GB of the new build's memory was file cache. The grab was faster than the kernel could empty it.
- **It then kills from the highest adj down.** One example: 905, 905, 700, 250, 200, then the engine at 200, all within 0.1 s. With few idle apps left, the engine is next.
- **File pages count in the engine's size.** For the mid-reply kill lmkd wrote "to free 3007236kB rss". Only 0.14 GB of that was private. 2.87 GB were mapped pages that Android could have dropped without a kill.

That size does not put the engine first in line: in 3 reply runs of test 2 (one of them invalid), Android killed other apps at adj 100 and left the new build's engine at 100.

**Two possible follow-ups, neither built nor tested:**

| Option | What it should do | Cost |
|---|---|---|
| The chat app binds the engine with `BIND_IMPORTANT` while a reply runs | Android then ranks the engine like the app in front, so it dies later during a reply | A change in the client library, and every client app must update. No help in the background |
| Unload the model after some minutes in the background (the "Idle unload" setting exists, now 0 = off) | The engine has little left to kill or lose | The next message waits for a load of about 2 to 3 s and reads the chat again |

## The change

One argument for dense models on the NPU: `--load-mode mmap` (`moeflash-core.cpp`).
llama.cpp normally copies the tables when a device cannot map files, and the NPU cannot.
It is an argument of that one load, so 26B and CPU loads never see it.

The status line now says `2730 MiB on the CPU (2730 mapped from the file)`.

**Failing test before, passing test after** (`moeflash-core-test --expect-mapped 2700`, same native code, from a shell):

| | Base code | New code |
|---|---|---|
| Load mode in the log | none | mmap |
| Model file mapped after the load | 0 MiB | 2,730 MiB |
| Private memory after the load | 2,859 MiB | 131 MiB |
| Result | `error: only 0 MiB ...`, exit 1 | exit 0 |

Logs: [test-before.txt](logs/test-before.txt), [test-after.txt](logs/test-after.txt).
The test now also works when the model path is a symlink ([before](logs/test-symlink-before.txt): 0 MiB, exit 1; [after](logs/test-symlink-after.txt): 2,730 MiB, exit 0).
The 36 existing `NpuPolicyTest` tests pass.

## 1. Memory and kills, nothing else running

Order: base, new, new, base. Every run started at 34 C battery. Lowest MemAvailable in GB:

| | Base run 1 | Base run 2 | New run 1 | New run 2 |
|---|---|---|---|---|
| Before the load | 10.96 | 10.71 | 10.66 | 10.94 |
| First load with the check | 5.14 | 5.23 | 7.54 | 7.78 |
| Later load | 5.25 | 5.27 | 7.61 | 7.79 |
| 1,864-token prompt | 5.09 | 5.09 | 7.40 | 7.60 |
| 160-token reply | 4.92 | 5.14 | 7.40 | 7.67 |
| **Lowest of the whole run** | **4.70** | **4.69** | **7.23** | **7.43** |
| Lowest free swap | 11.60 | 11.32 | 11.70 | 11.21 |
| Engine, private / file memory, loaded | 2.99 / 0.10 | same | 0.20 / 2.90 | same |
| Apps killed by Android | 19 (1.87 GB) | 24 (2.46 GB) | 2 | 0 |
| Engine killed, guard trips | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

All killed apps were idle in the background (adj above 200). Names, adj and sizes: [mem-table.txt](logs/mem-table.txt).

Engine adj: 0 with its own screen in front, 50 while the chat app runs a job, 50 to 100 when that chat app is idle, 200 behind Settings or the home screen.

## 2. Text: same as before

Next-token test from slice S1, new code, 64 positions per S1 prompt. Run from a shell with the app's native code, not in the app.

| Prompt | NPU top choice differs from the CPU's | Largest score gap |
|---|---|---|
| check-long (S1) | 2 of 64 | 0.032 |
| python (S1) | 0 of 64 | 0.000 |
| history (S1) | 1 of 64 | 0.039 |
| 1,872-token prompt (not in S1) | 0 of 64 | 0.000 |
| **All** | **3 of 256** | 0.039 |

The three S1 prompts give the same counts S1 recorded with the private copy. Where they differ, the CPU's word was the NPU's 2nd choice. The pass margin is 1.0. Log: [core-new-summary.txt](logs/agree/core-new-summary.txt).

In the app, every completed reply to the same request is byte-identical between base and new. That covers 8 kinds of request in the first round (E4B on NPU and CPU, 26B) and the replies of both burst tests.

## 3. Speed: same replies, faster loads

517-token prompt, 256-token reply. Three runs per build, taken in turn, each started at 34.0 C.

| | Base | New |
|---|---|---|
| Prompt, tokens per second | 73.19, 73.47, 73.19 | 73.67, 73.62, 73.54 |
| Reply, tokens per second | 14.80, 14.79, 14.73 | 14.77, 14.77, 14.73 |
| Load, file already in memory (s) | 2.86, 3.13, 3.14 | 1.89, 1.87, 1.90 |
| Load, file dropped from memory (s) | 4.54, 4.43, 5.05 | 3.16, 3.22, 3.27 |

Both builds reply slower than the 15.6 that S1 recorded. That run had a different setup, so compare the two columns only.
Table: [speed-table.txt](logs/speed-table.txt).

## 4. With other apps taking memory

### 4a. Another process holds 4 GiB: no crawl, fewer kills

Order: new, base, base, new. Start 34 C. First load with the check, 1,864-token prompt, 256-token reply.

| | Base run 1 | Base run 2 | New run 1 | New run 2 |
|---|---|---|---|---|
| Lowest MemAvailable (GB) | 1.04 | 1.30 | 4.03 | 4.13 |
| Prompt, tokens per second | 63.6 | 66.3 | 66.4 | 66.3 |
| Reply, tokens per second | 13.98 | 13.97 | 14.22 | 14.23 |
| Longest wait between two tokens (ms) | 93 | 86 | 103 | 86 |
| Major faults (a page had to be fetched): load / prompt / reply | 1,906 / 3,714 / 463 | 193 / 36 / 0 | 355 / 18 / 5 | 241 / 59 / 4 |
| Apps killed by Android | 108 | 36 | 36 | 34 |
| Engine killed, guard trips | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

Both builds still lose apps here, including the keyboard. In base run 1 the home screen app was killed too.
In the new build no app was killed after the load. Its kills came while the filler took its 4 GiB or during the check, nearly all in the check's CPU half, which this change does not touch. Base also lost 52 and 4 apps while it worked on the request. Table: [pressure-table.txt](logs/pressure-table.txt).

A major fault is not always a read from flash. Base's 3,714 are mostly swapped memory coming back: 2.46 GB of its engine was in swap.
This filler mostly did **not** push the tables out: 83 % and 93 % were still in memory after the reply. So 4a says little about dropped tables.
Tables really were pushed out during a reply in 4c (new run 3: engine file memory 2.88 to 0.21 GB, 592 major faults, 13.38 tokens per second) and in burst test 1 (2.91 to 0.76 GB in the lowest run, 13.55).

### 4b. Tables out of memory at the start: 5 to 9 % slower replies, no crawl

First a slow filler pushed the tables out, with the engine alive. 0 % were in memory when the job began (24 % in one of the four).
During the job a script asked Android every 0.3 s to drop the file from its cache.
**That call cannot drop a page the engine has mapped and already read.** So this measures the first read of each table row, not rows pushed out again and again. For that, see 4c, new run 3.
Part of the slowdown may come from the script itself.

| New build, two runs | Tables dropped | Same request, calm |
|---|---|---|
| 517-token prompt, tokens per second | 68.1, 66.8 | 73.3, 73.4 |
| its 256-token reply | 13.59, 13.83 | 14.59, 14.53 |
| longest wait between two tokens (ms) | 155, 116 | - |
| major faults: prompt / reply | 1,069 / 147 and 2,073 / 43 | - |
| 1,864-token prompt, tokens per second | 60.3, 60.9 | 63.6, 63.9 |
| its 160-token reply | 12.74, 12.70 | 14.01, 13.96 |
| longest wait between two tokens (ms) | 130, 131 | - |
| major faults: prompt / reply | 2,294 / 175 and 1,213 / 168 | - |

Why there is no crawl: a token needs one row from each table, a few flash reads. The layers, which every token needs in full, are in NPU memory.
The 1,864-token reply lost about 9 %, the largest loss. Table: [cold-table.txt](logs/cold-table.txt).

### 4c. Another app grows step by step until 1.1 GB is left

256 MiB every 0.4 s. Three runs per build, each once with the engine idle and once during a reply.

| | Base | New |
|---|---|---|
| Taken by the other app at the end (MiB) | 4,352 to 4,608 | 7,424 in all 6 |
| Engine killed by Android | 0 of 6 | 0 of 6 |
| Reply, tokens per second | 14.41, 14.42, and one reply **cancelled by the guard** after 151 tokens | 14.08, 14.13, 13.38 |
| Longest wait between two tokens (ms) | 83, 84, 83 | 134, 108, 239 |
| Guard trips per run | 1, 0, 2 | 0, 0, 1 |

The runs started at up to 38 C, not at a fixed 34 C. Table: [ramp-table.txt](logs/ramp-table.txt).

### 4d. The engine in the background, first round: not a like-for-like comparison

Use the idle rows of the two deciding tests instead. These runs were unfair to the new build:

- demo-chat resends its last request when Android restarts it. So the new build had a chat job running when the grab began in **4 of 5** growing-app runs and 5 of 6 same-amount runs. Base had none.
- The kill priority was not fixed: adj 50 or 200 when the grab began.

**Another app grows until 1.1 GB is left:**

| | Base | New |
|---|---|---|
| Lost its model | 2 of 5: one guard unload, one kill | **4 of 5: three kills, one guard unload** |
| Other app had taken (MiB) | 4,096 to 4,608 | 6,656 to 7,424 |
| MemAvailable at the kill (GB) | 5.22, about 7 s **after** the test, while my script re-read the model file | 1.36, 0.89, 1.49 |
| Engine adj at the kill | 200 | 200 |

One of the new build's kills came under the guard's 1.0 GB, two above it. Free memory was 0.01 GB each time.

**The same amount, 5, 6 or 7 GiB in one go, twice each:**

| | Base | New |
|---|---|---|
| Fit | In none of 6 runs. MemAvailable fell to 0 to 0.4 GB and my 500 MB stop ended the filler | In all 6 |
| Lost its model | 2 of 6, killed at **adj 50**, reason `system processes are being throttled` | 0 of 6 |
| Lowest MemAvailable (GB) | 0 to 0.4 | 2.7 to 3.0 / 2.0 to 2.1 / 1.0 |
| Apps killed in all 6 | 189 (51 at adj 200 or lower) | 77 |

After a lost model, the next use loads it again (about 2 to 3 s) and reads the chat from the start.
Tables: [background-table.txt](logs/background-table.txt), [same-table.txt](logs/same-table.txt), [engine-kills.txt](logs/engine-kills.txt).

## 5. Models this change must not touch

Both load with `mmap` in base and in new. The app's memory map shows the same mapped size in both builds: 13,722 MiB for 26B and 4,900 MiB for E4B on the CPU setting. The load mode comes from the shell driver ([loadmode.txt](logs/paths/loadmode.txt)), because the app log does not print it for these loads.

517-token prompt. Three runs per build, each started at 34 C.

| | Base | New |
|---|---|---|
| 26B load (s) | 3.53, 3.22, 3.44 | 3.42, 3.38, 3.58 |
| 26B prompt, first request, tokens per second | 31.99, 32.14, 32.38 | 32.37, 31.91, 32.34 |
| 26B prompt, second request | 37.10, 36.64, 37.04 | 33.49, 36.55, 37.01 |
| 26B 64-token reply, first request | 6.97, 7.50, 7.88 | 7.86, 7.71, 7.75 |
| 26B 64-token reply, second request | 8.34, 7.97, 8.41 | 7.86, 8.25, 8.28 |
| E4B on CPU, load (s) | 1.94, 2.34, 2.42 | 2.33, 2.31, 2.15 |
| E4B on CPU, prompt | 121.2, 125.3, 117.9 | 126.6, 116.5, 112.6 |
| E4B on CPU, 128-token reply | 11.29, 11.96, 11.10 | 12.00, 11.01, 10.97 |

An earlier 26B series showed the new build 1 to 7 % slower on the prompt (29.9 to 31.7 against 32.0 to 32.2). I repeated 26B alone, which is the table above, and the gap was gone apart from one new run (33.49 on the second request).
So I read it as run-to-run noise. The 26B load arguments are the same in both builds.
Tables: [moe26-table.txt](logs/moe26-table.txt), [paths-table.txt](logs/paths-table.txt), and the `.txt` logs in `logs/moe26/` and `logs/paths/`.

## 6. Screens (new build)

| Screen | What it shows |
|---|---|
| [1-engine-checking.png](screens/1-engine-checking.png) | First load, check running its CPU half |
| [2-engine-npu-after-check.png](screens/2-engine-npu-after-check.png) | E4B on the NPU, `2730 mapped from the file`, check passed in 13.2 s, 7.36 GB available |
| [3-demo-chat-reply.png](screens/3-demo-chat-reply.png) | A normal reply in demo-chat: 110 tokens at 15.60 tokens per second |
| [5-engine-after-burst-round.png](screens/5-engine-after-burst-round.png), [6-demo-chat-after-burst-round.png](screens/6-demo-chat-after-burst-round.png) | The same after the 64 bursts: check passed in 11.0 s, normal reply at 15.71 tokens per second |
| [7-engine-after-fast-burst-round.png](screens/7-engine-after-fast-burst-round.png), [8-demo-chat-after-fast-burst-round.png](screens/8-demo-chat-after-fast-burst-round.png) | The same after test 2: check passed in 12.0 s, normal reply at 15.52 tokens per second |
| [4-engine-after-reply.png](screens/4-engine-after-reply.png) | Engine after the reply, 7.14 GB available |

## Decisions

| Question | Finding | Decision |
|---|---|---|
| Fail the load when the tables are not mapped? | The text is still right. Only memory is lost, and the guard still watches it. | Warning in the log, no failure |
| Does the loader read the whole 5.2 GB first? | Yes. File memory peaks at 5.1 GB for a moment. Those pages can be dropped, and base also reads the whole file through the same cache. With 4 GiB taken by the filler, Android killed 0 and 2 apps during the NPU half of the new build's check. Base: 24 and 4. | Leave it |
| Do the layers' file pages stay mapped after the copy to the NPU? | No. llama.cpp already unmaps them. 2,730 MiB stay mapped: the tables only. | Nothing to add |
| Does the first-load check ever hold both copies? | No. Between the CPU half and the NPU half the engine is down to 0.19 GB private. It passed every time: new 11.0 to 13.9 s, base 13.5 to 16.8 s. The slow end is with the 4 GiB filler. | Unchanged |
| Load rule: file size + 1.5 GB (6.65 GB) free | About 2 GB stricter than the NPU load now needs. It refuses too early, never too late, and the check's CPU half still needs private memory. | Unchanged. Possible follow-up |
| Memory guard: stop under 1.0 GB MemAvailable | It watches available memory, but Android kills on free memory. So Android can act first. It did so at 3.5 to 6.3 GB available in the first round, once mid-reply. A higher limit would not have caught those kills. | Unchanged. See the two options under the deciding tests |
| 12 GB phones | Not tested. No such phone here. | Still opt-in |

## Limits

- One phone. 8 runs per cell in the deciding tests, two to six elsewhere.
- A process that only takes memory stood in for "another app".
- If someone overwrites or shortens the model file while it is mapped, the engine can crash or give wrong text. CPU and 26B loads already had this risk. Unload first, or copy to a new name and rename.
- The text test ran from a shell and did not wait for a fixed start temperature.
- The first memory runs were thrown away: the script overwrote its own files, and the check was skipped because an earlier pass was remembered.
- Reply timing per token comes from a chat app with extra logging ([demo-chat-token-times.patch](scripts/demo-chat-token-times.patch)). It is not part of the change.

## Safety

A sampler on the phone stops everything at 45.0 C battery, or when MemAvailable stays under 500 MB for 1 s. The heat stop never fired.
The memory stop fired 6 times, all in the base half of "same amount taken" (4d). Neither stop fired in the two burst tests.

## Repeat it

0. The deciding tests: `FULL=folder scripts/burst.sh prep`, then `scripts/burst.sh all` (about an hour). For test 2 set `FAST=1` too. Then `scripts/burst-table.py` and `scripts/burst-pids.py` on the runs in `logs/burst/` or `logs/burst-fast/`.
1. Build the engine app from `d1e5cb47` (`base.apk`) and from this branch (`new.apk`), and demo-chat with the patch (`chat.apk`). Put them in one folder.
2. `export APKS=that folder ANDROID_SERIAL=your phone`, then `scripts/build-tools.sh`.
3. Memory `scripts/mem.sh new 1`, 4 GiB `scripts/pressure.sh`, dropped tables `scripts/cold.sh new 1`, growing app `scripts/ramp.sh new 1`, background `scripts/background.sh new`, speed `scripts/speed.sh`, other models `scripts/paths.sh`. Each script's first lines give its arguments.
4. `scripts/table.py logs/mem/new-r1` prints the table for a run.

Full phone logs are not in this public folder because they list every app on the phone. The `.log.gz` files hold the lines the tables use.
