# E4B on the NPU: map the embedding tables from the file instead of copying them

**Answer: it works. Keep it.** With this change, Gemma 4 E4B on the phone's neural chip leaves about **2.5 GB more memory available** while it is loaded.
Speed and text did not change. Loads take about 1.2 s less. The feared slow case ("1 word in 80 s") did not occur in any run.

**One cost:** the engine can still be killed while it sits in the background, if another app takes about 7 GB. The app's own memory guard does not always act first (section 4d).
The old build ran out sooner, at about 4.5 GB.

All runs: Phone 3 (Nothing Phone (3), 16 GB), 2026-12-22, in the real app unless a section says otherwise.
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
| Private memory after the load | 2,850 MiB | 131 MiB |
| Result | `error: only 0 MiB ...`, exit 1 | exit 0 |

Logs: [test-before.txt](logs/test-before.txt), [test-after.txt](logs/test-after.txt).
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
| check-long | 2 of 64 | 0.032 |
| python | 0 of 64 | 0 |
| history | 1 of 64 | 0.039 |
| 1,872-token prompt | 3 of 256 | the CPU's word was always the NPU's 2nd choice |

These are the same counts S1 recorded with the private copy. The pass margin is 1.0. Log: [core-new-summary.txt](logs/agree/core-new-summary.txt).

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
| Reads from flash (major faults): load / prompt / reply | 1,906 / 3,714 / 463 | 193 / 36 / 0 | 355 / 18 / 5 | 241 / 59 / 4 |
| Apps killed by Android | 108 | 36 | 36 | 34 |
| Engine killed, guard trips | 0, 0 | 0, 0 | 0, 0 | 0, 0 |

Both builds still lose apps here, including the keyboard. In base run 1 the home screen app was killed too.
In the new build no app was killed after the load. Its kills came while the filler took its 4 GiB or during the check, nearly all in the check's CPU half, which this change does not touch. Base also lost 52 and 4 apps while it worked on the request. Table: [pressure-table.txt](logs/pressure-table.txt).

### 4b. Tables really dropped from memory: 5 to 9 % slower replies, no crawl

This is the worst case for mapping. A script dropped the file from memory every 0.3 s for the whole job, with the engine alive.
Before each job 0 % of the tables were in memory (24 % in one of the four).

| New build, two runs | Tables dropped | Same request, calm |
|---|---|---|
| 517-token prompt, tokens per second | 68.1, 66.8 | 73.3, 73.4 |
| its 256-token reply | 13.59, 13.83 | 14.59, 14.53 |
| longest wait between two tokens (ms) | 155, 116 | - |
| reads from flash: prompt / reply | 1,069 / 147 and 2,073 / 43 | - |
| 1,864-token prompt, tokens per second | 60.3, 60.9 | 63.6, 63.9 |
| its 160-token reply | 12.74, 12.70 | 14.01, 13.96 |
| longest wait between two tokens (ms) | 130, 131 | - |
| reads from flash: prompt / reply | 2,294 / 175 and 1,213 / 168 | - |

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

### 4d. The engine in the background (adj 200): the weak spot

The model is loaded and idle. The home screen is in front and two other apps were opened since. Another app grows until 1.1 GB is left. Android gave the engine adj 50 or 200 as the test began, and 200 at every kill.

| | Base | New |
|---|---|---|
| Other app had taken (MiB) when it ended | 4,096 to 4,608 | 6,912 to 7,424 |
| Engine lost its model | 2 of 5 (one kill, one guard unload, both just after the test) | **3 of 5, all killed by Android** |
| MemAvailable at the kill | not measured, the kill came after the test | 1.1 to 1.5 GB, so above the guard's 1.0 GB |

After a kill, the next use must load the model again (about 2 to 3 s) and read the chat again from the start.

The same amount taken from both builds, in one go, twice each:

| Taken | Base | New |
|---|---|---|
| 5, 6 and 7 GiB | Did not fit in any of 6 runs: MemAvailable fell to 0 to 0.4 GB and my 500 MB safety stop ended the test. Android killed the engine in 2 of 6 | Fit in all 6, model still loaded in all 6 |
| Lowest MemAvailable | 0 to 0.4 GB | 2.7 to 3.0 / 2.0 to 2.1 / 1.0 to 1.1 GB |
| Apps killed in all 6 | 189 (51 at adj 200 or lower) | 77 |

Tables: [background-table.txt](logs/background-table.txt), [same-table.txt](logs/same-table.txt).

### 4e. Runs that do not compare the builds fairly

- **squeeze**: a filler that aimed for 1.2 GB available. Mapped tables count as available, so it took about 10 GB from the new build and about 4 GB from base at first. Both builds had runs where Android killed the engine (base 1 of 2, new 1 of 2, twice in that run).
- **burst10g**: my first try at dropping the tables. It took 10 to 11 GB at once and Android killed the new build's engine twice in both runs. Section 4b replaced it.

They are kept as evidence that taking about 10 GB does kill the engine: [squeeze-table.txt](logs/squeeze-table.txt), [burst10g-table.txt](logs/burst10g-table.txt).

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
| [4-engine-after-reply.png](screens/4-engine-after-reply.png) | Engine after the reply, 7.14 GB available |

## Decisions

| Question | Finding | Decision |
|---|---|---|
| Fail the load when the tables are not mapped? | The text is still right. Only memory is lost, and the guard still watches it. | Warning in the log, no failure |
| Does the loader read the whole 5.2 GB first? | Yes. File memory peaks at 5.1 GB for a moment. Those pages can be dropped, and base also reads the whole file through the same cache. With 4 GiB taken by the filler, Android killed 0 and 2 apps during the NPU half of the new build's check. Base: 24 and 4. | Leave it |
| Do the layers' file pages stay mapped after the copy to the NPU? | No. llama.cpp already unmaps them. 2,730 MiB stay mapped: the tables only. | Nothing to add |
| Does the first-load check ever hold both copies? | No. Between the CPU half and the NPU half the engine is down to 0.19 GB private. It passed every time, in 11.7 to 13.2 s (base 13.5 s). | Unchanged |
| Load rule: file size + 1.5 GB (6.65 GB) free | About 2 GB stricter than the NPU load now needs. It refuses too early, never too late, and the check's CPU half still needs private memory. | Unchanged. Possible follow-up |
| Memory guard: stop under 1.0 GB MemAvailable | Fine on screen. In the background Android can act first, at 1.1 to 1.5 GB (section 4d). A higher limit would unload a model that still works. | Unchanged. Follow-up: a higher limit only while in the background |
| 12 GB phones | Not tested. No such phone here. | Still opt-in |

## Limits

- One phone. Two or three runs per case, five for the background case.
- A process that only takes memory stood in for "another app".
- If someone overwrites or shortens the model file while it is mapped, the engine crashes. CPU and 26B loads already had this risk.
- The text test ran from a shell and did not wait for a fixed start temperature.
- The first memory runs were thrown away: the script overwrote its own files, and the check was skipped because an earlier pass was remembered.
- Reply timing per token comes from a chat app with extra logging ([demo-chat-token-times.patch](scripts/demo-chat-token-times.patch)). It is not part of the change.

## Safety

A sampler on the phone stops everything at 45.0 C battery, or when MemAvailable stays under 500 MB for 1 s. The heat stop never fired.
The memory stop fired 6 times, all in the base half of "same amount taken" (4d).

## Repeat it

1. Build the engine app from `d1e5cb47` (`base.apk`) and from this branch (`new.apk`), and demo-chat with the patch (`chat.apk`). Put them in one folder.
2. `export APKS=that folder ANDROID_SERIAL=your phone`, then `scripts/build-tools.sh`.
3. Memory `scripts/mem.sh new 1`, 4 GiB `scripts/pressure.sh`, dropped tables `scripts/cold.sh new 1`, growing app `scripts/ramp.sh new 1`, background `scripts/background.sh new`, speed `scripts/speed.sh`, other models `scripts/paths.sh`. Each script's first lines give its arguments.
4. `scripts/table.py logs/mem/new-r1` prints the table for a run.

Full phone logs are not in this public folder because they list every app on the phone. The `.log.gz` files hold the lines the tables use.
