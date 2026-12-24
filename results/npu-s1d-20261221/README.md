# NPU-S1 slice D: measurements on Phone 3 (E4B, CPU vs NPU)

Phone: Nothing Phone (3), SM8735, Hexagon V73, 16 GB. Model: `gemma-4-E4B_q4_0-it.gguf`.
Build: commit `33403a1d` (branch `t3/npu-s1-c2`), debug APK built here with `android/build-native.sh` + `gradlew`, llama.cpp from the local branch `t3/npu-s1-c2-llama` (checked out detached). No engine code was changed.
All runs: 2026-12-21. The phone was on the charger (the battery test was not run, see the last section).

## Headline numbers

| What | CPU | NPU |
|---|---|---|
| Prompt reading, 517-token prompt, in the app (mean of 3) | **126.8 tok/s** (134.5, 125.5, 120.3) | **73.8 tok/s** (73.7, 73.8, 73.8) |
| Reply, 256 tokens, in the app (mean of 3) | **11.4 tok/s** (12.0, 11.2, 10.9) | **15.6 tok/s** (15.6, 15.6, 15.5) |
| Prompt + reply together (517 in, 256 out) | about 26.6 s | about 23.5 s |
| First load, plain (mean of 3) | **3.0 s** (3.1, 3.1, 2.7) | 3.8 s with the check already passed (3.9, 3.7, 3.8) |
| First load with the NPU check (mean of 3) | n/a | **12.7 s** (12.2, 13.3, 12.8); the check itself 12.2 to 13.2 s |
| Same next word as the CPU, 3 prompts × 64 words | n/a | **189 of 192** positions are the NPU's top choice; the 3 others are within **0.039** logits; same for `MM_X4=1` |
| Perplexity, wikitext-2 test, first 24,576 tokens | **28.8129 ± 0.9825** | **28.7418 ± 0.9793** (−0.25 %); `MM_X4=1`: identical |
| 4 GiB held by another process (about a 12 GB phone) | n/a | check + reply **worked**, nobody important killed, but 27 cached apps killed and free memory fell to 1.09 GB |
| 5 GiB held | n/a | the app **refused to load** ("does not fit"); nothing killed |

In words: the NPU writes replies 37 % faster and reads the prompt 42 % slower. For this 517-in, 256-out job the NPU is about 12 % quicker overall.
CPU speed falls as the phone warms (reply 12.0 → 10.9 tok/s over 3 runs, each started at battery ≤ 33 °C); the NPU stayed flat.

## Words used here

- **Gap:** the NPU's top score minus its score for the CPU's word. Gap 0 means the NPU's own top choice is the CPU's word.
- **Perplexity (PPL):** how surprised the model is by real text. Lower is better. It uses the whole score list at every position, so it shows small number errors that "same word" checks miss.
- **Held memory:** a small program that takes 4 GiB or 5 GiB of RAM, fills it with random data and sleeps, so the phone has that much less free memory.
- **MemAvailable:** what Linux says it can still give out, in kB, from `/proc/meminfo`.

## 1. Speed in the real app

Method: `scripts/speed.sh cpu|npu 3`. It sets Neural chip CPU (or Auto, which picks the NPU here) with the `dense_device` hook, loads, runs one untimed warm-up reply, then three timed replies through the demo-chat app (the engine service, the path other apps use). Each reply: raw prompt `bench/prompts/q-tides.txt` (517 tokens), `max_tokens 256`, temperature 0, conversation reset. Before each timed run the script waits until the battery is ≤ 33.0 °C. Logs: [speed/](speed/) (`cpu-r1.log` … `npu-r3.log`, one `job N done` line each; every reply produced 256 tokens).

| Run | Start temp | Prompt tok/s | Reply tok/s | Battery at end |
|---|---|---|---|---|
| CPU 1 | 30.0 | 134.53 | 12.03 | 30 |
| CPU 2 | 30.0 | 125.48 | 11.20 | 33 |
| CPU 3 | 33.0 | 120.25 | 10.93 | 34 |
| NPU 1 | 33.0 (waited from 36) | 73.74 | 15.59 | 34 |
| NPU 2 | 33.0 (waited from 34) | 73.75 | 15.63 | 33 |
| NPU 3 | 33.0 | 73.78 | 15.47 | 35 |

The cool-down only guards the start. The phone heats during a run; CPU runs slow down with that, NPU runs do not.

Load times (`scripts/loadtest.sh`, logs `speed/load-*.log`), all cooled, model file in the page cache, unload before each:

| Load | 1 | 2 | 3 | Mean |
|---|---|---|---|---|
| Neural chip CPU | 3083 ms | 3095 ms | 2713 ms | 2964 ms |
| Auto, check cleared (CPU reference + NPU load + NPU scores) | 12184 ms | 13246 ms | 12777 ms | 12736 ms |
| Auto, check already passed (NPU load only) | 3910 ms | 3705 ms | 3801 ms | 3805 ms |

Parts of the three checks: CPU reference 5249 / 6319 / 5654 ms, NPU load 3497 / 3442 / 3625 ms, NPU scores 3407 / 3470 / 3477 ms. All three passed with max gap 0.000 at 16 of 16 positions. The slice C fix round measured 12.9 to 14.4 s; this matches. The check runs once per phone + model + app build.
An explicit Neural chip: NPU still runs the check the first time (12.0 s in the screenshot run), because the check is per key, not per setting.

## 2. Same next word as the CPU (3 prompts)

Method: `scripts/agree.sh x2|x4 64` runs `moeflash-core-test --check 64` (the code the app's first-load check uses): CPU writes 64 words greedily, then the NPU scores the same words teacher-forced (the prompt in one batch, then one decode step per word). `x4` sets `GGML_HEXAGON_MM_X4=1` (4-row kernel). Prompts: the app's own 189-token check chat, a Python question, a history question ([text/prompts](text/prompts/)). Per-position lines: `text/x2/*.err.gz`, `text/x4/*.err.gz`; table made by `scripts/agree-summary.py` → [text/summary.txt](text/summary.txt).

| Kernel | Prompt | Positions | CPU word not NPU's top | of those in the first 16 | Outside NPU top 3 | Ties | Largest gap | Positions (gap, CPU id → NPU id) |
|---|---|---|---|---|---|---|---|---|
| default | check chat (189 tok) | 64 | 2 | 0 | 0 | 0 | 0.032 | 31 (0.032, 13757→2634), 61 (0.005, 3730→29892) |
| default | python | 64 | 0 | 0 | 0 | 0 | 0.000 | none |
| default | history | 64 | 1 | 0 | 0 | 0 | 0.039 | 17 (0.039, 33011→69114) |
| `MM_X4=1` | check chat | 64 | 2 | 0 | 0 | 0 | 0.032 | same two positions |
| `MM_X4=1` | python | 64 | 0 | 0 | 0 | 0 | 0.000 | none |
| `MM_X4=1` | history | 64 | 1 | 0 | 0 | 0 | 0.039 | same one position |

All 192 positions: 3 are not the NPU's top choice (1.6 %), all in the one-word decode steps, none inside the 16 words the app checks, none outside the NPU's top 3, no ties, largest gap 0.039. The default kernel and `MM_X4=1` give the same numbers at every position. The slice C fix round measured the same level (3 of 512 off, largest 0.103). The broken NPU (HMX on) was 20 or more.

## 3. Quality: perplexity

Method: `scripts/ppl.sh cpu|npu|npu-x4 48`. `llama-perplexity` built for Android from the same patched llama.cpp tree (Hexagon backend on, no OpenCL, same ARM flags as the engine, `build/android-ppl`), file `wiki.test.raw` (wikitext-2-raw test, public), `-c 512 --chunks 48` = 48 × 512 = 24,576 tokens, 6 threads. Same file, same `-c`, same chunks for all runs.
CPU: `-dev none -ngl 0`. NPU: `-dev HTP0 -ngl 99 --no-host`, `GGML_HEXAGON_NHMX=0` (as the engine runs it). Output: [ppl/](ppl/).

| Run | PPL | Seconds per pass (4 chunks) |
|---|---|---|
| CPU | **28.8129 ± 0.98251** | 27.4 |
| NPU | **28.7418 ± 0.97934** | 45.2 |
| NPU, `MM_X4=1` | 28.7418 ± 0.97934 (identical to the digit) | 48.3 |

Relative difference NPU vs CPU: (28.7418 − 28.8129) / 28.8129 = **−0.25 %**, about 0.07 of one standard error's size (the error bar is ±3.4 %). So the NPU does not lose quality on this text. The absolute value (28.8) is high because this is a chat-tuned Q4_0 model on raw wiki text with a 512-token window; only the comparison matters.
This used `llama-perplexity`, not the engine path. The engine path was checked by item 2.

## 4. Memory pressure at 12 GB levels (4 GiB and 5 GiB held)

**Outcome (2026-12-21):** because of the thin margin below, the user made the NPU opt-in on 12 GB phones: Auto picks the CPU there, and the Neural chip: NPU setting still works after a passed check. See results/npu-s1c-20261221/opt-in-12gb.

**What this tests, plainly:** Phone 3 still reports 16 GB MemTotal, so Auto still chooses by the 16 GB number. This is a test of memory pressure at 12 GB levels with the NPU loaded. It does not test the tier decision (the app's JVM tests do that).

Method: `scripts/memtest.sh 4|5` (the filler is [scripts/memfill.c](scripts/memfill.c), built with the NDK, run on the phone from `/data/local/tmp/gemma/npu-s1d`). It sets Auto, clears the check, unloads, waits for the battery to cool, starts a sampler on the phone (once a second: MemAvailable, swap, RSS and peak RSS of the engine app, whether the engine app, filler and chat app exist), starts `adb logcat -b all`, then starts the filler (random data, kept hot, `mlock` is not allowed for the shell user, swap did not take it: the filler's own RSS stayed at 4196 MB / 5246 MB). Then Load (first-load check: CPU step, then NPU), then a 256-token reply through demo-chat. Files: `mem/4g-*`, `mem/5g-*`.

MemAvailable did really drop: 11.15 → 7.04 GB (4 GiB) and 11.12 → 5.84 GB (5 GiB).

### 4 GiB held

| Moment | MemAvailable | Engine app RSS |
|---|---|---|
| Before the filler | 11.15 GB | 0.15 GB |
| Filler resident | 7.04 GB | 0.15 GB |
| First-load check, CPU step (model mapped from file) | low point about 4.2 GB | **peak 7.17 GB** |
| NPU loaded, check passed (PASS in 15.3 s: CPU reference 7.5 s, NPU load 4.3 s, scores 3.5 s; max gap 0.000, 16 of 16) | 1.78 GB | 3.08 GB |
| During the 256-token reply (prompt 71.1 tok/s, reply 14.6 tok/s) | falls from 1.53 to **1.09 GB** | 2.73 GB |
| After the reply | 1.10 GB | 2.73 GB |
| Filler killed (4 s later) | 5.28 GB, then back to 8.7 to 11 GB | |

- **Engine app: not killed** (one pid, 659 samples). **Filler: not killed** (same pid to the end).
- **Memory guard of the app: did not trip.** Its floor is 1.0 GB for 4 samples in a row; the lowest sample was 1.088 GB, so **87 MB of margin**. The load guard (file size 5154 MB + 1500 MB headroom = 6.65 GB needed) passed at 7.04 GB.
- **lmkd killed 27 background processes** during the test ([mem/4g-kills.txt](mem/4g-kills.txt), with oom_score_adj, size and the reason lmkd gave; other apps' names replaced by `<app>`). They were cached background apps (adj 200 to 965). 15 were killed in one burst at 22:49:47, during the CPU step of the check, when the engine's RSS went to 7.17 GB. Some of them started again and were killed again. **The demo-chat client (`dev.moeflash.demo.chat`, adj 801) was one of them**; the next reply intent started it again.
- Nothing else I could see died: `am_proc_died` has 27 entries, none for the engine or the filler.
- The app's own log has no "memory guard" line and no load error.

### 5 GiB held

- MemAvailable with the filler: 5.84 GB. The app refused the load, cleanly: `IllegalStateException: dense model gemma-4-E4B_q4_0-it (5154 MB) does not fit: MemAvailable 5840 MB` (rule in `EngineHost.loadNow`: file size + 1.5 GB headroom must be ≤ MemAvailable). The reply job failed with the same message.
- **Killed: nothing.** 0 lmkd kills in the log, engine and filler alive, MemAvailable stayed at 5.84 to 5.99 GB.
- So the first-load check, the NPU and the reply were **not run** at 5 GiB. Whether the NPU path would fit at 5 GiB is not known; the 4 GiB run left only 87 MB above the guard floor, so it likely would not.
- The `VmHWM 7170328` line in `5g-summary.txt` is left over from the 4 GiB run (same engine process).

Notes on the files: `mem/4g-sampler.log` starts at 22:33, because an earlier attempt of the same script hung and left its sampler running; the run itself is 22:49:14 to 22:50:45. `*-logcat-filtered.txt.gz` keeps the engine app's own lines and the memory-kill lines from `logcat -b all`, with other apps' names replaced by `<app>`. The "kill lines" section at the end of `4g-summary.txt` is a loose grep and mostly shows lmkd "Not killing" poll lines; use `4g-kills.txt`.

## 5. Override screenshots (Neural chip: CPU and NPU)

Made with `scripts/app.sh` (set the chip with the `dense_device` hook, Load, type the prompt, tap Generate). Same prompt for both: "Explain in three sentences how a rainbow forms."

| Setting | Screenshot | Result |
|---|---|---|
| CPU | [screens/cpu-gen.png](screens/cpu-gen.png) ("Neural chip: CPU (auto here: NPU, 16 GB, V73)", "loaded model: CPU (CPU setting)") | 56 tokens, 14.01 tok/s reply, 100.4 tok/s prompt; log [screens/cpu-gen.log](screens/cpu-gen.log) |
| NPU | [screens/npu-gen.png](screens/npu-gen.png) ("Neural chip: NPU", "loaded model: NPU (NPU setting, V73, check passed 2026-12-21)", "NPU check: passed … in 12.0 s … 16 of 16 positions, max gap 0.00") | 61 tokens, 16.54 tok/s reply, 64.3 tok/s prompt; log [screens/npu-gen.log](screens/npu-gen.log) |

Also in `screens/`: `cpu-1-loaded.png`, `npu-1-loaded.png` (status after load), `*-load.log`, and [final-state.png](screens/final-state.png) with [final-prefs.txt](screens/final-prefs.txt).

## 6. Battery

Not run this session: the user skipped it, because it needs the cable out.

## Things that were surprising

1. **At 4 GiB held the engine survived but only 87 MB above its own guard floor**, and lmkd cleared about 27 cached apps (and the chat client) to make room. The NPU path leaves less free memory than the CPU path: with the model loaded, MemAvailable was 5.2 GB on the NPU against 8.2 GB on the CPU at the same time, because the NPU model's 2.7 GB sit in DSP memory (not in the app's RSS) next to 2.7 GB of ordinary memory, while the CPU path's weights are file pages the kernel can drop. I did not run the CPU path under the filler, so I do not know whether it copes better.
2. **The first-load check's CPU step briefly maps the whole 5.15 GB file** (peak RSS 7.17 GB). That peak, not the NPU, caused the burst of kills.
3. **The load guard refuses at 5 GiB held (5.84 GB free) although the NPU path ran at 1.09 GB free in the 4 GiB run.** The rule (file size + 1.5 GB) is made for the CPU path. This is a design choice, not a bug, but it means a 12 GB phone with ~6 GB free gets "does not fit" for the NPU too.
4. **NPU prompt reading is slower than the CPU's** (73.8 vs 126.8 tok/s at 517 tokens), as in slice B. The NPU wins only on the reply.
5. **Reinstalling the engine APK took the bind permission away from demo-chat**: its first runs failed with "Not allowed to bind to service" and no job in the log. Reinstalling demo-chat fixed it. Any client app must be reinstalled after the engine app is.
6. **After setting the chip by adb, the screen button can still read "Neural chip: Auto"** (see `npu-gen.png`) while the status lines above it are right. The button text is not refreshed by the hook. Likewise the model-path text box still shows the old path after `model_path ''` (the stored setting is empty, see `final-prefs.txt`).

## Not done or limits

- Speed numbers are from the app path with the model already loaded and a warm-up reply first. Three runs per side is small; the CPU spread (120 to 135 prompt) is thermal.
- The perplexity is on the first 24,576 tokens of wikitext-2 only (not the whole file; the whole file would take over 1 h per run on the CPU).
- The 12 GB test used one filler design (anonymous memory, kept hot) and no other foreground apps. Real phones also have apps open that the kernel can swap, so a real 12 GB phone may behave differently.
- The first-load NPU check was not run at 5 GiB held, and the CPU path was not run under the filler.

## Phone state at the end

Neural chip Auto, no model loaded ("NOT LOADED"), `npu_check.xml` empty (check memory cleared), model path setting empty, debug hooks off, filler and sampler processes not running (checked with `pidof`). Files left on the phone: `/data/local/tmp/gemma/npu-s1d/` (binaries, wikitext, prompts, sampler logs).

## Repro

Scripts in [scripts/](scripts/): `common.sh` (cooling, adb helpers), `loadtest.sh`, `speed.sh`, `agree.sh`, `agree-summary.py`, `ppl.sh`, `memfill.c`, `sampler.sh`, `memtest.sh`, `app.sh`, `ui-find.py`.
Build (from a git worktree, because `scripts/apply-patches.sh` tries to clone there): `git -C third_party/llama.cpp checkout --detach t3/npu-s1-c2-llama`, copy `android/build/hexagon-sdk-min`, `android/build/hexagon-skel` and `third_party/opencl` from the slice C worktree (the skel stamps matched), then `android/build-native.sh` and `./gradlew :engine-service:assembleDebug`. `llama-perplexity`: cmake on `third_party/llama.cpp` with `-DGGML_HEXAGON=ON -DHEXAGON_SDK_ROOT=android/build/hexagon-sdk-min -DLLAMA_BUILD_TOOLS=ON -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+fp16`, target `llama-perplexity` (no Docker needed).
