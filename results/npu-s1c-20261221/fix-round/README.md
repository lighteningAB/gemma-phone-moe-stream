# NPU-S1 slice C, fix round: the check now tests what the NPU really does when it talks

**Result:** All 13 review findings are fixed (number 13 is documented, as asked, not fixed).
On Phone 3 the first-load check now also runs the NPU the way it runs during a reply, one word at a time. It still passes on the good NPU, with gap 0 at all 16 positions.
It still fails the broken NPU (HMX on) by 20 logits or more, and also on the one-word steps.
A crash during the check is now remembered: the app comes back on the CPU and says "NPU check crashed". It does not crash again.

**Check time now: 12.9 to 14.4 s** (4 passing runs). It was 8.0 to 9.0 s in slice C. The check runs once per phone + model + app build.

All runs: 2026-12-21, Phone 3 (Nothing Phone (3), SM8735, Hexagon V73, 16 GB), debug APK from branch `t3/npu-s1-c2`, model `/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf`.

## Words used here

- **Prompt batch:** the NPU reads many words in one go. This is how it reads your message.
- **Decode step:** the NPU handles one new word. This is how it writes a reply. It uses other code on the DSP (the one-row matrix kernel and the one-token attention path).
- **Logit:** the model's raw score for a word. **Gap** = (NPU's top score) − (NPU's score for the CPU's word). Gap 0 means the NPU agrees with the CPU.
- **Tie:** another word has exactly the same NPU score as the CPU's word. Example: a broken NPU that gives every word score 0 has 262,143 ties at every position.

## What the check does now

1. Load on the CPU. Write 16 words for a fixed 189-token chat (science notes, then "explain why the sky is blue") with greedy decoding.
2. Write a **pending** record to `npu_check`. If the app dies from here on, the record stays, and the next launch reads it as "check crashed".
3. Unload. Load on the NPU. Score the chat **in one prompt batch**, then feed the CPU's words back **one decode step at a time**: 15 steps at context 190 to 204.
4. **Pass** when every position has the CPU's word as the NPU's clear top choice: rank 0, no ties, first in the NPU's top list, and the top scores not all equal.
   A position that is not clear still passes when the CPU word is in the NPU's top 3, within 1.0 logit of the top, and not tied.
5. Replace the pending record with pass or fail.

**Why 189 tokens:** the NPU's attention code has a second one-token path ("split-KV"). It starts only when the context reaches 4 blocks of 64 tokens, which is 193 tokens or more.
At 189 tokens, steps 4 to 15 (context 193 to 204) run on that path, so the check covers it. A short chat would never reach it.

## Findings

| # | Finding | Status | How | Evidence |
|---|---|---|---|---|
| 1 | Check must run the NPU decode path | fixed | `moeflash_score`: prompt batch, then one-token decode steps, same rule at each step. Check chat is 189 tokens, so it crosses split-KV. | App run 1 (15 decode steps, gap 0); driver: 135 good decode rows all agree, 132 of 135 broken decode rows fail |
| 2 | Ties must not pass | fixed | Native code counts ties per row. Rank 0 needs `topIds[0] == cpuId`, 0 ties and top-1 strictly above top-K. Any tie fails, at any rank. | 8 new JVM tests: flat rows, ties, NaN only in the CPU word's logit, rank < 0, empty `topLogits`, arch gaps 74, 76-78, 80, 82-84 (72 is older, so also CPU) |
| 3 | Check version in the key | fixed | `CHECK_VERSION = 2` is the first item of the key (`check v2 n16 m1.0 k3 chat e3f7646e1b25; …`) | Key in [app/1-auto-load.log](app/1-auto-load.log) |
| 4 | OS build in the key | fixed | `Build.FINGERPRINT` and every partition fingerprint (odm, product, system, system_ext, vendor) | Same key line |
| 5 | A crash during the check must count as a fail | fixed | Pending record before the NPU load. A leftover pending record = "NPU check crashed" → CPU, shown in the status. Patch 0024: during an explicit idle release, a failing `htp_iface_stop` / `dspqueue_close` is logged, not an abort. | App run 3. The 0024 change is checked by reading the code only (a failing DSP stop could not be caused on purpose) |
| 6 | Refuse a wrong-chip NPU library | fixed | `npu_check` refuses when the backend's DSP version differs from the real one (real version capped at 85, as the backend caps it) | Code only: needs a backend whose own version query fails |
| 7 | Remember an NPU load failure | fixed | In-memory map `npuSessionCpu` keyed like the check. Cleared by app restart, an explicit Load, a settings change, Re-run check, or `npu_check clear`. | JVM test `sessionFallbackKeepsThisProcessOnTheCpu`; phone: not caused (NPU loads did not fail) |
| 8 | Separate a real fail from "no verdict" | fixed | Mismatch or crash → stored FAIL. Exception during the NPU part, or a CPU reference shorter than 8 words → CPU for this process only, nothing stored. | Code; JVM tests cover the plan order (crashed, failed, this-process fallback, pending) |
| 9 | Memory guard trip must stop the load | fixed | The guard is checked before each stage. A trip ends the load; no CPU fallback. | Code only (the guard did not trip on a 16 GB phone) |
| 10 | Validate token ids in `moeflash_score` | fixed | Every id must be in `[0, n_vocab)`, else "check: token id out of range" | Code only |
| 11 | Skel stamp must cover headers outside `htp/` | fixed | `hexagon-skel-stamp.sh` adds a `headers` line. It finds `htp/`'s includes outside `htp/` (now `src/ggml-common.h`, `include/ggml.h`) and stops with an error if it finds none. | Skels rebuilt, byte-identical to slice C, new stamps accepted by `build-native.sh` |
| 12 | adb `npu_check clear` through the worker | fixed | `requestClearChecks()` puts the clear on the worker queue, so it never runs during a check. Also new: clear now blanks the "NPU check: passed …" status line, which slice C left on screen. | [app/final-state.log](app/final-state.log), [app/final-state.png](app/final-state.png) |
| 13 | FastRPC hang | documented, not fixed | Comment in `EngineHost` init, and the limit below | — |

## Driver calibration (`moeflash-core-test --check`, 8 prompts + the app's chat)

| Run | Positions | Not the NPU's top choice | Outside the top 3 | With ties | Largest gap | Decode steps not top / outside top 3 |
|---|---|---|---|---|---|---|
| Good NPU, 16 words (what the app checks) | 144 | 0 | 0 | 0 | 0.000 | 0 / 0 of 135 |
| Good NPU, 64 words (stress) | 512 | 3 | 0 | 0 | 0.103 | 3 / 0 of 504 |
| Broken NPU (HMX on, wrong text) | 144 | 141 | 136 | 4 | 28.11 (smallest per-prompt largest gap 20.28) | 132 / 127 of 135 |

The margin 1.0 is about 10× the good NPU's largest gap and about 20× below the broken NPU's smallest. The broken NPU also fails on the one-word steps alone.
On the app's own chat (`check-long`): good 16 of 16, gap 0; broken 16 of 16 off, 15 of 15 steps outside the top 3, gap 28.11.

Files: [calib/summary.txt](calib/summary.txt), [calib-run.log](calib-run.log), [calib-run-2.log](calib-run-2.log), driver output in `calib/good`, `calib/good-64`, `calib/hmx` (`.err.gz`), the chat in [calib/check-prompt/long.txt](calib/check-prompt/long.txt).
Scripts: [scripts/calib.sh](scripts/calib.sh), [scripts/calib-long.sh](scripts/calib-long.sh), [scripts/calib-summary.py](scripts/calib-summary.py).

## App runs on Phone 3 (screenshots in `app/`)

| # | What | Result | Proof |
|---|---|---|---|
| 0 | Before loading | "Neural chip: Auto (auto here: NPU, 16 GB, V73)" | [0-before-load.png](app/0-before-load.png) |
| a | Auto + Load | Check runs ("NPU check running: NPU scores"). **PASS in 12912 ms**: CPU reference 5742 ms, NPU load 3737 ms, NPU scores 3414 ms (prompt 189 tokens in one batch, then 15 decode steps at context 190..204). 16 of 16 clear top choice, max gap 0. Model on the NPU, load total 13330 ms. | [1-auto-checking.png](app/1-auto-checking.png), [1-auto-npu-pass.png](app/1-auto-npu-pass.png), [1-auto-load.log](app/1-auto-load.log) |
| a2 | Generate on the NPU | Prompt 18 tokens at **63.0 tok/s**, reply 69 tokens at **16.4 tok/s**, a normal answer about rainbows | [1-auto-npu-gen.png](app/1-auto-npu-gen.png), [1-auto-npu-gen.log](app/1-auto-npu-gen.log) |
| b | Forced mismatch (debug `npu_check force_fail`) | **FAIL in 13298 ms**, max gap 38.98, 16 of 16 off: "position 1: CPU word is NPU choice 224381, 38.97 below the top (forced mismatch)" → CPU in 17237 ms, "CPU (auto: NPU check failed 2026-12-21)" | [2-force-fail-cpu.png](app/2-force-fail-cpu.png), [2-force-fail.log](app/2-force-fail.log) |
| c1 | Crash in the NPU part: debug delay 30 s after the pending record, then `kill -6` (SIGABRT) | Screen shows "NPU check running: NPU load (debug delay 30000 ms)"; `npu_check` holds `pending 2026-12-21`; process dies | [3-crash-npu-phase.png](app/3-crash-npu-phase.png), [3-crash-prefs.log](app/3-crash-prefs.log), [3-crash.log](app/3-crash.log) |
| c2 | Relaunch + Load | CPU in 2941 ms, no new check, "CPU (auto: NPU check crashed 2026-12-21)"; status explains the crash | [3-relaunch-before-load.png](app/3-relaunch-before-load.png), [3-after-crash-cpu.png](app/3-after-crash-cpu.png), [3-after-crash-load.log](app/3-after-crash-load.log) |
| c3 | Reply on the CPU | 73 tokens at 13.3 tok/s, normal text | [3-after-crash-cpu-gen.png](app/3-after-crash-cpu-gen.png) |
| c4 | Force-stop, relaunch, Load again | CPU in 3438 ms, still "check crashed"; same pid 10 s later; 0 fatal signals (no crash loop) | [3-second-restart.log](app/3-second-restart.log) |
| d | Clear while loaded (final APK) | PASS in 13969 ms, then `npu_check clear`: the check line leaves the screen | [4-clear-test-load.log](app/4-clear-test-load.log) |
| end | Phone left as asked | Not loaded, Neural chip Auto, model path empty, `npu_check.xml` empty, debug hooks off | [final-state.png](app/final-state.png), [final-state.log](app/final-state.log) |

**Check time:** 12.9, 13.7, 14.0 and 14.4 s across 4 passing runs (the 13.7 and 14.4 s runs came from earlier builds of this branch, with the same check logic).
- CPU reference: 5.7 to 7.0 s. It was 3.9 to 4.9 s. The longer chat costs this.
- NPU load: 3.7 to 4.0 s, about the same as before.
- NPU scores: 3.4 s. Before, one short batch took well under a second. Now it is a 189-token batch plus 15 one-word steps.

Memory during the check is the same as in slice C: the app never holds a CPU copy and an NPU copy at the same time.

## Tests

`./gradlew :engine-service:testDebugUnitTest`: 35 JUnit tests (27 in slice C, 8 new).
- [test-before.txt](test-before.txt): the new tests run against slice C's verdict, plan and record logic, adapted only to the new row format: 7 of 35 fail.
- [test-after.txt](test-after.txt): 35 of 35 pass.

## Limits

- **A pass covers short contexts only.** The check reaches context 204 at most. Replies run up to 4096 tokens of context, prompts split over several batches, prompts resumed from a cached prefix, and Gemma's sliding-window layers past their window; the check runs none of these. Since check version 3 the check gives no verdict (CPU) if its decode steps would stay below context 196, so split-KV attention is always covered.
- **Any process death in the NPU part counts as a crash.** Swiping the app away or a low-memory kill during the ~10 s NPU window leaves the pending record, so the NPU stays off for that key until Re-run. Safe, not precise; reading `ApplicationExitInfo` at the next start could tell real crashes apart.
- **No-verdict results are not remembered.** A permanent NPU error repeats the CPU reference and the failed NPU load once per process start.

- **FastRPC hang (not fixed).** The 10 s timeout limits only Auto's *decision*. ggml builds its backend list once per process, and while it does that it asks the DSP for its version.
  If that FastRPC call hangs, the list is never finished, and every later load in the process waits for it: NPU, CPU and MoE loads too.
  The only way out is to force-stop the app.
- **Crashes while serving.** The pending record covers only the check's NPU part. If the DSP faults later, during a normal reply after a passed check, nothing is stored, and the next launch tries the NPU again.
- **Split-KV coverage depends on the tokenizer.** The chat is 189 tokens with E4B's tokenizer and chat template. With another model's tokenizer the length changes. The check still runs 15 decode steps, but they may not cross 193 tokens.
- **Ties always fail, even harmless ones.** Ties seen on the good NPU: 0 in 656 driver positions, and 0 in every app pass.
- **The check takes about 5 s longer** than in slice C (12.9 to 14.4 s against 8.0 to 9.0 s). It runs once per phone + model + app build.
- **Not run on the phone:** findings 6, 9 and 10, the "no verdict" path of 8, the load-failure path of 7, and the patch 0024 release change. Each needs a broken backend, a failed NPU load or memory pressure that could not be caused safely. They are checked by reading the code, and by JVM tests where the logic is pure Kotlin.

## Repo notes

- The local llama.cpp branch `t3/npu-s1-c2-llama` holds the patched tree. Only patch 0024 changed; it was regenerated with `git format-patch -N --zero-commit --no-signature --no-stat`.
- `scripts/apply-patches.sh` tries to clone when `third_party/llama.cpp/.git` is a file (git worktrees). In this round its steps were run by hand.
- Debug hook added for run c: `--el npu_check_delay_ms N` (debuggable builds only, held in memory).
