# NPU-S1 slice C: the app picks the chip by itself, and checks the NPU before trusting it

**Result:** On Phone 3 (Nothing Phone (3), SM8735, Hexagon V73, 16 GB), the app on **Auto** loads Gemma 4 E4B on the NPU.
It loads there only after a first-load check passes. The check takes about 9 s, once per phone + model + app build.
When the check fails, the app loads the model on the CPU and does not try the NPU again until something in the key changes or the user re-runs the check.

> **Fix round (branch `t3/npu-s1-c2`):** the check now also runs one-word decode steps over a 189-token chat, fails on ties, counts a crash during the check as a fail, and takes 12.9 to 14.4 s.
> The sections below describe slice C as first built. See [fix-round/README.md](fix-round/README.md) for the 13 fixes and the new runs.

All runs: 2026-12-21, debug APK from branch `t3/npu-s1-c`, model `/data/local/tmp/gemma/models/gemma-4-E4B_q4_0-it.gguf`.

## How the pick works

| Phone | Auto picks |
|---|---|
| MemTotal under about 10.5 GiB (the "8 GB" class) | CPU |
| DSP version unknown, below V73, or no NPU library in the app for it | CPU |
| The DSP version query takes more than 10 s | CPU |
| 12 GB class (MemTotal 10.5 to 13.5 GiB) + V73 or newer | CPU: the NPU is opt-in here (user decision 2026-12-21, memory is tight; see results/npu-s1d-20261221 section 4). The NPU setting still works, after a passed check |
| 16 GB class (MemTotal 13.5 GiB or more; Phone 3 reports 14.83 GiB) + V73 or newer | NPU, after a passed check (stream 2 adds a "split" mode here) |

The setting is **Neural chip: Auto / CPU / NPU** (button on the main screen; adb `--es dense_device auto|cpu|npu`).
The NPU setting also needs a passed check. MoE models ignore the setting and load as before.

## The first-load check

**What it does:**

1. Load on the CPU. Write 16 words for a fixed chat ("Explain in a few sentences why the sky is blue.") with greedy decoding.
2. Unload. Load on the NPU. Score those 16 words in one batch.
3. **Pass** when, at every position, the CPU's word is the NPU's top choice. A word that is not the top choice still passes when it is within 1.0 logit of the top and in the NPU's top 3.

A **logit** is the model's raw score for a word. The **gap** is (NPU's top score) − (NPU's score for the CPU word). Gap 0 means the NPU agrees.

The result (pass or fail, date, numbers) goes to SharedPreferences `npu_check`, under a key made from:
- the device: maker, model, SoC, DSP version
- the model: name, size, hash of the first and last MiB
- the app: versionCode, hash of the engine library and of the NPU library

### Margin: 1.0 logit. Measured with the test driver (`moeflash-core-test --check`), 8 prompts

| Run | Positions | Not the NPU's top choice | Outside the top 3 | Largest gap |
|---|---|---|---|---|
| Good NPU, 16 words (what the app checks) | 128 | 0 | 0 | 0.000 |
| Good NPU, 64 words (stress) | 512 | 5 | 0 | 0.037 |
| Broken NPU (HMX on, gives wrong text) | 128 | 125 | 124 | 42.58 (smallest per-prompt largest gap 20.85) |

The good NPU stays under 0.04, and the broken one is 20 or more on every prompt. The margin 1.0 sits about 27× above the good case and about 20× below the broken case.
Even without the margin, the broken NPU fails on the top-3 rule (124 of 128 positions outside the top 3).
Same-word score difference between NPU and CPU: at most 0.18 (16 words) and 0.32 (64 words).

Files: [calib/summary.txt](calib/summary.txt), per-prompt output in `calib/good`, `calib/good-64`, `calib/hmx`, scripts in [scripts/calib.sh](scripts/calib.sh) and [scripts/calib-summary.py](scripts/calib-summary.py).

## App runs on Phone 3 (screenshots in `app/`)

| # | What | Result | Proof |
|---|---|---|---|
| 0 | Before loading | "Neural chip: Auto (auto here: NPU, 16 GB, V73)" | [0-before-load.png](app/0-before-load.png) |
| 1 | Auto + Load | Check runs ([1-auto-checking.png](app/1-auto-checking.png)); **PASS in 9037 ms** (CPU reference 4745 ms), 0 of 16 off, max gap 0; model on the NPU, load total **9056 ms** | [1-auto-npu-pass.png](app/1-auto-npu-pass.png), [1-auto-load.log](app/1-auto-load.log) |
| 1b | Generate on the NPU | prompt 18 tokens at **64.6 tok/s**, reply 74 tokens at **16.1 tok/s**, normal text | [1-auto-npu-gen.png](app/1-auto-npu-gen.png), [1-auto-npu-gen.log](app/1-auto-npu-gen.log) |
| 2 | Forced mismatch (debug `npu_check force_fail`) | **FAIL**, gap 40.13, 16 of 16 off → CPU, "CPU (auto: NPU check failed 2026-12-21)" | [2-force-fail-cpu.png](app/2-force-fail-cpu.png), [2-force-fail.log](app/2-force-fail.log) |
| 3 | Load again after the fail (app reinstalled) | CPU in 2274 ms, no new check | [3-no-retry-after-fail.png](app/3-no-retry-after-fail.png) |
| 4 | Tap "Re-run NPU check" | PASS in 7980 ms → NPU, load total 8344 ms | [4-rerun-running.png](app/4-rerun-running.png), [4-rerun-pass.png](app/4-rerun-pass.png) |
| 5 | Button to CPU + Load | "CPU (CPU setting)", 3305 ms; prompt **66.9 tok/s**, reply **13.9 tok/s** | [5-override-cpu.png](app/5-override-cpu.png), [5-override-cpu-gen.png](app/5-override-cpu-gen.png) |
| 6 | Button to NPU + Load (check memory cleared) | PASS in 8397 ms → "NPU (NPU setting, V73, check passed 2026-12-21)" | [6-override-npu-pass.png](app/6-override-npu-pass.png) |
| 7 | NPU setting + forced mismatch | FAIL → "CPU (NPU setting: NPU check failed 2026-12-21)" | [7-npu-setting-force-fail-cpu.png](app/7-npu-setting-force-fail-cpu.png) |
| 8 | adb `dense_device` values | `NPU`, `Cpu`, `AUTO` accepted; `gpu` rejected; `npu_check bogus` rejected | [8-dense-device-parsing.log](app/8-dense-device-parsing.log) |
| 9 | 26B MoE model with the NPU setting | Loads on moe-flash as before ("MoE model: CPU …") | [9-moe-npu-setting.png](app/9-moe-npu-setting.png) |
| end | Phone left as asked | Auto, no model, `npu_check.xml` empty | [final-state.png](app/final-state.png), [final-state.log](app/final-state.log) |

**First-load time with the check:** 8.3 to 9.1 s across 3 passing runs. About half of it is the CPU reference (3.9 to 4.9 s); the NPU load and scoring take the rest.
During the CPU reference, peak memory use is about 7.5 to 8.1 GB, the same as a normal CPU load. The app never holds a CPU copy and an NPU copy at the same time.

## Patch 0023: the 4-row kernel is now opt-in

**Before:** the flag was inverted, so the 4-row kernel ran unless the user turned it off.
**After:** the host sets `HTP_OPFLAGS_MM_X4` only when `GGML_HEXAGON_MM_X4=1`, and the DSP uses the 4-row kernel only when that flag is set.
Skels v73/v75/v79/v81 were rebuilt and their stamps match the source.

| `GGML_HEXAGON_MM_X4` | MUL_MAT op flags sent to the DSP | Check |
|---|---|---|
| unset | 0x0 | 16/16, gap 0 |
| 0 | 0x0 | 16/16, gap 0 |
| 1 | 0x2 | 16/16, gap 0 |

Files: `x4-flag/mm_x4-*.txt.gz`.

## Tests

`./gradlew :engine-service:testDebugUnitTest`: 27 JUnit tests for the tier, the setting, and the check verdict.
- [test-before.txt](test-before.txt): policy functions stubbed with `TODO()`, 22 of 27 fail.
- [test-after.txt](test-after.txt): real policy, 27 of 27 pass.

## Limits and leftovers

- **FastRPC hang (not fixed).** The 10 s timeout limits only Auto's *decision*. ggml builds its backend list once per process and asks the DSP for its version while doing it. If that FastRPC call hangs, every later load in the process waits for it: NPU, CPU and MoE loads too. The only way out is to force-stop the app. Documented in `EngineHost` and in [fix-round/README.md](fix-round/README.md).
- **Stream 2.** The "split" mode goes in `NpuPolicy.tier` for the 16 GB class. `DenseMode` is an enum with room for it.
- **Slice D.**
  - The check uses one fixed chat and 16 words.
  - `force_fail` is held in memory and works only in debuggable builds.
  - When an NPU load fails after a passed check, that load goes to the CPU instead of failing; the next load tries the NPU again.
- **Settings migration.** The old `denseDevice` setting is dropped; everyone starts on Auto.
- **Build setup.** JUnit 4.13.2 is a new test-only dependency.
- **Repo housekeeping.** The local llama.cpp branch `npu-s1-c-llama` holds the patched tree. The 0023 commit message has one long unwrapped line.
