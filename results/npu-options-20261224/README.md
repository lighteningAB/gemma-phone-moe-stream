# Sources for the Gemma 4 E4B NPU numbers in the README

Every number, threshold, and buffer size cited in the Gemma 4 E4B NPU section of [README.md](../../README.md) and in the two diagrams ([npu-setup-decision.svg](../../docs/img/npu-setup-decision.svg), [npu-modes-processors.svg](../../docs/img/npu-modes-processors.svg)), with the file and line it comes from.

Primary result folders:
- App speed, load times, agreement, perplexity, 12 GB memory test (PR #19): [`results/npu-s1d-20261221/README.md`](../npu-s1d-20261221/README.md)
- Mapped embeddings on NPU, burst memory tests, app speed A/B (PR #20): [`results/npu-s2-map-20261222/README.md`](../npu-s2-map-20261222/README.md)
- Crash marker on NPU (PR #22): [`results/npu-crash-marker-20261223/README.md`](../npu-crash-marker-20261223/README.md)
- Unplugged battery test (`split-gate`, before idle fix): [`results/npu-battery-20261223/README.md`](../npu-battery-20261223/README.md) and [`results/npu-battery-20261223/logs/REAL-20261223-224503/summary.txt`](../npu-battery-20261223/logs/REAL-20261223-224503/summary.txt)
- Unplugged idle-power test (`split-gate`, patch 0025): [`results/npu-idle-20261224/README.md`](../npu-idle-20261224/README.md) (raw logs kept private)

## 1. Chip groups, RAM thresholds, and check rules (app code and tests)

| Fact or number | Value | Source file and line |
| --- | --- | --- |
| Minimum Hexagon DSP version for NPU | `V73` (`MIN_ARCH = 73`) | [`NpuPolicy.kt` L76, L162-L166](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`moeflash-core.cpp` L70](../../android/engine-service/src/main/cpp/moeflash-core.cpp), [`NpuPolicyTest.kt` L55, L82-L89, L156-L157](../../android/engine-service/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt) |
| Packaged Hexagon NPU libraries | `v73`, `v75`, `v79`, `v81` (only V73 tested on hardware) | [`scripts/build-hexagon-skel.sh` L17](../../scripts/build-hexagon-skel.sh), [`android/build-native.sh` L44, L74](../../android/build-native.sh), [`NpuPolicyTest.kt` L10](../../android/engine-service/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt) |
| Under 10.5 GiB cut ("8 GB" class -> CPU) | `CUT_12GB_KB = 11_010_048L` (10.5 GiB) | [`NpuPolicy.kt` L69, L156](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`NpuPolicyTest.kt` L37-L38, L74-L80](../../android/engine-service/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt) |
| 10.5 to 13.5 GiB cut ("12 GB" class -> CPU on Auto, NPU opt-in) | `CUT_16GB_KB = 14_155_776L` (13.5 GiB); `OPT_IN_12GB` | [`NpuPolicy.kt` L72, L74, L157, L181](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`NpuPolicyTest.kt` L39, L50-L60](../../android/engine-service/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt), [`results/npu-s1c-20261221/opt-in-12gb/README.md` L5-L9](../npu-s1c-20261221/opt-in-12gb/README.md) |
| 13.5 GiB and up ("16 GB" class -> NPU on Auto after check) | `MemClass.GB16` (`>= CUT_16GB_KB`); Phone 3 reports `15,554,856 kB` (`14.83 GiB`) | [`NpuPolicy.kt` L70-L72, L158, L182](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`NpuPolicyTest.kt` L14, L44-L48, L62-L72](../../android/engine-service/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt) |
| Setting override (`Auto / CPU / NPU`) | `NPU` skips RAM cut, still requires V73+ library, passed check, and no crash lock | [`NpuPolicy.kt` L189-L206](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`NpuPolicyTest.kt` L149-L170](../../android/engine-service/src/test/kotlin/dev/moeflash/engine/NpuPolicyTest.kt) |
| First-load check parameters | 16 greedy CPU words, top-3 and `1.0` logit margin, 189-token chat | [`NpuPolicy.kt` L86-L93, L223-L254](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`EngineHost.kt` L43-L59](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/EngineHost.kt) |
| Crash guard (PR #22) | Native crash -> NPU off at once; 2 stops in check/load or 2 unclear ends in any step -> NPU off; 61 unit tests pass | [`NpuPolicy.kt` L102, L111-L119](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt), [`NpuRunGuard.kt` L18-L23, L104-L125](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuRunGuard.kt), [`results/npu-crash-marker-20261223/README.md` L3-L6, L48](../npu-crash-marker-20261223/README.md) |
| Total llama.cpp patches | 27 (`patches/0001` through `0027`) | [`patches/`](../../patches/) |

## 2. Memory copies and buffer sizes (`npu-modes-processors.svg`)

In `split-gate.cpp` (L10, L162), the CPU and NPU setups call the shipped engine loader `moeflash_load()` ([`moeflash-core.cpp` L269](../../android/engine-service/src/main/cpp/moeflash-core.cpp)), the exact same loader the Android app uses. The app's CPU and NPU buffer splits are also confirmed by [`results/npu-s2-map-20261222/logs/paths/loadmode.txt`](../npu-s2-map-20261222/logs/paths/loadmode.txt) (L787 `CPU_Mapped = 2782.51 MiB`, L998 `CPU_REPACK = 2641.41 MiB`; L1004-L1006 `CPU_Mapped = 2205.00 + 525.00 MiB`, `HTP0 = 2731.05 MiB`) and by live app RSS (`anon 3,075,356 kB` during CPU runs in [`results/npu-s1d-20261221/speed/cpu-r1.log` L7](../npu-s1d-20261221/speed/cpu-r1.log)).

Each setup's buffer sizes from its own run log in `results/npu-battery-20261223/logs/REAL-20261223-224503/` (`gzip -dc ... | grep -n 'model buffer size'`):

| Setup | Mapped embeddings (from file) | Layer & head copy | Source file and line |
| --- | --- | --- | --- |
| **CPU** (app + test program) | `CPU_Mapped = 2782.51 MiB` (total `2784.61 MiB` = **2.7 GiB**) | `CPU_REPACK = 2641.41 MiB` (**2.6 GiB** rearranged copy in RAM) | `REAL-run-01-cpu.log.gz` L3509, L3720; `loadmode.txt` L787, L998 |
| **NPU** (app + test program) | `CPU_Mapped = 2205.00 + 525.00 = 2730.00 MiB` (**2.7 GiB**) | `HTP0 = 2731.05 MiB` (**2.7 GiB** NPU copy; tensor sum `2696 MiB` at L2470) | `REAL-run-03-npu.log.gz` L1078-L1080, L2470; `loadmode.txt` L1004-L1006 |
| **GPU** (test program only) | `CPU_Mapped = 2205.00 + 525.00 = 2730.00 MiB` (**2.7 GiB**) | `OpenCL = 2696.22 MiB` (**2.6 GiB** GPU copy) | `REAL-run-02-gpu.log.gz` L1076-L1078, L2506 |
| **CPU + NPU** (`split-cpu`, test program only) | `CPU_Mapped` mapped from the same file by both copies (`2782.51 MiB` CPU, `2205.00 + 525.00 MiB` NPU -> **2.7 GiB** mapped) | `CPU_REPACK = 2641.41 MiB` (**2.6 GiB** rearranged CPU copy) + `HTP0 = 2731.05 MiB` (**2.7 GiB** NPU copy); chat-state copy ~30 MB | `REAL-run-04-split-cpu.log.gz` L3509, L3720, L6514-L6516, L7907; [`results/npu-battery-20261223/README.md` L86](../npu-battery-20261223/README.md) |

## 3. App measurements on Nothing Phone (3) (PR #19 and PR #20, on USB)

Phone: Nothing Phone (3), SM8735 (Snapdragon 8s Gen 4), Hexagon V73, 16 GB. Model: `gemma-4-E4B_q4_0-it.gguf` (5.15 GB).

| Metric | Value | Source file and line |
| --- | --- | --- |
| App CPU prompt speed (517-token prompt, mean of 3, PR #19) | `126.8 tok/s` (`134.53`, `125.48`, `120.25`) | [`results/npu-s1d-20261221/README.md` L11, L37-L39](../npu-s1d-20261221/README.md); raw logs `results/npu-s1d-20261221/speed/cpu-r1..r3.log` L7 |
| App CPU reply speed (256 tokens, mean of 3, PR #19) | `11.4 tok/s` (`12.03`, `11.20`, `10.93`) | [`results/npu-s1d-20261221/README.md` L12, L37-L39](../npu-s1d-20261221/README.md); raw logs `results/npu-s1d-20261221/speed/cpu-r1..r3.log` L7 |
| App NPU prompt speed (517-token prompt, mean of 3, PR #19) | `73.8 tok/s` (`73.74`, `73.75`, `73.78`) | [`results/npu-s1d-20261221/README.md` L11, L40-L42](../npu-s1d-20261221/README.md); raw logs `results/npu-s1d-20261221/speed/npu-r1..r3.log` |
| App NPU reply speed (256 tokens, mean of 3, PR #19) | `15.6 tok/s` (`15.59`, `15.63`, `15.47`) | [`results/npu-s1d-20261221/README.md` L12, L40-L42](../npu-s1d-20261221/README.md); raw logs `results/npu-s1d-20261221/speed/npu-r1..r3.log` |
| App load times (PR #19, warm page cache, mean of 3) | CPU `3.0 s` (`2964 ms`), NPU `3.8 s` (`3805 ms`), NPU with first-load check `12.7 s` (`12736 ms`) | [`results/npu-s1d-20261221/README.md` L14-L15, L49-L53](../npu-s1d-20261221/README.md) |
| NPU agreement & perplexity vs CPU | `189 of 192` positions top choice (max gap `0.039`); wikitext-2 PPL `28.7418 ± 0.9793` vs CPU `28.8129 ± 0.9825` (`-0.25%`) | [`results/npu-s1d-20261221/README.md` L16-L17, L68, L79-L81](../npu-s1d-20261221/README.md) |
| App NPU with mapped embeddings (PR #20, 517 in / 256 out, 3 runs) | Prompt `73.67, 73.62, 73.54 tok/s`; reply `14.77, 14.77, 14.73 tok/s` (base in same setup: `14.80, 14.79, 14.73`); warm load `1.87-1.90 s` (vs `2.86-3.14 s`); cold load `3.16-3.27 s` (vs `4.43-5.05 s`) | [`results/npu-s2-map-20261222/README.md` L232-L239](../npu-s2-map-20261222/README.md) |
| App E4B on CPU in PR #20 check (517 in / 128 out, 3 runs) | Prompt `126.6, 116.5, 112.6 tok/s`; reply `12.00, 11.01, 10.97 tok/s` | [`results/npu-s2-map-20261222/README.md` L343-L345](../npu-s2-map-20261222/README.md) |
| PR #20 mapped-embeddings memory gain | `~2.5 GB` more `MemAvailable`; `0 of 64` model losses under 2.5-4 GiB sudden grabs vs `11 of 64` before | [`results/npu-s2-map-20261222/README.md` L8-L9, L15, L129](../npu-s2-map-20261222/README.md) |

## 4. Test-program battery measurements (`split-gate`, unplugged, before idle fix)

Source: [`results/npu-battery-20261223/logs/REAL-20261223-224503/summary.txt`](../npu-battery-20261223/logs/REAL-20261223-224503/summary.txt) (12 of 12 runs good, L1; charge-counter check ratio `0.981`, 914 vs 932 mAh, L25). Method and batch sizes (553-token prompt, 150-token reply, 45 s phases, ~30 MB chat-state handover in `split-cpu`): [`results/npu-battery-20261223/README.md`](../npu-battery-20261223/README.md).

| Mode (test program) | Prompt tok/s | Reply tok/s | Prompt net / gross J/tok | Reply net / gross J/tok | 500+150 job net / gross J | Load J / s | Idle W loaded (before load) | Source line in `summary.txt` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu` | 120.3 | 11.7 | 0.0758 / 0.0809 | 0.8231 / 0.8789 | **161.4** / 172.3 | 9.8 / 3.2 | **0.63** (0.67) | L6-L7, L17 |
| `gpu` | 245.4 | 12.5 | 0.0416 / 0.0444 | 0.7367 / 0.7883 | **131.3** / 140.4 | 51.8 / 17.8 | 0.66 (0.65) | L8-L9, L18 |
| `npu` | 73.9 | 15.7 | 0.0609 / 0.0743 | 0.4970 / 0.5602 | **105.0** / 121.2 | 9.6 / 3.0 | **1.00** (0.66) | L10-L11, L19 |
| `split-cpu` (CPU reads, NPU writes; not in app) | 119.0 | 15.4 | 0.0745 / 0.0830 | 0.5208 / 0.5848 | **115.4** / 129.2 | 19.6 / 5.7 | 1.01 (0.64) | L12-L13, L20 |

## 5. Computed estimates (derived from section 4, not directly measured)

Recomputed with [`results/npu-battery-20261223/scripts/collect.py`](../npu-battery-20261223/scripts/collect.py) from the raw samples as well as from the rounded table in `summary.txt`:

1. **NPU vs CPU idle break-even for one 500-prompt + 150-reply message (before patch 0025):**
   - Net saving per message: `161.4 - 105.0 = 56.4 J` (unrounded: `161.370 - 105.024 = 56.346 J`).
   - Extra idle power while the NPU session stays loaded (before patch 0025): `1.00 - 0.63 = 0.37 W` (unrounded: `0.9953 - 0.6253 = 0.3701 W`).
   - Break-even idle time: `56.4 J / 0.37 W = 152.4 s` = **2.54 minutes** (unrounded: `152.3 s` = **2.54 min**; using gross energy `172.3 - 121.2 = 51.1 J`: `138.2 s` = **2.30 min**).
   - Reported in the README as **roughly 2.5 minutes per message** (marked as before the idle-power fix and as a computed estimate).
2. **Long-prompt energy crossover between GPU and NPU (150-token reply):**
   - Assumes linear prompt energy scaling from the 553-token prompt medians (not measured at 1,900 tokens).
   - Net break-even prompt length `P`: `P * (0.0609 - 0.0416) = 150 * (0.7367 - 0.4970)` -> `P = 35.955 / 0.0193 = 1,863` prompt tokens (unrounded: `1,863.0` tokens).
   - At **1,900 prompt + 150 reply tokens** (net):
     - NPU: `1900 * 0.0609 + 150 * 0.4970 = 115.71 + 74.55 = 190.26 J` (**190.3 J**; unrounded: `190.3 J`).
     - GPU: `1900 * 0.0416 + 150 * 0.7367 = 79.04 + 110.505 = 189.55 J` (**189.5 J**; unrounded: `189.6 J`).
     - For reference at 1,900 + 150 tokens (unrounded net): `split-cpu` `219.8 J`, CPU `267.5 J`.
   - Using gross energy per token (which includes the higher NPU idle draw during the slower prompt read), GPU crosses NPU earlier at about `1,143` prompt tokens (`150 * (0.7883 - 0.5602) / (0.0743 - 0.0444)`).

## 5b. Follow-up idle-power test (`split-gate`, unplugged, patch 0025)

Source: [`results/npu-idle-20261224/README.md`](../npu-idle-20261224/README.md) (`REAL-20261224-181756`, 12 of 12 runs good, Nothing Phone (3), Hexagon V73, battery 70% to 67%, started at 25-26 C, charge-counter ratio `0.970`; raw logs kept private). Kept separate from section 4 (not combined into a new job total).

| Mode (test program) | Median idle W | Idle W (each run) | First token ms | Reply tok/s | Tokens vs `npu` |
| --- | --- | --- | --- | --- | --- |
| `cpu` | 0.664 | 0.70, 0.66, 0.64 | 467.1 | 15.66 | identical |
| `npu` (before fix, `IDLE_MS=0`) | 0.96 | 0.97, 0.96, 0.96 | 817.8 | 16.67 | reference |
| `npu-lowclock` (`low_power_saver`) | 0.68 | 0.73, 0.67, 0.68 | 2322.5 | 7.13 | identical |
| `npu-idle` (`IDLE_MS=1000`) | **0.666** | 0.67, 0.66, 0.67 | 816.1 | 16.72 | identical |

Bare phone before load (nothing loaded, same runs): **0.67 to 0.69 W**. App default set to `GGML_HEXAGON_IDLE_MS=1000` in [`moeflash-core.cpp` L37](../../android/engine-service/src/main/cpp/moeflash-core.cpp).

## 6. Private logs and untested hardware

- **GPU reads + NPU writes (`split-gpu`) dropped:** prototype test of 2026-12-22 on Nothing Phone (3), 1,872 prompt tokens + 150-token reply. Android closed 10 and 24 processes in two runs, against 0 and 0 with the NPU only. The raw logs from that test are not published in this repository because they list the phone's apps.
- **Radio state during `REAL-20261223-224503`:** aeroplane mode was on with Wi-Fi left on, confirmed by the phone-state log recorded before each run (`REAL-phone-state.log`). That log is kept private for the same reason: it lists the phone's running apps.
- **Hexagon V75, V79, V81:** libraries are built and packaged ([`scripts/build-hexagon-skel.sh` L17](../../scripts/build-hexagon-skel.sh)), and `NpuPolicyTest.kt` covers the policy logic, but nothing was run on those chips. No speeds or energy numbers exist here.
- **Hexagon V69 or older (e.g. Nothing Phone (2)):** policy blocks anything below V73 ([`NpuPolicy.kt` L76, L165](../../android/engine-service/src/main/kotlin/dev/moeflash/engine/NpuPolicy.kt)); no V69 phone was tested in this repository.
