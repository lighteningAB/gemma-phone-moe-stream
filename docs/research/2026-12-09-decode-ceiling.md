# Decode tok/s ceiling on the phone (CPU only)

Date 2026-12-09. Phone on AC, battery 25.0 C before and after, no clock cap during the tests (`throttled=no`).
No model was run for this note; model speeds are taken from `results/` and the docs. GB = 1e9 bytes.

## Headline

| Model (as run) | Bytes/token | Ceiling, spec DRAM | Ceiling, measured DRAM | Best bench | % of measured ceiling | Demo takes | % of measured ceiling |
|---|---|---|---|---|---|---|---|
| 26B MoE, k=6, 4 GB pool, head screen | 2.03 GB | 34-38 tok/s | **23 tok/s** (17 if flash reads do not overlap compute) | 14.11 | 61% | ~4.9 | 21% |
| 26B MoE, k=8, full head (old app default) | 2.42 GB | 28-32 | **19.5** | 11.09 (k=8 + head screen) | - | ~4.9 | 25% |
| E4B dense ("4B") | 2.83 GB | 24-27 | **16.6** | 11.3 | 68% | 5.6-7.7 | 34-46% |

Binding bound for both models: DRAM read bandwidth. Flash and CPU arithmetic are both 3x or more above it.
The dense 4B touches more bytes per token than the 26B MoE, so its ceiling is lower.

## Hardware (adb)

| Item | Value | Source |
|---|---|---|
| SoC | Qualcomm SM8735 (Snapdragon 8s Gen 4), platform `sun` | `getprop ro.soc.model`, `ro.board.platform` |
| Cores | 1x Cortex-X4 (part 0xd82) 3.21 GHz; 3x A720 3.01 GHz; 2x A720 2.80 GHz; 2x A720 2.02 GHz | `/proc/cpuinfo`, `cpuinfo_max_freq` |
| SIMD | NEON 128-bit, `asimddp` (sdot), `i8mm` (smmla), `bf16`. No SVE | `/proc/cpuinfo` Features |
| RAM | 16 GB (`ro.boot.ddr_size=16384`, MemTotal 15.55 GB), LPDDR5X; `ddr_mr5=0x6` (probably SK hynix) | getprop |
| Storage | UFS host `1d84000.ufshc`, 512 GB class (/data 462 G), f2fs. UFS version not readable without root | getprop, `df` |

Official specs:
- SoC memory support: LPDDR5X up to 4800 MHz (9600 Mb/s per pin), up to 24 GB ([Qualcomm product brief](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Product-Brief-Snapdragon-8s-Gen-4.pdf)). JEDEC LPDDR5X tops out at 8533 Mb/s; 9600 is the vendor extension ([AnandTech](https://www.anandtech.com/show/21108/micron-and-sk-hynix-ship-lpddr59600-memory-for-nextgen-smartphones)).
  Peak bus rate with a 64-bit bus (4 x 16-bit channels, assumed): 9600e6 x 64 / 8 = **76.8 GB/s**; at 8533: **68.3 GB/s**.
- Storage: SoC supports UFS 4.0 ([GSMArena](https://m.gsmarena.com/qualcomm_snapdragon_8s_gen_4_announced_with_kryo_cpu_adreno_825_gpu-news-67213.php)). UFS 4.0 link: M-PHY 5.0 HS-G5, 23.2 Gb/s per lane x 2 = 5.8 GB/s raw; vendor sequential read 4.2 GB/s (Samsung) to 4.4 GB/s (Kioxia) ([Kioxia](https://www.kioxia.com/en-jp/business/news/2022/20220224-1.html), [GSMArena](https://m.gsmarena.com/samsung_announces_ufs_40_storage_with_faster_speeds_and_better_powerefficiency-news-54184.php)).

## Measured on the phone today

Memory read bandwidth: `tools/membw` through `bench/run.py` (`expk-membw.json`, 2 GB buffer, NEON loads, n = 3, threads not pinned):

| Threads | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| GB/s | 29.9-31.1 | 34.6-44.9 | 43.2-44.8 | **46.7-47.5** | 45.1-46.3 |

Same as the 2026-12-04 run made with a 2515 MHz clock cap (45-48 at 6 threads): the bus limits it, not the clock.
47 GB/s is 61% of the 76.8 GB/s pin rate (69% of 68.3).

Flash, `flash-bench` on the 26B file, `O_DIRECT`, 200 reads per row:

| Pattern, size | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|
| random 3 MiB | 1.46 GB/s | 3.27 | **3.78** | 3.80 |
| sequential 3 MiB | 1.94 | 3.28 | 3.50 | 3.50 |
| random 1 MiB / 6 MiB, 4 threads | | | 3.11 / 3.42 | |

3.8 GB/s is 90% of the 4.2 GB/s vendor figure and 65% of the 5.8 GB/s link rate. Earlier run (12-02): 3.89.

## Bytes touched per decoded token

From the GGUF tensor tables (both files QAT Q4_0, 4.5 bits/weight; head Q6_K). Every matmul reads its whole weight tensor once per token.

26B MoE (30 layers, 128 experts/layer, one expert = 2.230 MB gate_up + 1.115 MB down = 3.345 MB):

| Part | k=6, head screen (bench + app now) | k=8, full head |
|---|---|---|
| attention q, o (30 layers) | 454 MB | 454 |
| attention k, v | 170 | 170 |
| shared expert gate/up/down | 301 | 301 |
| router (F32) | 43 | 43 |
| routed experts: 30 x k x 3.345 MB | 602 | 803 |
| output head: Q4_0 screen 415 + 1,024 Q6_K rows 2 / full Q6_K | 417 | 606 |
| **weights** | **1.99 GB** | **2.38 GB** |
| KV cache read, ~170 tokens of context (F16 K+V; 25 local layers x 8,192 B/cell, 5 global x 4,096 B/cell) | 0.04 GB | 0.04 |
| **total** | **2.03 GB** | **2.42 GB** |

- KV at 2,700 tokens of context: 25 x 1,024 x 8,192 + 5 x 2,700 x 4,096 = 0.27 GB (total 2.26 GB at k=6).
- Where the experts sit: 12.85 GB of experts on flash, 4 GB pool = 42 slots/layer in RAM; core 1.59 GB always in RAM.
  Logged hit rate 0.90 (short prompt, k=6, 4 GB) -> 18 of 180 experts missed per token = **60 MB from flash per token**
  (0.82 after a 2,674-token prompt -> 108 MB).

E4B (42 layers, dense, all in RAM, stock llama.cpp path, no head screen):

| Part | MB |
|---|---|
| FFN gate/up/down, 42 x 3 x 14.75 MB | 1,858 |
| attention q, o | 289 |
| attention k, v (24 layers have their own) | 41 |
| `inp_gate`, `proj` (per-layer input) | 31 |
| `per_layer_model_proj` (F16) | 55 |
| output head `token_embd` Q6_K | 551 |
| **weights** | **2.82 GB** |
| KV cache read, short context | < 0.01 GB |

`per_layer_token_embd` (2.3 GB) is a row lookup, about 9 KB per token; not counted.

## Rooflines

(a) DRAM bound = bandwidth / bytes per token.

| | 2.03 GB (26B k=6) | 2.42 GB (26B k=8) | 2.83 GB (E4B) |
|---|---|---|---|
| spec 76.8 GB/s (9600) | 37.8 tok/s | 31.7 | 27.1 |
| spec 68.3 GB/s (8533) | 33.6 | 28.2 | 24.1 |
| measured 47 GB/s | **23.2** (43 ms) | **19.4** (51 ms) | **16.6** (60 ms) |

(b) Flash bound (26B only; E4B reads nothing from flash while decoding).
- Flash alone: 3.78 GB/s / 60 MB = 63 tok/s measured; 4.2 GB/s / 60 MB = 70 tok/s spec. Not binding.
- Reads serial with compute (no overlap): 43 ms + 60 MB / 3.78 GB/s (15.9 ms) = 58.9 ms = **17.0 tok/s**.
- Reads fully overlapped: 23.2 tok/s, minus the DRAM traffic of the reads themselves (DMA write + bounce-copy read and write, about 0.18 GB) -> about 21 tok/s.
- Cold pool at long context (108 MB/token): 43 + 28.6 ms -> 14 tok/s no overlap.

(c) Compute bound. Multiply-accumulates per token = weight count: 26B k=6 about 3.5 G, E4B about 4.6 G.
Peak int8 dot rate = pipes x 16 MACs per 128-bit `sdot`/`smmla` x clock: X4 4 x 16 x 3.21e9 = 205 G/s; A720 2 x 16 x f = 96 G/s at 3.01 GHz, 90 at 2.80.
Six fast cores: 205 + 3 x 96 + 2 x 90 = 673 G MAC/s -> **194 tok/s (26B)**, **145 tok/s (E4B)**.
With Q4_0 nibble unpacking at a guessed 3 extra SIMD ops per dot: about 60 and 45 tok/s. Still 2.5x above the DRAM bound.
Check from the logs: the F32 router, with trivial arithmetic, runs at 37 GB/s, the same as the Q4_0 matmuls (32-42 GB/s, note 05).

Ceiling = min = DRAM bound: **26B 23 tok/s, E4B 16.6 tok/s** with measured bandwidth; 34-38 and 24-27 with the spec pin rate.

## Measured vs ceiling

| Number | tok/s | Conditions | % of measured ceiling | % of spec ceiling (9600) |
|---|---|---|---|---|
| 26B bench, best | 14.11 prose / 11.94 code | k=6, 4 GB, all switches, cool start, 128 tokens (`expk-l14`) | 61% / 51% | 37% / 32% |
| 26B bench, hot steady state | 9.4-10.0 | 25-40 back to back, skin 51-54 C, all clusters capped | 41-43% | 26% |
| 26B bench, 2,674-token context | 8.46 | attention 37 ms/token | 41% (of 20.8 at 2.26 GB) | 25% |
| 26B demo takes | ~4.9 (apps: 4.1-6.5) | phone 38-45 C, short answers, JSON grammar in several | 21% (25% if k=8, full head) | 13% |
| E4B bench | 11.3 (11.1 prose) | `llama-bench` CPU 6 threads, cool | 68% | 42% |
| E4B in the app | 10.2-10.5 | | 62% | 38% |
| E4B demo takes | 5.6-7.7 | | 34-46% | 21-28% |

Bench 26B, 70.9 ms/token against the 43 ms floor (slices from notebook 06 and the write-up):

1. Flash read wait, about 12 ms: misses the lookahead did not predict; reads move at 3.3 GB/s. Zero at full overlap.
2. Matmuls at 70-90% of read bandwidth, about 8 ms over their floor (attention 17.1 vs 13.3, experts 14.8 vs 12.8, shared 8.9 vs 6.4, head 9.8 vs 8.8).
3. Everything that is not a weight read, about 5 ms (norms, sampling, thread wake-ups).

Demo takes against the bench (4.9 vs 14.1, the larger gap):

1. Heat: 38-45 C in the apps; clock caps cost 17-30% (0.81-0.83 of cool after 25 runs, about 0.7 at steady state).
2. App configuration and short runs: until commit `7641d12` (today) the service ran k=8 without head screen, hits-first or lookahead (5-6 tok/s; 12.5 after, one chat run). Short answers start on a cold pool (first 16 tokens 4.0 tok/s).
3. Grammar-constrained JSON sampling in agent/extract (4.8-5.3 vs 12.5 for chat in the same build). Not profiled.

E4B bench (88 ms vs 60 ms floor): stock kernels at about 32 GB/s of weights (68% of read bandwidth), plus the full 551 MB head each token. A two-stage head as on the 26B would cut about 0.13 GB (ceiling 17.4).

## Not verified

- LPDDR clock and bus width on this phone. 76.8 / 68.3 GB/s assume 9600 or 8533 Mb/s on 64 data lines; the SoC brief gives only the maximum. `ddr_mr5=0x6` read as SK hynix from memory of the JEDEC ID list.
- UFS version and part: sysfs descriptors need root. "UFS 4.0" comes from SoC support and the measured 3.8 GB/s (above the UFS 3.1 link limit of 2.9 GB/s).
- `sdot`/`smmla` pipe counts (4 on X4, 2 on A720) are from memory of Arm's optimization guides; the Q4_0 unpack overhead is a guess. The compute bound is far from binding either way.
- `membw` is a pure read scan, unpinned. No write or copy bandwidth was measured. Not measured hot.
- KV bytes are computed from the layout (F16, masked cells skipped), not measured.
- Which build and settings produced the "~4.9" and "5.6-7.7" demo takes; they were not rerun here. No model was run in this session.
- E4B per-op profile: none exists; its gap split is inferred from total speed.
- Hit rate 0.90 is from short prose prompts; other workloads miss more.
- The ceiling keeps the present design (Q4_0, k=6, every matmul reads its full tensor). Fewer bits, fewer experts or a smaller head move it.
