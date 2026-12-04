# 01 - Routing analysis: what the router does and what it means for the expert cache

Gemma 4 26B A4B (QAT Q4_0), run on the Mac with `--moe-trace`, greedy, one turn per prompt. This note
is about one question: how large must the expert pool be, and which policy should manage it, so that
streaming routed experts from flash is bearable. All numbers are reproducible with the commands at the end.
Experts are `(layer, expert)` units of 3,345,408 bytes; 30 layers x 128 experts, 8 selected per token per layer.
Budgets are decimal GB; slots per layer = floor(budget / (30 x 3,345,408)): 1 GB = 9, 2 GB = 19, 4 GB = 39,
6 GB = 59, 8 GB = 79, 10 GB = 99 (128 = everything, 12.8 GB).

## Corpus

12 prompts, rendered with Gemma's turn format by hand (the model's jinja template turns thinking on, which
burns hundreds of tokens in a thought channel; every trace here is the non-thinking answer). Prompts and
commands: `bench/prompts/trace/`, `tools/trace/collect.py`, `results/traces/q4_0-qat/manifest.json`.

| kind | prompts | prompt tokens | generated tokens |
|---|---|---|---|
| prose / explanatory chat | sky colour, printing press, social-life advice | 47-58 | 1,356 (358 / 499 / 499) |
| code | merge_intervals, thread-safe LRU, Rust word count | 48-61 | 1,497 (3 x 499) |
| structured / JSON | people extraction (stopped at 232), product list, JSON Schema | 62-110 | 1,230 |
| long context | summarise design.md; brief two research notes | 3,205 / 2,716 | 898 (2 x 449) |
| long generation | 2-turn chat, then a 1,200-word story | 156 | 1,499 |

6,480 generated tokens, about 6,650 prompt tokens (almost all from the two long-context cases). The corpus is
small: 12 traces, 2-3 per kind, so differences of a point or two between kinds are noise. Every cache number is a
mean with equal weight per trace.

## 1. Popularity skew and whether "pin the hot experts offline" can work

Fraction of the 128 experts needed per layer to cover 50 / 80 / 95 % of generated-token selections (mean over layers):

| popularity measured over | 50 % | 80 % | 95 % |
|---|---|---|---|
| one prompt alone (mean of 12) | 12 | 32 | 58 |
| one kind (e.g. all code) | 10-18 | 27-44 | 48-75 |
| everything pooled | 30 | 64 | 96 |
| uniform routing would need | 64 | 102 | 122 |

![popularity](../img/popularity-heatmap.png)

Skew is real but it is skew **within a conversation**. Pooled over all prompts the router is close to flat (95 %
coverage needs 96 of 128 experts); a single prompt concentrates on about 12 experts for half its selections.
So popularity is context-specific and the hot set moves with the topic.

Stability of the popular set across prompt kinds (top-N per layer from kind A vs kind B, mean over ordered pairs):

| top-N | overlap of sets | chance | share of B's selections covered by A's top-N | N/128 |
|---|---|---|---|---|
| 16 | 21 % (min 4 %) | 12.5 % | 17.6 % | 12.5 % |
| 32 | 33 % | 25 % | 31 % | 25 % |
| 64 | 56 % | 50 % | 54 % | 50 % |

Prompt-phase popularity vs generated-phase popularity of the same data: top-32 overlap 50 %.

**So what:** a hot set chosen offline from other kinds covers only a few points more than a random set of the same size
(pinned, 4 GB: 40 % hit vs 30.5 % for chance, Section 4). Offline pinning as the main mechanism does not work; at best it is a
weak warm-start prior. Skew pays off only through an adaptive cache.

Weakness: 5 kinds, leave-one-kind-out; with more diverse training prompts the pooled estimate would improve a little, but
the in-sample number (top-32 of the pooled data covers 53 %) bounds how much.

## 2. Adjacent-token reuse

Fraction of a token's 8 experts also used in the previous W tokens (mean over layers, prompts, tokens >= 16):

| window W (tokens) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| generated, observed | 40.0 % | 52.8 % | 65.6 % | 77.2 % | 86.3 % |
| generated, shuffled-token baseline | 27.3 % | 41.8 % | 58.2 % | 73.5 % | 85.4 % |
| generated, uniform chance (union size / 128) | 6.2 % | 10.0 % | 15.4 % | 22.8 % | 31.8 % |
| prompt, observed | 33.9 % | 49.1 % | 64.3 % | 76.6 % | 85.6 % |

![reuse](../img/reuse-vs-window.png)

Adjacent reuse is 6.4x chance, which looks dramatic, but the shuffled baseline (the previous W tokens replaced by W random
tokens of the same prompt and layer) already gives 27 %. Two thirds of the reuse is the per-prompt skew of Section 1
and only about 13 points at W=1 (shrinking to 4 at W=8, ~1 at W=16) is true token-to-token continuity. Reuse varies by layer
(from 18 % at layer 0 to 53 % at layer 10), and by kind (json 35 %, code 41 %, prose 44 %, long generation 44 %).

**So what:** the cache works mainly because a conversation uses a bounded working set (65 distinct experts per layer in the
first 50 generated tokens, 76 at 100, 86 at 200, 98 at 400), not because consecutive tokens repeat. This favours frequency-aware
eviction over pure recency, and says that a pool that holds the topic's working set (about 60-80 slots per layer, 7-8 GB) is
nearly lossless while anything below ~40 slots is a recency/frequency fight.

## 3. Router weight mass

Share of the router weight carried by the top m of 8 (weights are renormalised to sum 1; mean over layers and generated tokens):

| top m | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| generated | 26.8 % | 44.2 % | 68.8 % | 86.4 % | 100 % |
| prompt | 25.1 % | 41.9 % | 66.3 % | 84.8 % | 100 % |

![weight mass](../img/weight-mass.png)

It takes 6.8 of 8 experts on average to reach 90 % of the weight. By layer, the top 4 carry 65-75 % and the top 2 40-54 %.

**So what:** the weights are not peaked. Dropping to top-6 loses ~14 % of the mixing weight per layer, top-4 loses ~31 %.
That is a large perturbation per layer; "fewer experts per token" can cut I/O by a quarter (6 of 8) but needs a
quality measurement (perplexity / task score) before it is considered. This trace cannot say anything about quality.

## 4. Cache simulation

Per-layer pools replayed over the generated tokens of each trace, demand fetch only (no prefetch, no overlap),
cache empty at the first generated token ("cold") and statistics over tokens >= 100 ("warm"). Pinned hot sets and
the `pinned+LRU` hybrid (half the slots pinned, half LRU) are chosen from the traces of the **other kinds**.
`pinned-prompt` is a static set taken from the prompt phase of the same prompt (information the engine really has after prefill);
`pinned-oracle` is the best static set chosen on the trace itself (an upper bound for any static set, in-sample).
Belady evicts the furthest-next-use expert (offline optimum). `global-LRU` is one LRU over the whole 30-layer pool.

![hit rate](../img/cache-hit-rate.png)

Warm hit rate (%):

| policy | 1 GB | 2 GB | 4 GB | 6 GB | 8 GB | 10 GB |
|---|---|---|---|---|---|---|
| LRU | 42.1 | 63.5 | 84.2 | 93.2 | 97.6 | 99.0 |
| LFU | 44.2 | 64.6 | 84.7 | 93.8 | 97.8 | 99.1 |
| LFU with aging (halve counts / 64 tokens) | 45.4 | 66.0 | 85.7 | 94.3 | 97.9 | 99.1 |
| pinned (offline, other kinds) | 9.5 | 18.6 | 40.3 | 58.8 | 74.2 | 87.7 |
| pinned-prompt (static from prefill) | 27.2 | 42.6 | 61.8 | 74.9 | 84.7 | 91.8 |
| pinned + LRU (50/50) | 26.4 | 50.9 | 74.2 | 87.6 | 95.1 | 98.8 |
| global LRU | 39.8 | 61.3 | 84.7 | 93.7 | 98.1 | 99.2 |
| Belady (upper bound) | 61.8 | 79.7 | 92.5 | 97.2 | 98.9 | 99.2 |
| pinned-oracle (in-sample static) | 45.3 | 66.2 | 86.2 | 95.0 | 98.6 | 99.8 |

Warm misses per token (240 selections per token) and flash bytes per token at 4 GB: LRU 38.0 misses = 127 MB; LFU-aging 34.2 = 115 MB;
pinned 143 = 479 MB; Belady 17.9 = 60 MB. All budgets in `results/analysis/q4_0-qat-tables.md`. Cold-start hit rates are within
0-1.2 points of warm up to 6 GB (first-fill cost is small) and 1.8 points lower at 10 GB, where compulsory fills dominate.

By kind at 4 GB (warm; LRU / LFU-aging / Belady): prose 87.4 / 88.7 / 94.3; code 82.5 / 82.9 / 91.4; JSON 83.5 / 86.2 / 92.4;
long-context 80.8 / 82.2 / 90.7; long generation 88.3 / 90.9 / 94.9. LFU-aging beats LRU on every kind, by 0.4-2.7 points.
Hit rate per layer at 4 GB under LRU ranges from 62 % (layer 1) to 92 % (layer 10).

Drift over the 1,500-token generation (LRU 4 GB, hit rate per 250 tokens): 86.1, 86.5, 88.1, 88.1, 89.2 %. It improves slowly rather than
degrading; the pinned set decays from 48.5 % to 45.7 %. LFU-aging goes 88.0 to 91.7 %. No sign of topic drift hurting the adaptive caches in a
single 1,500-token story; a multi-topic conversation would be a harder test and was not run.

**So what:**
- The online policies are within ~1.5 points of each other; LFU-aging is consistently slightly best, LRU is the simplest, and the global pool buys nothing at >= 4 GB
  (and loses 2 points at 1-2 GB), so fixed per-layer slots are fine.
- Static pinning (offline, or even from the prompt) is far worse than adaptive; the hybrid is worse than pure LRU.
- The gap to Belady is large (8 points at 4 GB, 16 at 2 GB, 20 at 1 GB, against LRU). That gap, not the choice between LRU and LFU, is the headroom for prefetching or smarter prediction: misses per token could halve at 4 GB.
- 4 GB (39 slots) gets ~85 %, 6 GB ~94 %, 8 GB ~98 %. Each extra 2 GB between 4 and 8 GB removes more than half of the remaining LRU misses (38 to 16 to 5.8 per token).

### Storage-limited decode ceiling

Tokens/s = B / flash bytes per token, warm, demand fetch only, ignoring compute and overlap (so an upper bound if flash is the only cost):

| policy, budget | MB / token | 0.5 GB/s | 1 GB/s | 2 GB/s |
|---|---|---|---|---|
| LFU-aging, 2 GB | 273 | 1.8 | 3.7 | 7.3 |
| LFU-aging, 4 GB | 115 | 4.4 | 8.7 | 17.5 |
| LFU-aging, 6 GB | 46 | 10.9 | 21.8 | 43.6 |
| LFU-aging, 8 GB | 17 | 29.5 | 59.0 | 118 |
| LRU, 4 GB | 127 | 3.9 | 7.9 | 15.7 |
| Belady, 4 GB | 60 | 8.4 | 16.7 | 33.4 |

Full table (LRU, LFU-aging, pinned+LRU, Belady; 1-10 GB): `results/analysis/q4_0-qat-tables.md`. Flash read granularity and latency (one
3.3 MB read per expert, ~100 reads per token at 4 GB) are not modelled; with ~100 outstanding reads per token the bandwidth numbers need the
measured random-read throughput at that size, not sequential.

## 5. Prefetch predictors

Question: knowing what was routed before, which k experts (per layer, per token) should be prefetched so the needed ones are resident? Recall
of the 8 needed experts, and recall of the *misses* against an LRU pool of 19 slots (2 GB) and 39 slots (4 GB), where candidates already in the
pool are excluded. Predictors: recency (k most recently used; k=8 is the previous token's set), union of last 2 / 4 tokens, popularity from other
kinds, prev token + popularity, cross-layer co-occurrence (experts selected at layer l-1 for the same token predict layer l; learned from other kinds),
prev + cross-layer, `selfhist` (own decayed history, 0.98 per token), `selfhist+prompt` (same primed with the prompt-phase popularity), random.

![predictors](../img/predictor-recall.png)

Recall of misses against the 4 GB pool (misses per token per layer: 1.25), %:

| predictor | k=8 | k=16 | k=24 | k=32 |
|---|---|---|---|---|
| random | 8.9 | 17.9 | 26.8 | 35.7 |
| popularity (other kinds) | 7.6 | 17.0 | 28.5 | 40.6 |
| cross-layer | 10.6 | 20.9 | 31.4 | 42.2 |
| recency beyond the pool (recently evicted) | 27.4 | 47.1 | 61.3 | 71.4 |
| selfhist (best) | 35.7 | 54.8 | 67.5 | 76.5 |

Against the 2 GB pool (2.85 misses per token per layer): selfhist 37.2 / 56.4 / 68.8 / 77.5; recency 28.8 / 48.7 / 62.7 / 72.8; cross-layer 10.2 / 19.4 / 28.2 / 37.1;
random 7.3 / 14.7 / 22.0 / 29.3. Recall of all 8 needed experts (no pool): previous token's set 40.9 % (k=8), recency k=32 79.3 %, selfhist 43.7 / 62.3 / 73.6 / 81.4.

What these mean in cost: precision = recall x misses-per-layer / k. For selfhist at 4 GB and k=8 that is 0.357 x 1.25 / 8 = 5.6 %: eight experts are read to
catch 0.45 misses, an 18x read amplification; at k=32 it is 3 %. The "good" recall for recency/selfhist is mostly the pool's own ghost list (recently
evicted experts are the likely misses), so prefetching them is equivalent to a bigger pool at higher I/O cost.

**So what:** no predictor built from past routing is worth spending flash bandwidth on. Popularity from other kinds and cross-layer co-occurrence are at chance
level (7.6 and 10.6 against 8.9 random at k=8 for the 4 GB pool). The only informative signal is the prompt's own history, and its precision is ~5 %. Anything
that wants to hide miss latency by prefetch needs information the traces do not contain: the actual router logits of layer l+1 computed early from the
current hidden state (a layer-ahead lookahead), which this data cannot evaluate. Treat prefetch from history as not viable; treat lookahead as the open question for a later experiment.
Unmeasured: predictors trained on prompts and applied to the same kind (a "code" model for code) might do better than the leave-one-kind-out numbers; the data here is too small to check.

## 6. Abliterated variant (run later; result in `results/analysis/compare-q4_0-qat-vs-abl-q4_k.json`, summary in `docs/writeup.md`)

The text below was written before the run.

Disk allowed it (46 GB free, 29 GB after the 16.8 GB `...abliterated-Q4_K.gguf`), but the download is the blocker: the link delivered about
1 MB/s whether single-stream (`hf`, `curl`) or 12 parallel ranged connections, an ETA of roughly 5 hours, so the comparison was not run. The download was left
running in the background into `models/gemma-4-26b-abliterated/*.part` (`tools/trace/fetch_abliterated.py`; rename the file to the `.gguf` name
when it prints DONE). The repo lists only Q4_K and bf16, so there is no cheap matched-quantisation (Q4_0) pair; the Q4_K vs QAT-Q4_0 difference will confound
any comparison and cannot be separated from the abliteration effect without the bf16 file (~50 GB) and a requantisation.

Ready to run: `tools/trace/abliterated.sh` collects the same 12 prompts (tag `abl-q4_k`) and runs `tools/trace/compare.py`, which reports per-layer row-by-row
expert-set overlap on identical prompt tokens, Jensen-Shannon distance of the per-layer popularity distributions (against a same-model half-split reference),
skew, reuse and LRU hit rate, and the layers that differ most. Noise floor already measured on the original model: the same prompts with `-ub 64 -b 64`
(`results/traces/q4_0-qat-ub64`) give 99.35 % and 99.65 % identical expert sets on the two long prompts (long-design, long-research; shorter prompts fit one ubatch
either way) so any larger difference is not batch-shape numerics; Metal vs CPU is ~96 % (earlier check).

## What surprised me

1. Pooled routing is close to flat and the offline hot set is nearly useless (+10 points over random at 4 GB). I expected a stable "hot expert" core.
2. Most of the apparent adjacent-token reuse is working-set concentration; only ~13 points at W=1 are real token-to-token continuity.
3. LFU-aging beats LRU on all five kinds, though by small margins; the global pool is no better than per-layer.
4. Predictors from other prompts and across layers do nothing; the hit-rate gap to Belady is large and cannot be closed with these signals.

## Limits

- 12 traces (6,480 generated tokens): 2-3 per kind, one run each; kind-level differences under ~2 points are within noise. Warm statistics use tokens >= 100 only.
- Greedy decoding only; sampled decoding at temperature would diversify routing a little.
- Non-thinking answers only; thinking-mode generations (long monologues) would likely have a different working set.
- One quantisation (QAT Q4_0), on Metal. An earlier check found Metal and CPU choose the same experts on ~96 % of rows, so absolute numbers carry that noise. Batch-size changes alone (`-ub 64` vs the default) move <1 % of prompt-phase rows on the long prompts (99.35-99.65 % identical).
- The cache starts empty at the first generated token. The real engine will have the prefill's traffic in the pool and may have to spend cache on it; prefill (which touches almost all experts) is not modelled. Pool sizes are floor-rounded per layer and uniform across layers; unequal per-layer budgets (hit rate varies 62-92 % by layer at 4 GB) were not tried.
- Belady here may evict an expert it just loaded (bypass), so it is the true offline optimum for demand fetch.
- Prompt-phase layer 29 only has its last row in the trace, so it is excluded from prompt-phase statistics.
- Bytes per token are expert bytes only; no attention/shared-core streaming, no read amplification from alignment.

## Reproduce

```
scripts/apply-patches.sh && scripts/build-host.sh           # if build/host is missing
python3 tools/trace/collect.py                               # 12 traces -> results/traces/q4_0-qat/ (~17 MB, committed)
python3 -m venv .venv && .venv/bin/pip install -r tools/trace/requirements.txt
.venv/bin/python tools/trace/analyze.py                      # -> results/analysis/, docs/img/
```
