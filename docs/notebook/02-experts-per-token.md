# 02 - Fewer routed experts per token: quality, I/O, speed

Question: Gemma 4 26B A4B is trained with 8 routed experts per token per layer (plus the shared expert). If the engine
uses k < 8, how much quality is lost, and how much flash I/O and decode time is saved? Tested k = 8 (baseline), 6, 4, 2 on
the QAT Q4_0 model, Mac CPU build of moe-flash. Everything here is inference-time pruning of an unmodified model, no retraining.

## How k is set (no code change)

`--override-kv gemma4.expert_used_count=int:K` (the GGUF key is read in `llama-model.cpp` through `LLM_KV_EXPERT_USED_COUNT`;
`gemma4.cpp` passes `n_expert_used` to `build_moe_ffn`). `--moe-trace` confirms it: header `n_expert_used=K`, K ids per token per layer.

Weights: gemma4 calls `build_moe_ffn` with `norm_w = true`, softmax gating over all 128 logits. So the router softmax is taken over all
128 experts, the top-k are selected, and **their weights are renormalised to sum to 1** (the traces show per-record weight sum 1.0000
at k = 4). Dropping experts therefore does not shrink the MoE output; the survivors are scaled up (at k=4 by about 1/0.69 on average).
The shared expert (dense MLP branch) is unchanged. Nothing was tuned: no change to the renormalisation was tried.

## Method

- **Wikitext-2 test** (`wiki.test.raw`, fetched from the ggml-org/ci dataset on Hugging Face), `llama-perplexity -c 512 --chunks 16`:
  8,192 tokens fed, 4,096 scored (the tool scores the second half of each chunk). Same text for every k.
- **Chat text**: the 9 chat prompts below, each followed by the k=8 model's own greedy answer (`results/quality/selftext.txt`,
  6 chunks, 1,536 scored tokens). This is in-distribution for the instruction-tuned model, but it is the k=8 model's own output, so
  it is biased towards k=8. Treat its numbers as a lower bound on the damage in free text.
- Both texts also give **KL divergence** and **same-top-1 rate** against the k=8 logits (`--kl-divergence`), because
  of the wikitext result below. Every k uses the engine with a 4 GB pool (`--moe-flash-mib 4096 --moe-flash-direct --moe-flash-io-threads 4`).
- **Generations**: 9 prompts (3 prose, 3 code, 3 JSON; the collect.py corpus), Gemma turn format, greedy, 300 tokens, seed 1, per k.
  Six of them are written side by side in `results/quality/generations.md` (all nine in `results/quality/gen/k*/`).
- **I/O**: the 36 routing traces from those generations (`results/quality/gen/k*/*.trace.gz`, 2,624-2,628 generated tokens per k),
  replayed through `tools/trace/cachesim.py` LRU, per-layer pools of 9 / 19 / 39 experts (1 / 2 / 4 GB, as in note 01), empty cache at the
  first generated token. Mean over traces with equal weight. MB/token = misses x 3.345 MB summed over the 30 layers. Prompt phase excluded.
- **Speed**: Mac CPU build, 6 threads, `--moe-flash-mib 4096 --moe-flash-policy lfu --moe-flash-direct --moe-flash-io-threads 4`, bench/prompts/prose-turn.txt,
  128 tokens, n = 3 per k, interleaved, run when no other llama process was running (`tools/quality/speed.py`).

## Results

| k | wikitext PPL | KLD vs k=8 | same top-1 | chat-text PPL | KLD | same top-1 | LRU hit 1 / 2 / 4 GB | MB read / token 1 / 2 / 4 GB | decode tok/s (n=3) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | 1313 +/- 104 | 0 | 100 % | 2.60 +/- 0.18 | 0 | 100 % | 42.6 / 64.7 / 84.1 % | 461 / 284 / 128 | 25.2, 24.9, 25.1 |
| 6 | 1784 +/- 152 | 0.40 | 69.3 % | 2.79 +/- 0.21 | 0.048 | 95.0 % | 45.8 / 67.0 / 85.4 % | 326 / 199 / 88 | 30.4, 29.8, 29.8 |
| 4 | 2236 +/- 194 | 0.87 | 55.7 % | 3.16 +/- 0.24 | 0.186 | 88.6 % | 50.1 / 69.4 / 86.4 % | 200 / 123 / 55 | 37.3, 36.8, 36.8 |
| 2 | 2310 +/- 192 | 1.78 | 38.0 % | 5.34 +/- 0.46 | 0.804 | 75.4 % | 53.0 / 71.5 / 85.9 % | 94 / 57 / 28 | 44.0, 43.8, 43.2 |

(+/- is the tool's standard error over tokens; all of the same few thousand tokens, so it understates between-text variation.)

![quality and speed](../img/experts-per-token-quality-speed.png)
![io](../img/experts-per-token-io.png)

Read-outs:

- **Raw wikitext perplexity is not usable as an absolute number for this model**: the k=8 baseline is 1313 (stock llama.cpp `--no-repack`
  on 4 chunks agrees with the engine: 980 vs 961), so the instruction-tuned QAT model is simply badly calibrated on raw encyclopedia text
  with no chat turn. Ratios on it are still computed but exaggerate the damage compared with the chat-formatted text (KLD 0.40 vs 0.048 at k=6).
  I trust the chat-text column and the generations more, and say so because the chat text favours k=8.
- **I/O**: MB read per token falls roughly linearly in k at small pools (461 -> 326 -> 200 -> 94 MB at 1 GB, i.e. -29 / -57 / -80 %), and the
  hit rate rises a little (fewer distinct experts to keep). At 4 GB: 128 -> 88 / 55 / 28 MB (-31 / -57 / -78 %).
- **Speed (Mac, 4 GB pool)**: 25.1 -> 30.0 -> 36.9 -> 43.7 tok/s = x1.20 / x1.47 / x1.74. The Mac is not I/O bound at this pool
  (hit ~0.90 for k = 8, 6, 4, 0.84 for k=2 in the speed runs), so this gain is mostly less compute. On the phone, where reads dominate
  (note 01, join wait), the gain should be closer to the I/O saving; not measured, see `bench/configs/26b-flash-topk.json`.
- An earlier speed pass, run while the other agent's 26B was using the CPU, gave 6.0 / 10.3 tok/s for k = 8 / 6 and is kept only as
  `results/quality/speed-contended/`; do not use it.

## What the generations look like

`results/quality/generations.md`, 300-token greedy answers. Observations (one sample per prompt per k, read by me, no scoring):

- **k = 6**: prose, code, JSON all well formed and on topic; wording differs from k=8 from the first sentences (both are fine).
  A greedy run diverging from k=8 within a few tokens is expected given KLD 0.05.
- **k = 4**: still coherent and on topic everywhere; prose reads normally. Code has the right structure (type hints, docstrings, sort-then-merge)
  but I did not execute it; outputs are truncated at 300 tokens so parse checks are inconclusive. JSON for the people prompt is identical to k=8.
  Some answers begin with a stray `<|channel>` token or an empty "thought" (the model's thinking-channel marker); k=8 also starts with an empty thought block.
- **k = 2**: prose is fluent and sensible (printing-press essay fine), but structured output breaks: the interval-merge answer opens with a muddled
  "dictionary (or a set) to track merged intervals" explanation and the signature has a bracket error (`List[List[int]) -> ...`, a syntax error at
  line 3, which k=8 / 6 / 4 do not have); the product-list JSON turns objects into escaped strings with mixed `'` and `"`
  quoting, which k=8 and k=6 do not. The simple people-JSON prompt is still exact.

Quick automatic checks (`results/quality/gen`): no repetition loops at any k (distinct-4-gram ratio 0.93-1.00, same as k=8); JSON and Python
blocks are cut off at 300 tokens, so validity was only checkable for the people-JSON (valid at all four k).

## Verdict

| k | quality | I/O saved (vs 8) | Mac speed |
|---|---|---|---|
| 6 | small: KLD 0.05, top-1 agrees 95 % of tokens on chat text; generations fine | -29 to -31 % | x1.20 |
| 4 | noticeable: KLD 0.19, PPL +22 % on chat text; generations coherent but not identical; needs a task-level check (code, JSON) before use | -57 % | x1.47 |
| 2 | clearly degraded: PPL x2.1, code and structured JSON break | -78 to -80 % | x1.74 |

Interpretation: top-4 of 8 carry 69 % of the weight mass (note 01), and renormalising to 1 puts them at full strength, so k=4 is a plausible
operating point and k=2 is not. On a flash-bound phone k=4 would roughly halve the bytes per token; whether that is worth +22 % perplexity depends
on the task and cannot be settled from this data.

## Caveats and unverified

- 9 prompts, one greedy sample each, 300 tokens; wikitext 4,096 scored tokens, chat text 1,536 scored tokens. No task benchmark (HumanEval, MMLU, ...)
  was run, so "code breaks at k=2" rests on two or three generations.
- Chat-text numbers are measured on the k=8 model's own answers (biased in favour of k=8).
- Cache numbers come from the simulator on these 9 traces (LRU, cold, decode only); the engine's own hit rate was within 0.3 points of the simulator
  in note 01, but not re-checked per k here. The speed runs use LFU as in the phone config, the simulation LRU.
- Mac CPU speed gain mixes compute and I/O; phone speed per k not measured.
- The trace at each k is of that k's own generations (the text differs between k), so I/O savings include a small effect from different text.
- No renormalisation variants (e.g. keep the top-k weights un-renormalised, or rescale) and no per-layer k were tried. Expert-skipping by weight
  threshold (drop experts whose weight is below x) is the obvious next experiment and would give a variable k per token.

## Reproduce

```
python3 tools/quality/run_all.py --steps ppl,gen        # perplexity + KL (needs build/quality-bin/llama-perplexity), generations + traces
python3 tools/quality/selftext.py && python3 tools/quality/run_all.py --steps self
python3 tools/quality/speed.py                          # quiet Mac required
python3 tools/quality/sidebyside.py
.venv/bin/python tools/quality/analyze.py               # table, summary.json, plots
```
`wiki.test.raw` and the 1.6 GB k=8 logits file are not committed (`results/quality/wiki.test.raw` is the source text; logits go to `$KLD_BASE`).

## Follow-up: task-level check of k = 6 and k = 4 (larger perplexity slice, scored tasks, executed code)

The 9-prompt evidence above was thin, so k = 8 / 6 / 4 were re-measured on the Mac with scorable items. Same model (QAT Q4_0), same
engine flags (4 GB pool, `--moe-flash-direct`, 6 threads), one 26B process at a time, greedy (temperature 0, seed 1). k = 2 was not re-run.

Method:

- **Perplexity**: `llama-perplexity -c 512 --chunks 40` on the start of `wiki.test.raw`: 20,480 tokens fed, 10,240 scored, same text
  for every k, KL and same-top-1 against the k=8 logits (`tools/quality/ppl_big.py`). This is 2.5x the earlier slice and contains it.
- **Tasks** (`tools/quality/tasks.py`, one `llama-server` from `build/host-cpu/bin` per k, raw `/completion`, Gemma turn format;
  items sampled with a fixed seed through the Hugging Face datasets-server API by `tools/quality/build_tasks.py`):
  - 200 four-choice questions: 120 MMLU test (24 subjects) + 80 ARC-Challenge test. The model's usual empty thinking channel is
    prefilled and one token is generated under a grammar `[ABCD]`, so the score is the argmax over the four letters; no parse failures.
  - 60 GSM8K test problems, free generation ("work through it briefly, last line `Answer: <number>`"), numeric match.
  - 30 HumanEval problems, free generation of the full function; the reply's code block is run with the benchmark's unit test in a
    subprocess (`python3 -I`, temp dir, 20 s timeout). Pass = exit code 0.
  - Token limits 400 (GSM8K) / 640 (HumanEval). 13 replies hit the limit (4 / 3 / 6 at k = 8 / 6 / 4; the model sometimes rewrites its
    answer several times); those were re-generated with a 1,536-token limit and the re-run is what is scored. One reply (HumanEval/99)
    still hits 1,536 at every k and is scored as is.
- Intervals: 95 % Wilson for each accuracy; for the comparison with k=8 the paired difference on the same items (normal approximation)
  and an exact McNemar test on the discordant items (`tools/quality/tasks_report.py`, numbers in `results/quality/tasks_summary.json`).

| k | wikitext PPL (10,240 scored) | PPL ratio vs k=8 | KLD | same top-1 | multiple choice (n=200) | GSM8K (n=60) | HumanEval pass (n=30) | all 290 items |
|---|---|---|---|---|---|---|---|---|
| 8 | 606 +/- 30 | 1 | 0 | 100 % | 175, 87.5 % [82.2, 91.4] | 56, 93.3 % [84.1, 97.4] | 29, 96.7 % [83.3, 99.4] | 260, 89.7 % [85.6, 92.7] |
| 6 | 824 +/- 44 | 1.36 +/- 0.02 | 0.41 | 69.3 % | 177, 88.5 % [83.3, 92.2] | 55, 91.7 % [81.9, 96.4] | 28, 93.3 % [78.7, 98.2] | 260, 89.7 % [85.6, 92.7] |
| 4 | 1072 +/- 58 | 1.77 +/- 0.04 | 0.88 | 55.9 % | 163, 81.5 % [75.5, 86.3] | 52, 86.7 % [75.8, 93.1] | 27, 90.0 % [74.4, 96.5] | 242, 83.4 % [78.7, 87.3] |

(PPL columns are from the tool's KL mode so that all three rows use the same estimator; the plain perplexity mode reports 683 +/- 36 for
k=8 on the same tokens. Multiple choice by source: MMLU 100 / 102 / 92 of 120, ARC 75 / 75 / 71 of 80.)

Paired against k=8 on the same items (accuracy difference in points, discordant items "k=8 right only / k right only", McNemar p):

| set | k=6 | k=4 |
|---|---|---|
| multiple choice, 200 | +1.0 [-1.8, +3.8], 3 / 5, p = 0.73 | -6.0 [-10.7, -1.3], 18 / 6, p = 0.02 |
| GSM8K, 60 | -1.7 [-4.9, +1.6], 1 / 0, p = 1.0 | -6.7 [-13.0, -0.4], 4 / 0, p = 0.12 |
| HumanEval, 30 | -3.3 [-9.8, +3.1], 1 / 0, p = 1.0 | -6.7 [-15.6, +2.3], 2 / 0, p = 0.50 |
| all, 290 | 0.0 [-2.1, +2.1], 5 / 5, p = 1.0 | -6.2 [-9.8, -2.6], 24 / 6, p = 0.001 |

Read-outs:

- **k = 6 is indistinguishable from k = 8 on these tasks.** Same pooled score (260 / 290), 5 items lost and 5 gained; every per-set difference is
  inside its interval. What this rules out is a pooled loss larger than about 2 points; a 1-point loss would not be visible at this n.
- **k = 4 loses about 6 points, and that is not noise when pooled**: 24 items lost against 6 gained (p = 0.001), interval -9.8 to -2.6 points.
  The multiple-choice drop on its own is significant (p = 0.02). GSM8K and HumanEval each move in the same direction by a similar amount
  (-6.7 points, no item gained in either) but with n = 60 and n = 30 neither is significant alone; in particular "code pass rate 90 % vs 96.7 %" is
  2 problems and must not be quoted as a measured code regression.
- The k=4 failures are wrong answers, not broken output: all three HumanEval failures at k=4 are assertion failures in code that parses and runs
  (the k=8 failure is too); no syntax errors after the truncation re-run, and every GSM8K reply at every k ends in an `Answer:` line. k=4 is also
  wordier: mean reply length 217 vs 178 tokens on GSM8K and 375 vs 285 on HumanEval, which eats part of its speed advantage on such tasks.
- Raw-wikitext perplexity agrees in direction and remains a poor absolute measure for this model (606 at k=8). The ratios (x1.36, x1.77) and
  same-top-1 (69 %, 56 %) reproduce the earlier slice (x1.36, x1.70; 69 %, 56 %) with tighter errors, and again overstate the damage relative
  to the task scores: k=6 changes the top token on 31 % of raw-text positions and no task score.

Updated verdict: k = 6 is usable as a default on this evidence (no measurable task loss, -30 % I/O). k = 4 is usable only where a loss of roughly
3 to 10 points of accuracy on knowledge and reasoning questions is acceptable for -57 % I/O; it is a quality/speed trade, not a free setting.

Limits: one model file, one quantisation, greedy only, English only; 30 code problems is too few to say anything about code beyond "no collapse";
HumanEval, MMLU, ARC and GSM8K are public and may be in the training data, which inflates absolute scores but applies equally to every k; the
multiple-choice score reads one constrained token after a prefilled empty thinking channel, so it does not test long generation. Nothing was run on the phone.

```
python3 -I tools/quality/build_tasks.py                               # item sets -> results/quality/tasks/data/
python3 tools/quality/tasks.py                                        # k = 8, 6, 4; about 70 min
python3 tools/quality/tasks.py --sets gsm,code --retry-truncated 1536
python3 tools/quality/ppl_big.py                                      # about 12 min, 5 GB of k=8 logits in $KLD_BIG
python3 tools/quality/tasks_report.py
```
