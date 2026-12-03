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
