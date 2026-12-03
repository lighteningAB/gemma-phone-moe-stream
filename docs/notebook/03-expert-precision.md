# 03 - Lower precision for the routed experts only

Question: keep the core (everything except the routed-expert FFN tensors) at the QAT Q4_0 weights and requantize only the
routed experts to fewer bits. How much smaller does one expert get (fewer bytes read per miss, more experts per GB of pool), and
how much quality is lost? Mac only, CPU build, 2026-12-03. Nothing in `engine/` or `patches/` was changed.

## What the expert tensors are

`models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf` (14.44 GB): core 1.59 GB, routed experts 12.85 GB in 60 tensors, two per layer:

| tensor | shape | type | bytes per layer | share of an expert |
|---|---|---|---|---|
| `blk.N.ffn_gate_up_exps.weight` | [2816, 1408, 128] | Q4_0 | 285.5 MB | 2/3 |
| `blk.N.ffn_down_exps.weight` | [704, 2816, 128] | Q4_0 | 142.7 MB | 1/3 |

(plus a 128-entry F32 `ffn_down_exps.scale`, which stays in RAM). One expert = 3.190 MiB (3.345 MB) per layer, 321 experts per GiB.
The engine (`moe-flash-model.cpp`) streams whatever `ffn_gate_up_exps / ffn_gate_exps / ffn_up_exps / ffn_down_exps` tensors a layer
has and takes offsets and sizes from the GGUF; it has no type check. The pool is a plain CPU tensor of the same ggml type, and
`ggml_mul_mat_id` on the CPU has a dot product for every quantized type, so any type llama-quantize can write runs. Checked first on
Granite (experts at Q3_K and Q2_K: engine output identical to stock), then on every 26B variant below.

**Limit found: `ffn_down_exps` cannot go below Q4_0 in this llama.cpp.** Its row length is 704. Every type under 4 bits that is
practical (Q3_K, Q2_K, all IQ types, TQ) uses 256-weight blocks and needs the row length to be a multiple of 256; llama-quantize
falls back to Q4_0 for it (the abliterated Q4_K file shows the same thing: its `ffn_down_exps` are Q5_0 / Q8_0 fallbacks). The only
sub-4-bit type that fits 704 is `Q2_0` (64-weight blocks, plain 4-level uniform, 2.25 bpw), not tried: without training for it, it
would be far worse than Q2_K. So one third of every expert stays at 4.5 bits, and the most the K / IQ types can save is on the other
two thirds. Getting past this needs a format or engine change (for example storing the down projection transposed or padded to 768
columns, or a 3-bit type with 32- or 64-weight blocks); not done, as instructed.

## How the variants were made

No unquantized 26B source is on disk (the "unquantized" in the abliterated file name refers to its upstream; the file itself is Q4_K
and was not used). So all variants are **requantized from the Q4_0 file** (`--allow-requantize`): Q4_0 is decoded to float and
quantized again, which stacks a second rounding error on the first and throws away what QAT tuned the weights for. A proper
run would start from the QAT-unquantized checkpoint (a download of roughly 50 GB, not done). Treat the quality numbers as
pessimistic for that reason.

    llama-quantize --allow-requantize [--imatrix results/precision/gate_up.imatrix.gguf] \
        --tensor-type ffn_gate_up_exps=TYPE --tensor-type ffn_down=q4_0  SRC OUT Q4_0 6

`tools/quality/precision_all.sh` does this per variant. `tools/quality/precision_same_core.py` confirms that in every variant
628 of 658 tensors are byte-identical to the source and only the 30 `ffn_gate_up_exps` differ. (The `ffn_down=q4_0` pin matters:
with an importance matrix llama-quantize otherwise turns the first three layers' `ffn_down` and `ffn_down_exps` into Q4_1. The first
pass had that and was thrown away.)

Importance matrix ("-im" variants): `llama-imatrix` on the all-Q4_0 model, 64 chunks x 512 tokens of `wiki.test.raw` starting at
character 600,000 (the quality slice is the first ~8k tokens of the same file: same kind of text, different passage).
282 of the entries have partial data: some experts were never routed to in 32k tokens (worst layer: 11 of 128), those are
quantized without weights. IQ3_XXS requires an importance matrix.

## Method

Same as note 02, same binaries (`build/quality-bin`), engine with a 4 GB pool for the quality runs:

- wikitext: `llama-perplexity -c 512 --chunks 16`, 4,096 scored tokens, KL divergence and same-top-1 against the saved logits of
  the all-Q4_0 model (`quality-k8.kld` from note 02).
- chat text: `results/quality/selftext.txt` (1,536 scored tokens) against `quality-k8-self.kld`. It is the Q4_0 model's own
  output, so it favours the baseline.
- engine check: `bench/prompts/prose.txt`, 96 greedy tokens, `--no-repack`, the GGUF fully in RAM (stock path) vs
  `--moe-flash-mib 4096 --moe-flash-direct --moe-flash-io-threads 4`; output must be byte-identical.
- Driver: `tools/quality/precision_run.py` (one 26B process at a time, waits for other llama jobs). Raw logs and `summary.json`
  per variant in `results/precision/<variant>/`.

## Results

"bpw gate_up" is the type's bits per weight; "bpw expert" is the average over the whole expert including the Q4_0 down tensor.
Slots = experts per layer in a 4096 MiB pool.

| gate_up type | bpw gate_up | bpw expert | file GB | MiB per expert | vs Q4_0 | experts per GiB | slots at 4 GB | wiki PPL | wiki KLD | wiki top-1 | chat PPL | chat KLD | chat top-1 | engine = RAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q4_0 (baseline) | 4.50 | 4.50 | 14.44 | 3.190 | 100 % | 321 | 42 | 1527 | 0 | 100 % | 2.675 | 0 | 100 % | identical |
| Q3_K | 3.44 | 3.79 | 12.42 | 2.688 | 84.3 % | 381 | 50 | 1502 | 0.306 | 72.4 % | 2.704 | 0.045 | 94.1 % | identical |
| Q3_K-im | 3.44 | 3.79 | 12.42 | 2.688 | 84.3 % | 381 | 50 | 1541 | 0.250 | 75.7 % | 2.705 | 0.031 | 95.4 % | identical |
| IQ3_XXS-im | 3.06 | 3.54 | 11.70 | 2.511 | 78.7 % | 408 | 54 | 1551 | 0.319 | 71.9 % | 2.795 | 0.048 | 94.6 % | identical |
| Q2_K | 2.63 | 3.25 | 10.87 | 2.304 | 72.2 % | 444 | 59 | 1398 | 0.516 | 66.0 % | 2.878 | 0.104 | 92.0 % | identical |
| Q2_K-im | 2.63 | 3.25 | 10.87 | 2.304 | 72.2 % | 444 | 59 | 1495 | 0.415 | 67.4 % | 2.861 | 0.092 | 92.2 % | identical |

Top-1 standard errors are 0.5-0.7 points, so Q3_K vs Q3_K-im on chat text (94.1 vs 95.4) is inside the noise; the KLD difference is not.

Read-outs:

- **The saving is small because of the 704-column limit**: Q3_K makes an expert 16 % smaller, Q2_K 28 %. If the down tensor
  could follow, the same types would give 24 % and 42 %.
- **Quality cost is of the same order as dropping experts** (note 02, same texts): Q3_K-im sits a little better than k=6
  (chat KLD 0.031 vs 0.048, top-1 95.4 vs 95.0 %; wiki KLD 0.25 vs 0.40), Q2_K-im between k=6 and k=4 (chat KLD 0.092 vs 0.048 / 0.186).
  But k=6 cuts I/O by about 30 % and compute too, for free and with no second file; Q3_K-im cuts expert bytes by 16 %. On these
  numbers lower expert precision is the worse trade than fewer experts, at least when requantizing from Q4_0.
- **Importance matrix helps** (KLD -20 to -30 % for Q3_K, -10 to -20 % for Q2_K) and costs nothing at run time.
- **IQ3_XXS is not worth it**: 6.6 % smaller than Q3_K, worse than Q3_K-im on every measure, 7 minutes to quantize instead of 1.
- **Wikitext perplexity is useless here** (as in note 02): it goes *down* for Q2_K while KLD and top-1 clearly get worse. Note also that
  the tool prints "Mean PPL(Q)" 1527 for the baseline against its own logits (KLD 0, top-1 100 %) but "PPL(base)" 1313: the two are
  not computed the same way. The baseline row above uses 1527 so that the column is like for like. Note 02's table lists 1313 for
  k=8 next to PPL(Q) values for the other k, which overstates the wikitext ratios there; its KLD and top-1 columns are unaffected.
- **Generation**: with the chat template (`tools/quality/precision_gen.py`, prose and code prompt, 200 tokens) Q3_K-im and Q2_K-im
  give fluent, correct-looking answers close to the baseline's (`results/precision/*/gen-*.txt`). On the *raw* prompt of the
  engine check (no chat turn, out of format for this model) Q2_K without importance matrix and IQ3_XXS-im fell into repetition loops
  ("colors-colors-...", "01:01:..."), Q3_K, Q3_K-im and Q2_K-im did not. Two prompts and one fragile case are not a quality
  evaluation; the task sets of note 02 (`tasks.py`) were not run on the variants.
- **I/O in the engine check** (prompt + 96 tokens, 4 GB pool, Mac): bytes read 17.2 GB baseline, 12.1 GB Q3_K-im (-29 %), 9.5 GB
  Q2_K-im (-45 %); decode hit rate 0.860 -> 0.895 -> 0.913. Smaller experts help twice: fewer bytes per miss and more slots, so fewer
  misses. That is one prompt, n = 1; the cut is larger than the per-expert size ratio because of the extra slots.
- Mac decode speed in these short runs is noisy (n = 1 each, 28-34 tok/s across all files in the engine check); no slowdown from the
  K-quant experts is visible, but this is not a benchmark. Phone speed was not measured (no phone work in this task); K-quant dot
  products on ARM are not the tuned Q4_0 path, so that needs its own run.

## Engine check

Pass for all six files: stock in RAM and engine with a 4 GB pool and direct reads give byte-identical text. No engine or patch change
was needed.

## Files

Disk space allowed two variants to stay (8.5 GiB free afterwards); the others were deleted after their runs and take 1-7 minutes to
rebuild with `tools/quality/precision_all.sh TYPE[-im]` (`KEEP=1` keeps the file).

- `models/gemma-4-26b-precision/gemma-4-26B-core-q4_0-gate_up_exps-q3_k-im.gguf` (12,417,250,528 bytes)
- `models/gemma-4-26b-precision/gemma-4-26B-core-q4_0-gate_up_exps-q2_k-im.gguf` (10,870,928,608 bytes)
- `results/precision/gate_up.imatrix.gguf` (importance matrix, 114 MB), `results/precision/imatrix-text.txt`
- Tools: `tools/quality/precision_gguf.py` (GGUF sizes, no numpy), `precision_same_core.py`, `precision_run.py`, `precision_imatrix.py`,
  `precision_gen.py`, `precision_all.sh`; quantize / imatrix binaries in `build/precision/bin`.

## Not done

- Variants from an unquantized source (needs the ~50 GB download). This is the main caveat on every quality number.
- `ffn_down_exps` below Q4_0 (blocked by the 704-column shape, see above).
- IQ2 types, Q2_0, task-level scoring (`tasks.py`), a larger perplexity slice, phone speed and thermal runs, cache simulation on
  routing traces (routing changes slightly with the weights, the traces of note 01 are for Q4_0).
