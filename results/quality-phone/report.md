
### Set `base`: 290 paired items (cpu done 290, gpu done 290)

| part | n | CPU right | GPU-prompt right | both right | CPU only | GPU only | both wrong | diff, points [95% CI] | McNemar p | same reply text |
|---|---|---|---|---|---|---|---|---|---|---|
| multiple choice | 200 | 176 (88.0%) | 176 (88.0%) | 175 | 1 | 1 | 23 | +0.0 [-1.4, +1.4] | 1.00 | 198 |
| GSM8K | 60 | 55 (91.7%) | 54 (90.0%) | 53 | 2 | 1 | 4 | -1.7 [-7.3, +4.0] | 1.00 | 27 |
| HumanEval | 30 | 28 (93.3%) | 29 (96.7%) | 28 | 0 | 1 | 1 | +3.3 [-3.1, +9.8] | 1.00 | 20 |
| all | 290 | 259 (89.3%) | 259 (89.3%) | 256 | 3 | 3 | 28 | +0.0 [-1.7, +1.7] | 1.00 | 245 |

Flipped items: `mmlu-783` (GPU right; CPU `C`, GPU `B`); `mmlu-8946` (CPU right; CPU `A`, GPU `C`); `gsm-413` (CPU right; CPU `25`, GPU `250`); `HumanEval_99` (GPU right; CPU `SyntaxError: '(' was never closed`, GPU `pass`); `gsm-1080` (GPU right; CPU `12000`, GPU `72000`); `gsm-234` (CPU right; CPU `21`, GPU `14`)

Multiple choice, letter logits: answer letter differs in 2 of 200; CPU top-two letter margin under 1.0 in 13, under 0.5 in 8; |margin change| mean 0.350, max 1.820.
- `mmlu-783`: CPU C (margin 0.011, wrong), GPU B (margin 1.122, right)
- `mmlu-8946`: CPU A (margin 0.478, right), GPU C (margin 0.269, wrong)

| side | prompt tokens | prompt s (tok/s) | model G load s | hand-off s | generated | decode s (tok/s) | sum of item times s | still truncated |
|---|---|---|---|---|---|---|---|---|
| cpu | 35281 | 1059 (33.3) | 0 | 0 | 19857 | 2009 (9.9) | 3073 | 1 |
| gpu | 35281 | 859 (41.1) | 163 | 7 | 19399 | 1952 (9.9) | 2818 | 0 |

Mac k = 6 run of note 02 on the same 290 items: 260 right; phone CPU 259; same verdict on 287.

### Set `long`: 40 paired items (cpu done 40, gpu done 40)

| part | n | CPU right | GPU-prompt right | both right | CPU only | GPU only | both wrong | diff, points [95% CI] | McNemar p | same reply text |
|---|---|---|---|---|---|---|---|---|---|---|
| multiple choice | 24 | 16 (66.7%) | 17 (70.8%) | 16 | 0 | 1 | 7 | +4.2 [-3.8, +12.2] | 1.00 | 23 |
| GSM8K | 16 | 14 (87.5%) | 14 (87.5%) | 14 | 0 | 0 | 2 | +0.0 [+0.0, +0.0] | 1.00 | 2 |
| all | 40 | 30 (75.0%) | 31 (77.5%) | 30 | 0 | 1 | 9 | +2.5 [-2.3, +7.3] | 1.00 | 25 |

Flipped items: `L-mmlu-1654` (GPU right; CPU `C`, GPU `A`)

Multiple choice, letter logits: answer letter differs in 1 of 24; CPU top-two letter margin under 1.0 in 5, under 0.5 in 3; |margin change| mean 0.478, max 1.032.
- `L-mmlu-1654`: CPU C (margin 0.608, wrong), GPU A (margin 0.994, right)

| side | prompt tokens | prompt s (tok/s) | model G load s | hand-off s | generated | decode s (tok/s) | sum of item times s | still truncated |
|---|---|---|---|---|---|---|---|---|
| cpu | 111770 | 2898 (38.6) | 0 | 0 | 2842 | 373 (7.6) | 3272 | 0 |
| gpu | 111770 | 907 (123.3) | 154 | 2 | 2683 | 322 (8.3) | 1231 | 0 |
