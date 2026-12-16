### Long set at k 8 plain: 40 items, llama-moe-session defaults (GPU route by the policy)

CPU k 8 side run on 10 items (rule: k 8 session answer wrong, or scored answer differs from the k 6 session run: 10 items; missing none).

| side | n | right |
|---|---|---|
| k 8 session (GPU route) | 40 | 34 |
| k 8 CPU (run items + rule) | 40 | 32 |
| k 6 session (gate 8) | 40 | 31 |
| k 6 CPU (gate 4) | 40 | 30 |

k 8 session vs k 8 CPU: both right 32, CPU only 0 (complete), session only 2 (lower bound), both wrong 6, McNemar p 0.50.
Scored answer of k 8 session = k 6 session in 34 of 40; reply text equal to k 6 session in 25.

| item | k 6 session | k 8 session | k 8 CPU | k 8 session = k 8 CPU text |
|---|---|---|---|---|
| `L-mmlu-11564` | A (wrong) | B (ok) | A (wrong) | False |
| `L-gsm-1080` | 72000 (ok) | 36000 (wrong) | 36000 (wrong) | True |
| `L-mmlu-1654` | C (wrong) | A (ok) | A (ok) | True |
| `L-mmlu-1692` | C (wrong) | C (wrong) | C (wrong) | True |
| `L-mmlu-783` | A (wrong) | A (wrong) | A (wrong) | True |
| `L-gsm-1042` | 3.50 (wrong) | 3.5 (wrong) | 3.5 (wrong) | False |
| `L-mmlu-8946` | C (wrong) | C (wrong) | C (wrong) | True |
| `L-mmlu-12445` | B (wrong) | A (ok) | A (ok) | True |
| `L-mmlu-2463` | D (wrong) | D (wrong) | D (wrong) | True |
| `L-arc-Mercury_7139878` | D (wrong) | C (ok) | D (wrong) | False |

| route (why, ubatch) | items | heat stops | fell back | TTFT median s [min, max] | zone at chunk C [min, max] | engine heat max C | harness GPU zone max C |
|---|---|---|---|---|---|---|---|
| gpu (gpu, 512) | 40 | 0 | 0 | 45.43 [45.05, 48.23] | 42.6, 44.2 | 93.9 | 93.9 |

Heat stops: 0 
CPU k 8 TTFT median 102.75 s [101.63, 106.09] (n 10); routes ['gpu-off'].
