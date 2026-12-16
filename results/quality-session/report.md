
### Set `base`: 11 items through llama-moe-session (defaults) vs gate 4 CPU (`--hybrid-prefill off`)

| part | n | CPU right | session right | both | CPU only | session only | both wrong | McNemar p | same reply text |
|---|---|---|---|---|---|---|---|---|---|
| all | 11 | 10 | 10 | 10 | 0 | 0 | 1 | 1.00 | 11 |
| CPU route | 11 | 10 | 10 | 10 | 0 | 0 | 1 | 1.00 | 11 |
| multiple choice | 7 | 6 | 6 | 6 | 0 | 0 | 1 | 1.00 | 7 |
| GSM8K | 3 | 3 | 3 | 3 | 0 | 0 | 0 | 1.00 | 3 |
| HumanEval | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 1.00 | 1 |

Flipped: none

Gate 4 GPU-prompt side (llama-moe-hybrid, ub 1024) on the same 11 items: 10 right; session reply text equal to it in 10.

| route (why, ubatch) | items | heat stops | fell back | TTFT median s [min, max] | chunk first token median s | zone at chunk C [min, max] | engine heat max C (max) | harness GPU zone max C (max) |
|---|---|---|---|---|---|---|---|---|
| cpu (short, 512) | 11 | 0 | 0 | 6.96 [5.95, 15.33] | 5.97 | 41.8, 43.4 | -1000.0 | 79.3 |

Heat stops: 0 
GPU zone max over all items (harness 0.5 s): 79.3 C; CPU zone max: 107.9 C; replies at the token limit without EOG: 0 []
CPU-routed items with reply text equal to gate 4 CPU: 11 of 11

### Set `long`: 40 items through llama-moe-session (defaults) vs gate 4 CPU (`--hybrid-prefill off`)

| part | n | CPU right | session right | both | CPU only | session only | both wrong | McNemar p | same reply text |
|---|---|---|---|---|---|---|---|---|---|
| all | 40 | 30 | 31 | 30 | 0 | 1 | 9 | 1.00 | 26 |
| GPU route | 40 | 30 | 31 | 30 | 0 | 1 | 9 | 1.00 | 26 |
| multiple choice | 24 | 16 | 16 | 16 | 0 | 0 | 8 | 1.00 | 24 |
| GSM8K | 16 | 14 | 15 | 14 | 0 | 1 | 1 | 1.00 | 2 |

Flipped: `L-gsm-1080` (session right; CPU `36000`, session `72000`, route gpu)

Gate 4 GPU-prompt side (llama-moe-hybrid, ub 1024) on the same 40 items: 31 right; session reply text equal to it in 31.

| route (why, ubatch) | items | heat stops | fell back | TTFT median s [min, max] | chunk first token median s | zone at chunk C [min, max] | engine heat max C (max) | harness GPU zone max C (max) |
|---|---|---|---|---|---|---|---|---|
| gpu (gpu, 512) | 40 | 0 | 0 | 43.11 [41.97, 44.29] | 42.12 | 39.8, 43.8 | 93.5 | 92.3 |

Heat stops: 0 
GPU zone max over all items (harness 0.5 s): 92.3 C; CPU zone max: 108.3 C; replies at the token limit without EOG: 0 []
`--hybrid-gpu off` check: 2 items, reply text equal to gate 4 CPU in 2; same ids as the default session run in 1 of 2.
