# demo-gap: Gemma 4 E4B (4B) against Gemma 4 26B on the demo-app tasks

Question: on which tasks of the demo apps does the 26B do better than the E4B, and by how much. Method and results:
`docs/notebook/04-small-vs-big.md`. Everything runs on the Mac (CPU build `build/host-cpu/bin/llama-server`), one model
process at a time, both models QAT Q4_0.

```
sh tools/demo-gap/run_all.sh                 # all of it, resumable, about 75 minutes on an M4 Pro
# then rate results/demo-gap/interpreter/blind.md into ratings.json (see judge.py) and:
python3 tools/demo-gap/judge.py score && python3 tools/demo-gap/examples.py
```

| file | what it does |
|---|---|
| `part1_e4b.py` | E4B on the 290 scored items of `tools/quality/tasks.py` (same prompts, limits, scorers); paired table against the stored 26B run. Also runs the multiple-choice set without the prefilled thought channel (the prefill breaks the E4B). |
| `items_agent.py`, `items_extract.py`, `items_digest.py`, `items_interpreter.py`, `items_share.py` | Test items with gold answers, and the system prompt, schema and token limit copied from each app's Kotlin source. |
| `build_items.py` | Writes `results/demo-gap/items/<family>.jsonl` (the messages as sent + gold). |
| `run.py` | One `llama-server` per model; `/v1/chat/completions` with the model's chat template, thinking off, temperature 0, seed 1, the app's JSON schema or grammar. `--retry-truncated N` re-generates replies that hit the app's token limit. |
| `score.py` | Code scorers per family, paired statistics, `results/demo-gap/summary.json`, `scores/*.jsonl`. |
| `judge.py` | Interpreter: `prepare` writes a blinded A/B file and a separate key; `score` joins the ratings with the key. |
| `examples.py` | `results/demo-gap/examples.md`: items where the two models differ, outputs quoted. |
| `stats.py` | Wilson interval, exact McNemar, paired bootstrap interval, sign-flip permutation test. |

Rules the runner keeps: it refuses to start while another llama process exists; the two models are never loaded
together; nothing is downloaded; the phone is not used.

Outputs in `results/demo-gap/`: `items/`, `raw/<model>/<family>.jsonl` (+ `.retry.jsonl`), `scores/`, `summary.json`,
`part1/`, `interpreter/` (`blind.md`, `ratings.json`, `key/key.json`, `scores.jsonl`), `examples.md`.
