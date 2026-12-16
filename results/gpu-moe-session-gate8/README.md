# Gate 8: heat signal and default runs

- `replay-fast.tsv`, `replay-fast-every2.tsv`: bench/heat-replay.py over the gate 6/7 fast zone traces (0.13 s), rules
  single / k-of-n / k-in-window / moving mean. `replay-harness*.tsv`: the same over every bench/run.py samples.tsv
  with a GPU zone >= 80 C (0.55 s; time-window rules see ~1/5 of the readings a 100 ms sampler sees).
- `replay-g8.tsv`: the chosen rule (2 readings >= 95 C within 1 s) and the old one over the gate 8 traces.
- `table.md`: every gate 8 phone run (bench/prod-g7.py). `force.md`: teacher-forced sessions per position
  (bench/prod-g8-force.py) against g7-chat-off, plus the two unforced gate 7 stop sessions for comparison.
- `traces/`: zt (0.13 s zone trace), mem/vm of the gate 8 runs; zt-g7-long-112636 and zt-g7sk-ub512-112803 are the
  gate 7 skeptic's traces (results committed in a735481, traces not).
