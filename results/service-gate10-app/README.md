# Gate 10 A: heat stop inside the service app

2026-12-16 16:54-17:02 (phone clock). `bench/service-gpu-test.sh` steps `setup`, `defaults`, `warm` (TRY=1), `long` x2,
`restore`, `report`; OUT was `build/service-gpu-test-g10` (copied here). Installed APKs unchanged since gate 9 (no
install). Service pid unchanged for all 5 jobs. Settings at the end: Auto, k 8, model '' , expert '' (defaults), model unloaded.

New step `warm`: one k 8 GPU job from a cool start (GPU zone <= 42 C), then the same long prompt as soon as the GPU
zone first reads <= 50 C (poll every ~1 s; refuse if that reading is < 44 C). Battery <= 38.0 C and the memory gate
as for every step. No temperature override.

| job | tag | start | route, zone at routing | GPU rows | heat stop | TTFT s | decode tok/s | engine max | 0.1 s trace GPU max | CPU max, throttled | MemAvail min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | svc-app-long-k8 (defaults) | batt 31.0, zone <= 42 | gpu, 42.2 | 2721 | no | 40.86 | 6.51 | 87.2 | 86.8 | 107.1, yes | 4.13 GB |
| 16 | svc-app-heat1 | batt 33.0, zone <= 42 | gpu, 38.2 | 2721 | no | 40.94 | 6.49 | 87.2 | 88.4 | 107.5, yes | 4.10 GB |
| 17 | **svc-app-warm1** | batt 34.0, poll 56.4 / 53.2 / 51.3 / **49.7** C (1 s apart), 5.9 s after job 16 | gpu, 49.7 | **1536** of 2721 | **yes: 96.7 C >= 95 inside GPU ubatch 4** (202 readings) | **75.45** | 5.95 | 96.7 | 95.9 | 108.7, yes | 4.13 GB |
| 18 | svc-app-long (next job) | batt 38.0, zone <= 45 | gpu, 45.7 | **2048** of 2721 | **yes: 99.0 C inside GPU ubatch 5** (226 readings) | 59.13 | 5.96 | 99.0 | 97.1 | 107.9, yes | 4.03 GB |
| 19 | svc-app-long (after) | batt 37.0, zone <= 42 | gpu, 41.8 | 2721 | no | 40.90 | 6.44 | 94.3 | 92.7 | 107.1, yes | 3.96 GB |

- Job 17 split: GPU 1536 rows in 20.7 s (model G 4.5 s, hand-off 2.2 s), CPU 1186 rows in 46.4 s, chunk total 74.5 s.
  TTFT 75.45 s vs no-stop 40.86-40.94 s (this gate) and CPU route 98.4-105.1 s (gate 9 app, k 8).
- Zone around the stop (0.1 s trace, max of the gpu zones, s from the trace start ~ job start): sawtooth 74-96 C from
  ~23 s; readings >= 95: 24.15 (95.9), 25.30 (95.1), 25.69 (95.1); graph stopped ~25.95 s after job start (logcat);
  after it the zone fell to 62-67 C within 1-2 s. Trace max 95.9, engine max 96.7.
- Answer text: job 17 = the CPU-route k 8 answer of gate 9 (`svc-app-long-k8-off`); jobs 15/16/18/19 = the GPU no-stop answer.
- Service alive after both stops; no error, no fallback, 0 `GPU zone unknown`, GPU zone over 105 C: 0.
- `report` MISSING lines are steps not run here (short, trim, off; OpenCL load lines are from the gate 9 process start).
- `traces/zt-svc-app-long.tsv` is job 19 (the tag was reused; job 18's trace was overwritten; its summary line is in `after-stop.out`).
