# Gate 9: Android service wiring (native path checked from a shell)

The app itself was not installed or started (no go-ahead). What ran:

## Phone: moeflash-core-test (the service's native code from a shell)

Binary `android/build/native-arm64-v8a/moeflash-core-test` (stripped, md5 `be8a8336ee0d58971e20806e5af20daa`), the same
`moeflash-core.cpp` + `opencl-loader.c` objects that `libmoeflash_jni.so` (md5 `35289e08ef39cbeffcbafe5e7822a667`, in the
APK) links. Config `bench/configs/service-core.json`, through `bench/prod-run.sh` -> `bench/run.py`, one job at a time.
26B prepacked, k 6, pool 4096, 6 threads, c 4096, greedy, `--gpu auto`, stage = the stamped expert file next to it.

| Run dir | id | Prompt tokens | Route | TTFT s | GPU rows / read s | Decode tok/s | Zone start / max (engine, 0.1 s trace) | ids vs gate 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| service-core-20261216-125524 | svc-long (no --trim-newline) | 2722 | gpu, ub 512, no stop | 42.58 | 2721 / 32.84 | 7.64 | 40.6 / 83.6, 82.4 | 33/33 = g8-long ids 2..34 (the trailing newline is in the prompt, so g8's first id `\n` is not generated) |
| service-core-20261216-125701 | svc-long | 2721 | gpu, ub 512, no stop | 42.60 | 2720 / 33.10 | 7.55 | 43.0 / 85.2, 85.6 | 34/34 identical to g8-long (120522) |
| service-core-20261216-125750 | svc-short | 42 | cpu (short) | 4.82 | - | 11.58 | 48.9 / -, 68.6 | 64/64 identical to g8-short (122241) |

Both long runs: `OpenCL loaded from libOpenCL.so (36 functions)` (dlopen from the shell namespace), Adreno 825 selected,
GPU zone read from sysfs by the session, MemAvailable 5.33-5.41 GB at the routing decision, battery 29-33 C at start,
`throttled=no`, CPU zone max 105.9-107.5 C (harness), GPU zone max 81.7-84.8 C (harness). `traces/`: 0.1 s GPU zone traces.

## Mac: the same core built against build/host-cpu (Granite 1B MoE)

`mac/*.txt` (hybrid lines, metrics, ids), `mac/mac-runs.sh`. The Mac build links `opencl-loader-none.c`; the GPU side is
the engine's host test device (`--stage host`) with a fixed test zone (`--test-zone 40`, a driver-only hook) and
`--test-min-tokens 16`. 54-token prompt, 24 tokens. All ids equal across A, B, E, H, I, C job 1, F jobs 0 and 1.

| Case | Result |
| --- | --- |
| A `--gpu off` | cpu (gpu-off) |
| E auto, no zone source | cpu (short: threshold 1221 > 54) |
| B auto, zone 40 | gpu, 53 rows, ub 512 |
| H auto, zone 60 | cpu (hot) |
| I `--test-fail 3`, 2 jobs | job 0: fell back (gpu-failed), answer equal; job 1: cpu (gpu-off) |
| C `--test-fail 5`, 2 jobs | job 0: error `code -4` reported, engine kept; job 1: cpu (gpu-off), answer equal |
| F 2 jobs, `--cache`, release_gpu after each | job 0 gpu; job 1 reuses 53 tokens, reads 1 (short) |
