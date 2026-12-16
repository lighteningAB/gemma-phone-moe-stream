# Gate 9: the engine service app with the GPU prompt path, on the phone

2026-12-16 15:55-16:35. APKs built from `5565828` (native: cancel wiring) and then from the readings-log commit
(`libmoeflash_jni.so` md5 `7a5a8d9f...` in the installed engine-service APK; demo-chat unchanged, md5 `28ae9a8b...`).
`adb install -r` of `dev.moeflash.engine` and `dev.moeflash.demo.chat` only; no other app touched.
Procedure: `bench/service-gpu-test.sh` (steps check, install, setup, long, short, trim, off, defaults, defaults-off,
b2b, cancel, restore, report). Battery <= 38.0 C before every model step (the gate waited where needed),
MemAvailable >= 4,000,000 kB with the model loaded, GPU zone over 105 C: 0 runs.

## App runs (TTFT = demo-chat `job started` to `first token`; 64 max tokens, greedy, raw prompt with its trailing newline)

| Tag | Model, k | Route (zone at routing) | TTFT s | Prompt part | Decode tok/s | GPU zone max: engine / 0.1 s trace | CPU zone max, throttled | MemAvailable min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long, run 1 (cold kernel cache) | prepacked, 6 | gpu (31.5 C) | 67.1 | model G 29.6 s, GPU 33.2 s | 6.47 | 82.4 / 81.3 | 108.3, yes | 3.51 GB |
| long, run 2 | prepacked, 6 | gpu (33.1 C) | 43.0 | model G 4.6 s, GPU 33.4 s, hand-off 2.3 s | 5.60 | 83.2 / (trace mixed, not used) | - | - |
| short | prepacked, 6 | cpu short (34.7 C) | 2.66 | 43 tokens 2.1 s | 11.37 | - / 63.1 | 107.9, no | 4.03 GB |
| long-off | prepacked, 6 | cpu gpu-off | 73.0 | CPU 72.0 s | 6.61 | - / 75.3 | 108.7, yes | 4.07 GB |
| long-k8 (warm phone) | plain, 8 | cpu hot (57.2 C) | 103.2 | CPU 102.2 s | 5.95 | - | - | - |
| long-k8 (cool start) | plain, 8 | gpu (40.2 C) | 40.9 | GPU 32.3 s | 6.71 | 91.5 / (trace cut) | - | - |
| long-k8-off | plain, 8 | cpu gpu-off | 105.1 | CPU 104.1 s | 5.88 | - / 79.7 | 107.9, yes | 4.27 GB |
| b2b1 | plain, 8 | gpu (41.4 C) | 40.8 | GPU 32.3 s | 6.59 | 91.1 / 90.7 | 107.1, yes | 4.10 GB |
| b2b2 (1.7 s after b2b1) | plain, 8 | cpu hot (61.1 C) | 98.4 | CPU 97.7 s (2827 tokens) | 6.21 | - / 78.9 | 107.9, yes | 4.26 GB |
| b2b3 (battery gate waited 2 min) | plain, 8 | gpu (40.6 C) | 41.0 | GPU 32.5 s | 6.95 | 93.1 / 93.1 | 107.5, yes | 4.00 GB |
| cancel 1 | plain, 8 | gpu (42.6 C) | - | stopped in GPU ubatch 2 after 512 rows | - | 88.4 / (trace cut) | - | - |
| cancel 2 | plain, 8 | gpu (34.7 C) | - | stopped in GPU ubatch 2 after 512 rows | - | 82.1 / 80.5 | 105.1, no | 4.31 GB |
| after-cancel | plain, 8 | gpu (36.3 C) | 40.0 | GPU 32.0 s | 6.58 | 87.2 / 86.0 | 107.5, no | 4.12 GB |

- GPU zone source in the app: sysfs works (`untrusted_app` reads `/sys/class/thermal`): every routing line has a zone
  value, 0 `GPU zone unknown`. Heat stop readings in the app: 317-329 per 32-33 s GPU read = one per 101-103 ms
  (`moeflash-core: GPU part: ...` lines). No heat stop happened, so the stop itself was not exercised in the app.
- Cancel (client `cancel_after_ms` 15000, 9.9-10.1 s into the GPU read): cancel request -> graph stopped 49-58 ms,
  -> job `done reason=cancelled` 1.86-2.15 s (hand-off to the decode context). Service alive, next job GPU, answer
  equal to the uncancelled runs.
- Text: prepacked k 6 GPU answer = shell `svc-long` 12:55 (same prompt tokens) = CPU (gpu-off) answer.
  Plain k 8: GPU answer equal in 4 app runs and the shell; the CPU answer differs (shell ids: first difference at
  generated token 11 of 31/33, `results/service-core-20261216-163116` vs `-163209`).
- Kernel cache: the first GPU prompt after install compiled the OpenCL kernels (model G 29.6 s, TTFT 67.1 s); later
  prompts 4.3-4.6 s.

## Files
- `logcat-1-cold-kernel-cache.txt`: the first install, setup and long run 1 (process 17818).
- `logcat-2.txt`: everything after the reinstall (process 19080). Lines up to 16:02:40 appear 2-3 times (stray
  logcat captures of the first script version; fixed in the script).
- `traces/zt-*.tsv`: 0.1 s traces `uptime G <gpu zones> C <cpu zones> F <scaling_max_freq> M <MemAvailable>`.
  Left out: long run 2 (two writers), cancel 1 and long-k8 (the step ended early, trace cut).
- Shell references at the service defaults: `results/service-core-20261216-163116` (k 8 GPU: TTFT 46.1 s incl. load,
  zone max 89.2 C engine) and `-163209` (k 8 CPU: TTFT 100.9 s).
