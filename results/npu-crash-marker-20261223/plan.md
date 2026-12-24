# Phone run plan: crash marker on the NPU (written before the first run)

Phone 3 (Nothing Phone 3, SM8735, V73, 16 GB), Gemma E4B Q4_0, Neural chip Auto, app built from this branch with #20's
native library (libmoeflash_jni.so SHA-256 ba6fda0c3683..., the same native code as main d3f5c964).
Hard stops (S2's sampler `mapkit sample`, running during every case): battery 45.0 C, MemAvailable under 500 MB.

The question first: **are Android's exit records reliable enough on Phone 3?** For each way the app ends, record what
`dumpsys activity exit-info dev.moeflash.engine` says for that pid, and what the app made of it at the next start.

| Case | How | Expected exit record | Expected app result |
|---|---|---|---|
| 1 crash in a reply | `npu_crash_in reply`, then a demo-chat message | CRASH_NATIVE, signal 6 | NPU off at the next start; screen says how to get it back; the next load is on the CPU |
| 2 get it back | `npu_check rerun` (the button's action) | - | check runs and passes; NPU again |
| 3 kill -9 in a reply | `kill -9` of the engine (run-as) after the first token | SIGNALED 9 (or a stop reason) | a stop: NPU stays on |
| 4 low-memory kill in a reply | a reply, then `mapkit burstp 8192 1000 10 2`; up to 3 tries | LOW_MEMORY (or SIGNALED 9) | a stop: NPU stays on. If Android never kills the engine in 3 tries, say so |
| 5 two stops in the check | `npu_check_delay_ms 20000` + rerun, kill -9 during the delay; twice | SIGNALED 9 | 1st: tried again; 2nd: NPU off ("2 times in a row") |
| 6 crash in a load | `npu_crash_in load`, unload, load | CRASH_NATIVE | NPU off |
| 7 crash in an unload | `npu_crash_in unload`, unload | CRASH_NATIVE | NPU off (a crash; a memory kill in an unload would not count) |
| 8 rotation | engine started with `npu_check rerun`, then rotated twice | - | one check only |
| 9 button text | tap Neural chip | - | "For dense models; applies at the next reply or Load." |

After each case that turns the NPU off: `npu_check rerun`, so the next case starts from a passed check.
At the end: Neural chip back to Auto, crash hook off, rotation back, a passed check, one normal reply.

Logs kept in the repo: the engine's own lines (MoeEngine, MoeDemo) and the exit records of dev.moeflash.engine only.
No full system logs.
