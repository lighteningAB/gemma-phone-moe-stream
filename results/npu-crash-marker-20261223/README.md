# Crash marker on the NPU: Phone 3 run, 2026-12-23

**Result:** every case in `plan.md` behaved as planned. Android's exit records on Phone 3 were reliable in all 15
deaths we caused (14 in `logs/*.txt`; the first `kill -9` run's own file was overwritten by its repeat, whose file
still lists that record as #1): each had the right pid, a time after the marker, and the reason we expected
(SIGABRT: CRASH_NATIVE 4 times; kill -9: SIGNALED 9 six times; memory: LOW_MEMORY 5 times). None was missing.

Phone 3 (Nothing Phone 3, SM8735, V73, 16 GB), Gemma E4B Q4_0, Neural chip Auto.
- App: branch `t3/npu-crash-marker` (APK d0676094c4cf from case 7 on; 19f98d48d9d7 before it, which differs only in
  the debug crash hook, see below).
- Native library: #20's build, libmoeflash_jni.so SHA-256 ba6fda0c3683..., the same native code as main d3f5c964.
- Hard stops (battery 45 C, MemAvailable under 500 MB) were on in every case and never triggered. Battery 36-39 C.

## What happened in each case

| Case | What we did | Android's exit record | What the app did at the next start |
|---|---|---|---|
| 1 | native abort (SIGABRT) during an NPU reply | CRASH_NATIVE, status 6 | NPU off; screen: "NPU off: the app crashed during an NPU reply (native crash, signal 6), 2026-12-23. To use the NPU again, tap Re-run NPU check." Next load on the CPU |
| 2 | Re-run NPU check | - | check passed (16 of 16); next reply on the NPU, 15.7 tok/s |
| 3 | `kill -9` during an NPU reply | SIGNALED, status 9 | "killed (signal 9) (STOP) -> NPU tried again"; next load on the NPU |
| 4 | 8 GiB taken in 1 s by another program during an NPU reply (S2's `mapkit burstp`) | LOW_MEMORY | "low memory (STOP) -> NPU tried again"; next load on the NPU |
| 5 | `kill -9` during the check, twice in a row | SIGNALED 9, twice | 1st: "end 1 of 2 in a row, NPU tried again"; 2nd: NPU off, "the app ended during the NPU check 2 times in a row (last: killed (signal 9))" |
| 6 | native abort during an NPU load | CRASH_NATIVE, status 6 | NPU off |
| 7 | native abort during an NPU unload | CRASH_NATIVE, status 6 | NPU off |
| 8 | engine opened with "re-run check + load", then rotated 4 times | - | 1 check, 1 load (the old code ran the intent again at each rotation) |
| 9 | Neural chip button | - | "Neural chip: CPU. For dense models; applies at the next reply or Load."; the loaded model stays on the NPU until then |

Screenshots: `screens/`. Logs: `logs/` (the engine's own log lines, the engine's exit records, the memory sampler's
CSV). No full system logs are kept.

## Things that went wrong in the test itself (kept, with the reason)

- Case 4 took 4 tries. In tries 0 to 2 the script did not see that the reply had ended: our script pressed Home first,
  and the demo chat cancels its reply when it leaves the screen (`4-reply-lmk-try3-live.log`: "reason=cancelled" 0.7 s
  into the burst). So the kill hit an idle engine with no marker, which is correct but not the case we wanted. Without
  Home, Android killed the engine in the middle of the reply on the first try.
- Case 5, first try: Re-run with no model loaded only clears the records (and the count), so no second check started.
  Round 2 now starts the check with a plain Load.
- Case 7, first try: the debug hook sent SIGABRT and went on; the signal arrives a moment later, and the quick unload
  had already removed its marker. Not a fault of the guard: a real DSP fault aborts inside the step. The hook now waits
  in the step until the signal lands (APK d0676094c4cf); cases 6 and 7 passed with it.
- Case 8, first try: same as case 5 (Re-run with no model loaded starts no check).
- During the memory bursts the phone's log buffer dropped the engine's lines, so case 4 streams them to the Mac
  (`*-live.log`).

## Unit tests

`test-before.txt`: 20 of 61 fail on the old behaviour. `test-after.txt`: 61 of 61 pass.

## Not covered

- A release build (none exists in this repo): the debug-only intent hooks are covered by a unit test only.
- A real DSP fault: the crash cases use SIGABRT, which is how abort() after a DSP fault ends the app (CRASH_NATIVE).
- A phone restart during an NPU step (the one restart the user allowed today was S2's).
