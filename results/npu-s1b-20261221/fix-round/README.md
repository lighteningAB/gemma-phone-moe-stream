# NPU-S1 slice B, fix round (branch t3/npu-s1-b2)

Phone 3 (SM8735, Hexagon v73), E4B Q4_0 and the 26B MoE Q4_0, debug APK from this branch. Shell runs: the
engine's native path (`moeflash-core-test`, `scripts/text.sh`, same flags as `../scripts/text.sh`).

## Result in one line

All 12 review findings are handled (11 fixed, page alignment reported only), but NPU text is **not** byte-identical to
slice B on 2 of 3 prompts. The cause is finding 5 alone (`GGML_HEXAGON_HOSTBUF=0`): the slice-B binary with only
that variable set gives exactly the new text (`hostbuf-ab/`).

## (d) NPU text vs slice B (`text/`, `hostbuf-ab/`)

| Prompt | vs slice B NPU | vs slice B CPU | = slice-B binary + `GGML_HEXAGON_HOSTBUF=0` |
|---|---|---|---|
| prose-turn | differs at generated token 39: id 16737 (` hits`) for slice B's 28062 (` enters`) | differs at token 9, as slice B did | yes |
| code-turn | same 96 ids | same | (not run) |
| q-tides | differs at token 33: id 6247 (` spring`) for slice B's 5213 (` **`) | **same 96 ids** | yes |

Why the host buffer matters: the graph and the op placement do not change (`hostbuf-ab/sched-splits.txt`: splits 2 both
ways, CPU split then HTP0 split). Only where the 18 inputs of the HTP0 split live changes. With the host buffer they are
read in place from `HTP0-HOST`. Without it, they are copied into the HTP0 compute buffer (+20 MiB). The kernels then
read the same values from other addresses, and greedy picks another token at two near ties. On q-tides the NPU now
gives the CPU's text.

`HTP0-HOST` lines in the NPU logs: slice B had 3 (output buffer, compute buffer, its free). The fix round has 0.

## Session close (finding 4): `app/c-switch-cpu-npu-cpu.log`

Unloading an NPU model now logs:

```
ggml-hex: releasing session: HTP0
ggml-hex: HTP0 session stopped (DSP handle closed); FASTRPC_SESSION_CLOSE domain 3: 0xffffffff
```

The open files of the app process show that the DSP session ends. Each FastRPC session holds a `/dev/fastrpc-cdsp`
file, and each shared buffer holds a dmabuf file.

| State | `/dev/fastrpc-cdsp` files | dmabuf files |
|---|---|---|
| E4B on the CPU (DSP version query done, no session yet) | 1 (fd 168) | 16 |
| E4B on the NPU | 2 (fd 165 new) | 30 |
| back on the CPU, after `session stopped` | 1 (fd 168) | 16 |

When the session's file closes, the kernel ends the DSP process, and its power votes (burst: DCVS off, sleep
disabled) end with it. libcdsprpc ends the session when its last handle closes (`htp_iface_close`). The extra
`FASTRPC_SESSION_CLOSE` then has nothing left to close and returns -1. It stays in for libraries that keep the
session open. A new session opens again at the next NPU load (`app-earlier/fresh-cpu-npu.log`: NPU, CPU, NPU in
one process). DSP clock readings are not available without root, so this table is the evidence.

## App runs (`app/`, `app-npu-e4b.png`)

- (a) E4B on the NPU, Generate: `app-npu-e4b.png` (2696 MiB on the NPU, graph splits 2, 15.9 t/s decode).
- (b) `dense_device=npu` stored, then the 26B MoE loads and generates as before: `app/b-moe-26b-npu-setting.{log,png}`
  (`moe-flash pool=4096`, 8.1 t/s decode).
- (c) Same E4B file, CPU, then NPU, then CPU. Each Load reloads (`model unloaded (switching gemma-4-E4B_q4_0-it to device 1)`,
  then `to device 0`): `app/c-switch-cpu-npu-cpu.log`.
- Parsing (finding 7): `NPU` and `Cpu` are accepted. `gpu` is rejected with an error line, and the setting stays
  as it was: `app/dense-device-parsing.log`. The DSP version line comes from another thread (finding 9).
- The phone is left with nothing loaded, dense device CPU, and model path empty (auto): `app/final-state.log`.

### Bug found on the way: the output head stayed on the CPU after a MoE load

`app-earlier/moe-then-npu.log` comes from the first build of this round. A fresh process put E4B's tied output head on
HTP0 (2696 MiB, splits 2). After a 26B MoE load in the same process, the head stayed on the CPU (2171 MiB, splits 3).
The cause: the MoE path sets `MOE_FLASH_HEAD_SCREEN` for the whole process, and with that variable set, the model
loader keeps a tied head as the CPU token embedding. Slice B had the same bug. The fix: an NPU load hides the
variable during its own load and then puts it back, and the weight check now covers the head (tied or not).
After the fix, an NPU load after a MoE load gives 2696 MiB and splits 2 (`app/c-switch-cpu-npu-cpu.log`, step 2).

## Build checks (`build-checks.txt`, `page-align.txt`)

- If a skel stamp is missing or does not match the tree, `android/build-native.sh` stops with an error (exit 1) and names
  `scripts/build-hexagon-skel.sh` and `HEXAGON=0`.
- 16 KB pages: `libmoeflash_jni.so` and `libomp.so` have LOAD alignment 0x4000. The skels have 0x1000. They are
  32-bit Hexagon ELF files, which the DSP loads; the Android linker never maps them. Not changed.
