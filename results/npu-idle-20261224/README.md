# NPU idle-power test: withdrawing DSP power votes while idle (ticket NPU-S4)

**Status: done. All four pre-registered checks passed.**

Unplugged test `REAL-20261224-181756` on Nothing Phone (3) (Hexagon V73, 16 GB): **12 of 12 runs good** (3 per mode), battery 70% to 67%, every run started at 25-26 C, 25 minutes or less unplugged, charge-counter / `current x time` ratio **0.970**.

## Result (`REAL-20261224-181756`)

Standalone `split-gate` test program (not the Android app), Gemma 4 E4B Q4_0, 60 s measured idle window (first 3 s and last 1 s cut) followed by a short fixed reply (`prompts/p40.txt`, 40 tokens):

| Mode | Median idle W | Idle W (each run) | First token ms | Reply tok/s | Reply tokens vs `npu` |
| --- | --- | --- | --- | --- | --- |
| `cpu` | **0.664** | 0.70, 0.66, 0.64 | 467.1 | 15.66 | identical |
| `npu` | **0.96** | 0.97, 0.96, 0.96 | 817.8 | 16.67 | reference |
| `npu-lowclock` | **0.68** | 0.73, 0.67, 0.68 | 2322.5 | 7.13 | identical |
| `npu-idle` | **0.666** | 0.67, 0.66, 0.67 | 816.1 | 16.72 | identical |

Bare phone before load (nothing loaded, same runs): **0.67 to 0.69 W**. With the patch (`npu-idle`), a loaded and idle neural chip costs nothing measurable over the bare phone or the CPU.

Lowering clocks alone (`npu-lowclock`, `low_power_saver`) also cut idle power to 0.68 W, but slowed first token to 2322.5 ms and reply speed to 7.13 tok/s. Withdrawing votes on idle (`npu-idle`, `GGML_HEXAGON_IDLE_MS=1000`) dropped idle power to 0.666 W while keeping full burst speed.

## Pass-rule results (pre-registered before any phone data)

1. **Idle power** (`npu-idle` median within 0.10 W of `cpu`): **PASS** — 0.666 W vs 0.664 W (+0.002 W).
2. **Identical reply** (every `npu-idle` run matches `npu` token-for-token): **PASS** — identical in all 3 runs.
3. **Decode speed** (`npu-idle` median reply tok/s within 3% of `npu`): **PASS** — 16.72 vs 16.67 tok/s (+0.3%).
4. **Wake latency** (`npu-idle` median first token at most 100 ms later than `npu`): **PASS** — 816.1 vs 817.8 ms (-1.7 ms).

## Fault found after the test: unload while resting never returned (fixed by patch 0027)

With patch 0025 alone, unloading the model more than 1 s after the last reply never returned, and the engine took no more
work until the app was restarted. The power test did not catch this, because it unloads right after a reply. While the DSP
sleeps, the timeout its main thread waits on does not expire, so the thread never saw the stop request. Patch 0027 keeps the
DSP awake during the stop. In the app on Phone 3 (`scripts/test_unload_idle.sh`):

| Pause before the unload | Patch 0025 alone | With patch 0027 |
| --- | --- | --- |
| 0 s | 260 and 276 ms | 292 ms |
| 1 s | not run | 524 ms |
| 5 s | no return in 10 s, 2 of 2 | 549 and 522 ms |

## Limits


- **One phone:** measured on one Nothing Phone (3) only.
- **Hexagon V73 only:** nothing was run on V75, V79, or V81.
- **One pause length:** measured over a single fixed 60 s idle pause per run.
- **Screen on:** the display stayed on (showing the test page) throughout the test.
- **Test program, not the app:** measured in standalone `split-gate`, not inside the Android engine service app.
- **Raw logs not published:** the raw `REAL-20261224-181756` logs are kept out of this public repo because they include private phone-state logs.

## Modes (`phone/run.conf`)

| Mode | Environment | Purpose |
| --- | --- | --- |
| `cpu` | `GGML_HEXAGON_NHMX=0`, `GGML_HEXAGON_IDLE_MS=0` | Control (no DSP session) |
| `npu` | `GGML_HEXAGON_NHMX=0`, `GGML_HEXAGON_IDLE_MS=0` (default `burst`) | Baseline before fix |
| `npu-lowclock` | `GGML_HEXAGON_NHMX=0`, `GGML_HEXAGON_POWER_MODE=low_power_saver`, `GGML_HEXAGON_IDLE_MS=0` | Separates high clocks from sleep-disable + HVX/HMX power |
| `npu-idle` | `GGML_HEXAGON_NHMX=0`, `GGML_HEXAGON_IDLE_MS=1000` | Patch 0025: withdraws votes after 1 s idle, restores `burst` on wake |

## Per-run protocol and safety stops

Reuses `battery-run`, `split-gate`, `order.h`, `settings.sh`, `status.sh`, `stop.sh`, `restore.sh`, and `collect.py` primitives from [`results/npu-battery-20261223`](../npu-battery-20261223) without copying the kit.

- **Per run:** 15 s bare idle -> load model -> warm-up reply (64-token prompt + 4 decode steps) -> 10 s settle -> **60 s idle measured** -> one short fixed reply (`prompts/p40.txt`, 40 decoded tokens), saving `first_token_ms`, `reply_tps`, and the exact reply token IDs (`*-run-NN-<mode>.tokens`).
- **Order:** 3 rounds x 4 modes = 12 runs, interleaved via `order.h`. Hard time cap: 30 minutes (1800 s).
- **Preflight (cable in):** runs every mode with a 2 s idle pause + wake reply before asking to unplug.
- **Safety stops:** all stops from `battery-run` stay active (45.0 C battery limit, 30% battery floor, < 500 MB free memory for 1 s, cable/power returned, > 6 W idle leak, screen off / phone slept, watchdog timeout, automatic screen-settings restore).
- **Log separation:** `scripts/collect.py` refuses to mix `TEST`, `REHEARSAL`, and `REAL` logs (including `.tokens` files) and never prints power numbers for `TEST` or `REHEARSAL` data.

## Commands

### 1. Push to phone (cable in, after building v73 skel + `split-gate` + `battery-run`)

```bash
results/npu-idle-20261224/scripts/push.sh
```

### 2. 2-minute cable-in smoke test (`TEST-*`)

```bash
adb shell sh /data/local/tmp/gemma/npu-idle/start-test.sh --rounds 1 --phases 2,4 --no-preflight
adb shell sh /data/local/tmp/gemma/npu-idle/status.sh 20
```

Once `status.sh` shows `exit rc=0` (`good=4 wanted=4 reason=finished`), pull and check speeds and token identity (no power numbers printed):

```bash
adb pull "$(adb shell ls -td /data/local/tmp/gemma/npu-idle/logs/TEST-* | head -1 | tr -d '\r')" results/npu-idle-20261224/logs/
results/npu-idle-20261224/scripts/collect.py "$(ls -td results/npu-idle-20261224/logs/TEST-* | head -1)"
```

### 3. Real unplugged run (<= 30 min)

Unlock phone, Aeroplane mode ON, Do Not Disturb ON, Battery Saver OFF, battery >= 45%:

```bash
adb shell sh /data/local/tmp/gemma/npu-idle/start.sh
adb shell sh /data/local/tmp/gemma/npu-idle/status.sh
```

Unplug when the screen turns **yellow ("Ready: unplug the cable now")**. Plug back in when it turns **green ("Finished")**.

### 4. Collect and check pass rule

```bash
adb shell sh /data/local/tmp/gemma/npu-idle/status.sh 20
adb shell sh /data/local/tmp/gemma/npu-idle/restore.sh
results/npu-idle-20261224/scripts/collect.py --pull
```
