# NPU idle-power test: withdrawing DSP power votes while idle (ticket NPU-S4)

**Status: ready to run on phone (not yet run).** No power or speed result is claimed here.

## Question

With Gemma 4 E4B Q4_0 loaded on the NPU and nothing being asked, Phone 3 drew **1.00 W** vs **0.63 W** on the CPU ([`results/npu-battery-20261223/README.md`](../npu-battery-20261223/README.md)). Does withdrawing the Hexagon DSP's `HAP_power_set` votes (DCVS on, sleep enabled, corners disabled, HVX and HMX powered down) after 1 s of idle via `GGML_HEXAGON_IDLE_MS=1000` (patch `0025`) bring the loaded NPU idle draw down to CPU idle without altering the reply or slowing decode?

## Pre-registered pass rule (written before any phone data exists)

On a valid unplugged `REAL` run (all 12 runs good, 3 rounds x 4 modes, charge-counter ratio within 7% of `current x time`):

1. **Idle power:** `npu-idle` median loaded idle draw (60 s window, first 3 s and last 1 s cut) is **within 0.10 W of `cpu`** (`|idle_W(npu-idle) - idle_W(cpu)| <= 0.10 W`).
2. **Identical reply:** every valid `npu-idle` run produces the **exact same reply token sequence** as `npu` (saved per run in `*-run-NN-<mode>.tokens` and `*-run-NN-<mode>.log`, compared token-for-token by `scripts/collect.py`).
3. **Decode throughput:** `npu-idle` median reply tokens/s is **within 3% of `npu`**.
4. **Wake latency:** `npu-idle` median time to first token after the 60 s idle is **at most 100 ms later than `npu`**.

## Modes (`phone/run.conf`)

| Mode | Environment | Purpose |
| --- | --- | --- |
| `cpu` | `GGML_HEXAGON_NHMX=0` | Control (no DSP session) |
| `npu` | `GGML_HEXAGON_NHMX=0` (default `burst`, `GGML_HEXAGON_IDLE_MS=0`) | Baseline as today |
| `npu-lowclock` | `GGML_HEXAGON_NHMX=0`, `GGML_HEXAGON_POWER_MODE=low_power_saver`, `GGML_HEXAGON_IDLE_MS=0` | Separates the cost of MAX clocks from the cost of `sleep_disable=TRUE` + HVX/HMX powered up |
| `npu-idle` | `GGML_HEXAGON_NHMX=0`, `GGML_HEXAGON_IDLE_MS=1000` | Patch 0025: withdraws power votes after 1 s idle, restores `burst` on wake |

## Per-run protocol and time budget

Reuses `battery-run`, `split-gate`, `order.h`, `settings.sh`, `status.sh`, `stop.sh`, `restore.sh`, and `collect.py` primitives from [`results/npu-battery-20261223`](../npu-battery-20261223) without copying the kit.

- **Per run:** 15 s bare idle (nothing loaded) -> load model -> warm-up reply (64-token prompt + 4 decode steps) -> 10 s settle -> **60 s idle measured** -> one short fixed reply (`prompts/p40.txt`, 40 decoded tokens), recording `first_token_ms`, `reply_tps`, and the exact reply token IDs (`*-run-NN-<mode>.tokens`).
- **Order:** 3 rounds x 4 modes = 12 runs, interleaved via `order.h` (`cpu, npu, npu-lowclock, npu-idle, ...`).
- **Unplugged time budget:** ~93 s per run x 12 runs = **~19 minutes** expected (minimal heating because active compute is ~4 s per run; hard `total_limit_s` cap = **30 minutes / 1800 s**).
- **Preflight (cable in):** runs every mode with a 2 s idle pause + wake reply before asking to unplug, so the 1 s idle power-down and wake path are checked before the cable comes out.
- **Safety stops:** all existing stops from `battery-run` remain active (45.0 C battery hard stop, 30% battery floor, < 500 MB free memory for 1 s, cable/power returned, > 6 W idle leak, screen off / phone slept, watchdog timeout, automatic screen-settings restore).
- **Log separation:** `scripts/collect.py` refuses to mix `TEST`, `REHEARSAL`, and `REAL` logs (including `.tokens` files) and never prints power numbers for `TEST` or `REHEARSAL` data.

## Commands (for the lead)

### 1. Push to phone (cable in, after building v73 skel + `split-gate` + `battery-run`)

```bash
results/npu-idle-20261224/scripts/push.sh
```

### 2. 2-minute cable-in smoke test (exercises all 4 modes, idle drop, wake, and token capture; writes `TEST-*`)

```bash
adb shell sh /data/local/tmp/gemma/npu-idle/start-test.sh --rounds 1 --phases 2,4 --no-preflight
adb shell sh /data/local/tmp/gemma/npu-idle/status.sh 20
```

Wait until `status.sh` shows `exit rc=0` (`good=4 wanted=4 reason=finished`), then inspect speeds and token identity (no power numbers printed):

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

When the screen turns **yellow ("Ready: unplug the cable now")**, unplug the cable and lay the phone down. When the screen turns **green ("Finished")**, plug the cable back in.

### 4. Collect and evaluate pass rule

```bash
adb shell sh /data/local/tmp/gemma/npu-idle/status.sh 20
adb shell sh /data/local/tmp/gemma/npu-idle/restore.sh
results/npu-idle-20261224/scripts/collect.py --pull
```
