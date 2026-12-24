# Battery test: energy per token of Gemma E4B on CPU, GPU, NPU and CPU + NPU (Phone 3)

**Status: done.** Rehearsal passed ([`logs/REHEARSAL-20261223-212202/summary.txt`](logs/REHEARSAL-20261223-212202/summary.txt), 3 of 3 runs; cable-back step not tried). The real unplugged run finished cleanly on 23-24 December 2026: **12 of 12 runs good** ([`logs/REAL-20261223-224503/summary.txt`](logs/REAL-20261223-224503/summary.txt), 80 minutes unplugged, battery 85% to 66%, charge-counter ratio **0.981**).

## Result (`REAL-20261223-224503`)

Nothing Phone (3) (Snapdragon 8s Gen 4, Hexagon V73, 16 GB), Gemma 4 E4B Q4_0, standalone `split-gate` test program (not the Android app), 3 runs per mode, 553-token prompt (`prompts/p600.txt`) and 150-token reply repeated in 45 s phases:

| Mode | Prompt tok/s | Reply tok/s | Prompt net / gross J/tok | Reply net / gross J/tok | 500 + 150 job net / gross J | Load J / s | Idle W loaded (before load) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu` | 120.3 | 11.7 | 0.0758 / 0.0809 | 0.8231 / 0.8789 | **161.4** / 172.3 | 9.8 / 3.2 | **0.63** (0.67) |
| `gpu` | 245.4 | 12.5 | 0.0416 / 0.0444 | 0.7367 / 0.7883 | **131.3** / 140.4 | 51.8 / 17.8 | 0.66 (0.65) |
| `npu` | 73.9 | 15.7 | 0.0609 / 0.0743 | 0.4970 / 0.5602 | **105.0** / 121.2 | 9.6 / 3.0 | **1.00** (0.66) |
| `split-cpu` (test program only, not in the app) | 119.0 | 15.4 | 0.0745 / 0.0830 | 0.5208 / 0.5848 | **115.4** / 129.2 | 19.6 / 5.7 | 1.01 (0.64) |

Key takeaways:

- **One 500-token prompt + 150-token reply (net of idle):** NPU **105.0 J**, `split-cpu` **115.4 J**, GPU **131.3 J**, CPU **161.4 J**.
- **Loaded idle penalty (computed estimate):** the loaded NPU session idles at **1.00 W** vs **0.63 W** for the CPU (+0.37 W). Sitting loaded and idle for roughly **2.5 minutes** per message uses up the 56.4 J net saving on one 500 + 150 message (`56.4 / 0.37 = 152 s`). This is computed from the measured medians, not directly measured.
- **Long prompts (computed estimate):** the GPU's cheaper prompt reading (0.0416 vs 0.0609 J/tok net) makes it equal to the NPU at about **1,863 prompt tokens** for a 150-token reply. At **1,900 prompt + 150 reply tokens**, GPU is **189.5 J** net vs **190.3 J** net on the NPU (computed linearly from the 553-token prompt medians).

### What this result does not show

- **Other phones or chips:** measured on one phone only (Nothing Phone (3), Hexagon V73, 16 GB). Nothing was measured on V75, V79, or V81, or on 12 GB / 8 GB phones.
- **The real Android app:** measured in the standalone `split-gate` test program, not the engine service app. `split-cpu` exists only in `split-gate`, not in the app.
- **Screen-off or normal radio use:** the screen stayed on (showing the test page) for the whole test, and the phone ran in aeroplane mode with Wi-Fi left on (confirmed by the phone-state log, which is kept private because it lists the phone's running apps).
- **Direct measurement of idle pauses or long prompts:** the 2.5-minute idle break-even and 1,900-token GPU crossover are computed from the 553-token prompt and 150-token reply medians, not measured directly at those lengths or pause durations.
- **26B MoE energy or calibration error in the battery chip:** this test measured Gemma 4 E4B only, and both current x voltage and the charge counter (ratio 0.981) come from the same battery gauge chip.

---

The rest of this document is the test plan and procedure as run (12 runs with the cable out, expected ~1 h 45 min, max 3 hours, start at 65-85% battery).

A person starts it once, unplugs, and plugs back in when the screen is green. The phone does everything alone.

Words: **run** = one mode from loading the model to closing it. **split-cpu** = the CPU reads the prompt, the NPU writes the reply; both hold a copy of the model. **Phase** = a part of a run in which the phone does one thing. **Idle draw** = what the phone uses with the model loaded and nothing to do. **Net** = with the idle draw subtracted. **Gross** = everything the battery gave.

## What the person does

First the rehearsal (next chapter), about 7 minutes, on the same or an earlier day. Then the real test:

1. The day before, if you can: switch the 70% charge limit off (Settings, Battery) and charge to 85% or more. The computer the phone hangs on must itself be on mains power.
2. Leave the cable **in**. Unlock the phone. Close games, video and navigation. Take a thick case off.
3. Swipe down twice. Turn **Aeroplane mode on** and **Do Not Disturb on**. Check that Battery Saver is off. Switch off **alarms and timers** that would ring in the next 3 hours: they light up their own page and spoil a run.
4. We start the test. The screen says **"Checking the phone"** on black. Leave the cable in for 8 to 15 minutes: it tries every mode, then cools down. It then buzzes twice and turns **yellow: "Ready: unplug the cable now"**. Pull the cable out of the **phone**. If nobody does for 2 hours, the test gives up and says so.
5. About 10 seconds later it buzzes once and the screen turns **black: "Battery test running. Run 1 of 12"**. That means it has started. If it is still yellow after a minute, something is still attached to the phone or drawing power from it: remove it, or plug the cable in and out once.
6. Lay the phone on a hard table, screen up, out of the sun. **Do not press the power button**, touch the screen, put it on a charger or a pillow, or carry it around. The screen stays on; that is right. Between runs nothing seems to happen for some minutes: it is cooling down.
7. When it is done it buzzes every 30 seconds and the screen turns **green: "Finished"**. Plug the cable back in. Turn aeroplane mode and Do Not Disturb off and your alarms back on.

| What you see | What to do |
|---|---|
| **Red: "Stopped early"**, three buzzes | It says why. Plug in: the runs that had finished are saved |
| **It buzzes every few seconds and shows a lock screen** | Unlock it. **Do not plug in.** The black page comes back and the test goes on. After 5 minutes without help it stops |
| **Still black after 3 hours 30 minutes** | Plug in and tell us |
| **A home screen, another app, a restart, or a phone that is off** | Plug in and tell us. Change no settings yourself |
| Dark screen a while after the end | Normal, the page goes after 20 minutes. Wake it and swipe up: green or red is still there |

Plugging in early ends the test. The run that was going on is thrown away, the ones before it are kept.

## Rehearsal: one true unplug

No run has ever crossed a real unplug. The rehearsal does, with the same program, checks, stops and run lengths as the real test. Its files say REHEARSAL, and the collector prints which steps worked but no energy. It uses the split-cpu mode (CPU and NPU, both copies). It needs 40% battery.

| Who | What | Time |
|---|---|---|
| We, alone | cable in, `start-rehearsal.sh`; the phone checks the mode and cools down | 1 to 8 min |
| Person | Sees **yellow**. Pulls the cable out of the phone | |
| Person | One buzz, then black: **"Press the power button once"**. Presses it once. The screen goes dark and must come back by itself in a few seconds. (If a lock screen stays and it buzzes: unlock it) | 1 min |
| Person | Black: **"Run 1 of 3"**. Lays it down, waits **4 minutes** by a clock | 4 min |
| Person | Plugs the cable back in. The screen must turn **red** within seconds: "the cable was plugged in". **Here red is right** | 1 min |
| We | `scripts/collect.py --pull`: must end with **REHEARSAL PASSED** | 1 min |

It passes only if: the test saw the cable go; every reading in between says "not plugged" with negative current; no gap over 1.5 s; the screen came back after the button; the prompt was read and the reply begun with the cable out; the test page was in front at every check; the plug ended it at once; the settings are back.

**Can it be shorter than 20 minutes? Yes: the person needs about 7**, because the phone checks itself and cools down before they come. It cannot be much shorter: the reply begins about 2.5 minutes after "Run 1" appears, and 4 minutes leaves room. What neither 7 nor 20 minutes proves: cooling times without the cable, and 1 h 45 min in a row.

## What we type

Before (cable in, `ANDROID_SERIAL` set if there are several devices):

```
scripts/build.sh && scripts/push.sh                                      # the phone still has the older three-mode version
adb shell sh /data/local/tmp/gemma/npu-battery/start-rehearsal.sh        # once, before the first real test
adb shell sh /data/local/tmp/gemma/npu-battery/start.sh                  # prints the log folder and returns at once
adb shell sh /data/local/tmp/gemma/npu-battery/status.sh                 # "waiting_for_unplug" = tell the person to unplug
```

After (cable in):

```
adb shell sh /data/local/tmp/gemma/npu-battery/status.sh 20              # last line before "exit": good=12 wanted=12 reason=finished
adb shell sh /data/local/tmp/gemma/npu-battery/restore.sh                # normally "nothing to restore"; needed after a crash or reboot
scripts/collect.py --pull                                                # copies the logs to logs/ and prints the table
```

`stop.sh` (same folder) ends a running test cleanly; while the green or red page shows, it closes that page. `restore.sh` also works while the page shows. The start needs 65% battery or more, 9 GB of free memory (two copies of the model) and an unlocked phone, and refuses with a reason otherwise.

## How it measures

**Source.** The shell user cannot read `/sys/class/power_supply` on this phone. Two system services do answer (`logs/TEST-power-source.txt`):

| What | Step | Refresh | Note |
|---|---|---|---|
| current now (`batteryproperties` 2) | 1 mA | about 4 times a second | average of about the last second; negative = the battery is giving |
| charge counter (`batteryproperties` 1) | 1 mAh (about 14 J) | when it changes | falls when the battery gives |
| voltage (thermal zone `vbat`) | 1 mV | at every read | moves by 20 to 40 mV under load, averages out |
| battery temperature (thermal zone) | 1 C | | so "45.0 C" fires at the first 45 |

Energy = current x voltage, read every 0.4 s. The charge counter is the second source. Both come from the same battery chip, so an error in that chip's own calibration would not show. The collector prints counter / current and warns beyond 7%.

**One run**, about 4 minutes: 15 s nothing loaded; load; warm-up; 15 s settle; **45 s idle**; **prompt phase, 45 s or more**; 15 s; **reply phase, 45 s or more**; 15 s; **30 s idle**. A phase repeats one fixed piece of work until its time is up and always finishes the piece: reading the same 553-token prompt, or writing the same 150-token reply after it, highest-scoring word each time. The first 3 s and last 1 s of a phase are left out of the average, because the gauge lags about 1 s. Idle draw is the average of the idle phases before and after.

**Why these lengths are fair.** All modes do exactly the same piece of work; only the number of repetitions differs, and joules are divided by the tokens done. 553 and 150 tokens are close to the "one job" we report (500 + 150). A single GPU prompt read takes 2.2 s, far too short for a gauge that averages over 1 s. Longer phases were tried and dropped: after 75 s of work the CPU read 17% slower and the GPU 24% slower than at the start, which is no longer what one chat message costs (`logs/TEST-20261223-040257`). 45 s gives more than 100 readings.

**split-cpu.** The CPU reads the whole prompt again and again in the prompt phase. In the reply phase every reply starts with its own **handover**: the state of the chat (about 30 MB) is copied from the CPU copy to the NPU copy, then the NPU writes. That handover is counted in the reply phase, in time and in energy, because a real reply always needs one. (20 to 30 ms of 10 s, so under 0.5%.)
Its two copies are both loaded in the idle phase too. The idle draw we subtract therefore already holds whatever the waiting second copy costs, for example the NPU session that stays open while the CPU reads. So **net** answers "what does the work cost" and hides the price of keeping two copies ready. To see that price, compare `idle W loaded` between split-cpu, cpu and npu, and use the gross figures. Memory itself costs nothing extra: it is refreshed whether it is full or not.

**Order.** cpu gpu npu split-cpu, gpu split-cpu npu cpu, split-cpu cpu npu gpu (`src/order.h` searches all orders). No mode follows the same mode twice, and the mean places are 6.3, 6.3, 7.0 and 6.3 of 12, so a steady drift in battery level or warmth moves the modes against each other by about 0.6% for every 10% of drift. A run starts at 35 C or less; after 10 minutes of waiting it may start up to 3 C warmer and is marked `!`.

**Loading.** NPU: through the engine code of PR #20, which maps the embedding tables (`--load-mode mmap`). CPU: as the app does. GPU and split modes: `LLAMA_ARG_LOAD_MODE=mmap`, as in the stream 2 gate. Matrix unit off always. Load energy is reported on its own; for loads of 2 to 4 s it is rough (the gauge lags 1 s).

**Changed on the phone while it runs:** screen time-out, brightness, automatic brightness. (In test mode also "stay awake while charging", because it would hide a screen that switches off.) It also opens a page in the phone's own HTML viewer and buzzes. See the next chapter for how they come back. Recorded but not changed, before every run: aeroplane mode, Wi-Fi, mobile data, Bluetooth, location, battery saver, busiest programs (`REAL-phone-state.log`).

**No answer.** A battery or temperature reading that gets no answer is skipped, and the connection is opened again. Three in a row (0.6 s for the temperature, 1.2 s for the battery) end the test, and the red page says so. "No answer" is never taken for "the cable is in", and never written as 0 mA. If the runner itself hangs, the watchdog reads the temperature from 2 s on and ends the model program at 45 C.

**Sleep.** If the power button is pressed, the runner sees it within 0.2 s and lights the screen again, also while cooling and while waiting for the unplug. A run in which the screen went off or the phone slept is thrown away with that reason and repeated. Times in all logs are on one clock that goes on during sleep; the watchdog's clock stands still during sleep, so it does not take a sleeping phone for a hung one.

**What is in front.** At the start and end of each measured phase the log says which window is in front and whether the screen is on. A run in which something covered the page is used but marked `*`.

**Stops:** battery 45.0 C, battery under 30%, less than 500 MB of memory for 1 s, power back, more than 6 W leaving an idle phone (something hangs on its USB port and charges from it), 3 hours in total. A run that fails for another reason (screen switched off, program error, 10 minutes) is thrown away and repeated once at the end, three times at most in one test. A model program that does not end within 30 s of the kill is stuck in a driver: the test stops, puts the settings back and says the phone needs a restart.

**Modes** are one line in `phone/run.conf`. Push after a change.

## Time and battery

| | Expected | Worst |
|---|---|---|
| One run | 3.8 min (measured: cpu 3.7, gpu 3.9) | same |
| Before each run | 0.3 min + about 5 min cooling (measured with the cable in: 5.1 after cpu, 3.6 after gpu) | 0.3 + 10 min, the limit |
| 12 runs | **about 1 h 45 min** | 2 h 50 min; with repeats cut off at **3 h** |
| Battery used | about 25% | about 55% |

The battery lines are estimates: 8 W at work and 1.5 W idle, worst case 12 W and 2.5 W. No trusted figure with the cable out exists. In the worst case a start at 70% reaches the 30% stop before the last runs; from 85% it does not. A stop keeps all finished runs.

To stay within 3 hours the cooling limit went from 15 to 10 minutes. Price: in a warm room some runs start up to 3 C warmer (marked). If it must be shorter still: cutting the idle phases from 75 to 50 s saves 5 minutes and makes the idle figure about 20% noisier; two rounds instead of three save 35 minutes, but then one odd run can no longer be told from a good one. I would not do the second.

## Putting the settings back

`settings.sh` is the only file that changes settings. It writes the owner's values to `settings.saved` **before** the first change and removes that file only after it has put them back and read them again. While the file exists, the next start and `restore.sh` both use it first, so a second start never takes our values for the owner's. `settings.history` keeps every saved set.

| What happens | Who puts them back | Proven? |
|---|---|---|
| Clean end, any stop | the runner | yes, on the phone, 9 cases |
| Runner killed or hung | the watchdog, within 1 s or 60 s | yes, on the phone |
| Watchdog killed | the runner goes on and restores at its end | yes, on the phone (`dogdead`) |
| Both killed | `restore.sh`, or the next start | restore.sh: yes, on the phone. Next start: yes, on the phone (`restart`) |
| adb gone | the runner; it does not need adb | yes: adb server killed for 20 s, no gap in the samples |
| Computer asleep or offline, cable without power | the runner | yes, by accident: the computer slept from 04:47 to 05:27, the phone went on and restored at 05:25 |
| Phone restarts | nothing of ours runs then: `restore.sh`, or the next start | `restore.sh`: yes, one true restart (`reboot`). `test_settings.py` breaks the script off at each of its steps, 320 cases, all came back |

**By hand**, if no computer is there (values of this phone on 23 December 2026): Settings, Display: **Screen timeout 30 seconds**; **Adaptive brightness on** (it then sets the brightness itself). Only after a TEST run also Developer options: **Stay awake on**. Menu names may differ a little.

## Test mode

`start-test.sh` ignores the charging check, uses seconds-long phases and writes `TEST` in every file name and line. `dry-faults.sh` plays every fault. `collect.py` never prints joules for such logs. `start.sh` takes no options, and `battery-run` refuses every test option without `--test`.
Test options: `--rounds N`, `--modes a,b`, `--phases settle,idle,prompt,gap,reply,idle2`, `--full` (real lengths, still TEST), `--no-preflight`, `--total S`, `--band MILLI_C`, `--sign S`. `REHEARSAL` logs are refused in the same way. Faults are played through the file `TEST-inject`; they can only make a reading worse, so the real 45 C stop always works.

## Tests on a computer

`scripts/test_host.sh`, about 1 minute. `test_runner.py` runs the real `battery-run.c` and phone scripts against a pretend phone, 20 times faster; `--old COMMIT` runs an older version against the same cases. `logs/HOST-review-before-after.txt` has both outputs.

## Dry-run evidence (cable in, 23 December, version before the review)

| Need | Evidence |
|---|---|
| Lives without adb | server killed 03:49:13 to 03:49:33: longest gap between samples 0.4 s, the GPU check finished meanwhile. adbd has run since the phone's last start, through several earlier unplugs, so unplugging does not end it |
| Never measures while charging | real mode, cable in, 60 s on the yellow page: no run started (`logs/REAL-cable-in-check`) |
| Power back, 45 C, 30%, 500 MB, time limit, stop, screen off, crash, hang | `logs/TEST-dry-faults.txt`: all 12 cases pass, all other settings (508) as before each time. The 30% stop also fired once on a real 29% |
| Every mode runs, same work | speeds of a run with 75 s phases: cpu 114 and 10.6 tokens a second, gpu 232 and 12.1; npu 73 and 14.9 in single repetitions. Known: 124 / 12.0, 255 / 11.9, 73.5 / 15.1. The heat of long phases explains the gap; 45 s phases should come closer |
| Signs | `screens/`; the buzz is confirmed in the phone's vibration log |
| Collector | `scripts/test_host.sh`: known answers, a cut-off log, power back, a forged REAL folder, a power leak, the phone's own files |

Found by the dry runs and fixed: the NPU's second reply differs from the first in the last digits (all 150 words the same, scores move by 0.0014 at most), and a too strict check threw every long NPU run away; the finish page vanished behind the lock screen; the sample file had no header.

**The 45 s dry run (04:45 to 05:25) is no evidence for timing.** The computer's battery died, the phone stopped getting power and lost about 3 A for 38 minutes, most likely by charging the computer. It could not cool down and stopped at 29%. That is why the power-leak stop exists.

## What could still go wrong with the cable out

- Android or the chip may run slower or faster on battery. The collector shows the speeds: compare them with the known ones.
- The cooling time without the cable is not known. A warm room makes the test longer and marks runs with `!`.
- Pressing the power button spoils the current run; it is repeated at the end. A lock screen with a PIN needs the person.
- The phone may fall asleep before the test lights the screen again. That it copes with a sleep of 90 s is shown on the pretend phone only.
- Something in the background (updates, sync) can add power to one run. Three runs and the median guard against one, not against three.
- Expected error, not yet proven: about 3 to 5% between modes, more (up to 10%) for the NPU prompt phase if its power is low; 5 to 8% on the absolute joules, because both sources are the same battery chip. The 1 mA step is 4 mW, under 0.2%. The 1 mAh step of the counter is 5 to 10% of one 45 s phase, so it only checks; over the whole test it is under 1%.

## Phone checks

Done on 23 December 2026 with the reviewed version, cable in. Log: [PHONE-fault-cases.txt](logs/PHONE-fault-cases.txt).

| What | Result |
|---|---|
| All 23 fault cases (`dry-faults.sh`) | pass. Two first tries failed and are in the log: faults that had no effect while the computer was saturated (likely injected late, not proven), and the case `stuck`, which was too short |
| One true restart in the middle of a run (`dry-faults.sh reboot`) | `restore.sh` put all four settings back. The case itself reported a difference: three values Android writes at a restart. It now leaves them out; that change has not been tried with another restart |
| The cable was pulled by accident during a TEST run | the run ended by itself and put the settings back |
| Full-length TEST run of npu and split-cpu | both valid. npu 73.5 and 15.1 tokens a second (known: 73.5 and 15.1), split-cpu 116.6 and 14.8 ([logs](logs/TEST-20261223-202244)) |

**Keep the computer quiet while `dry-faults.sh` runs.**

Completed on 23-24 December 2026:

| # | What | Result |
|---|---|---|
| 1 | **Rehearsal** (`start-rehearsal.sh`) | Passed ([`logs/REHEARSAL-20261223-212202/summary.txt`](logs/REHEARSAL-20261223-212202/summary.txt), 3 of 3 runs; cable-back step not tried) |
| 2 | **Real unplugged run** (`start.sh`) | Finished, 12 of 12 runs good ([`logs/REAL-20261223-224503/summary.txt`](logs/REAL-20261223-224503/summary.txt), 85% -> 66% in 80 min, ratio 0.981) |
