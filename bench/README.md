# bench: on-phone benchmark harness

Runs llama.cpp (or later our streaming engine) on the Android phone over adb and writes one CSV row per repeat.
Python 3 stdlib only.

```
python3 bench/run.py --config bench/configs/e4b-baseline.json     # llama-bench, cpu 6 threads + opencl -ngl 99
python3 bench/run.py --config bench/configs/e4b-cli-prompts.json  # llama-cli with the 3 prompt files
python3 bench/run.py --calibrate-sampler 30 [--interval 0.5] [--no-current]   # sampler CPU cost
```
Options: `--serial` (else `$ANDROID_SERIAL` / config `serial`), `--only RUN_ID`, `--repeats N`, `--out DIR`.
Binaries must already be on the phone (`scripts/push.sh cpu|opencl`). Output goes to `results/<config>-<timestamp>/`:
`runs.csv` (every repeat, warm-up flagged `warmup=1`), `summary.csv` (median/min/max per run id, warm-up excluded),
`raw/<run>/<rep>/{stdout,stderr,samples.tsv,meta.txt}`.

## How it works

A run is `(variant, binary, args, parser)` in the config. For each run: one warm-up repeat, then `repeats` measured
ones. Before every repeat the harness waits for the cool-down (skin zone `shell_max <= target_c` and hottest `cpu-*`
zone `<= cpu_target_c`, up to `timeout_s`; the outcome is logged in `cooldown_*`). Then one `adb shell` call runs
`bench/device_run.sh`, which starts the binary and, in the same shell, loops every `sample_interval_s` writing a TSV on the
phone (CPU freq cur/max for the 4 cpufreq policies, VmHWM/RssAnon/RssFile of the binary's pid, ~30 thermal zones,
`cmd battery get -f current_now`). The files are pulled afterwards, so there is no adb traffic during the run.
`llama-bench` is run with `-r 1` so each row is a separate process (its own internal warm-up pass is kept).

Config fields: `model`, `repeats`, `warmup`, `sample_interval_s`, `current`, `cooldown{zone,target_c,cpu_target_c,timeout_s,poll_s,min_wait_s,enabled}` (`enabled: false`: read the zones, never wait; `cooldown_reached=off`),
`min_battery_pct` (default 20: on battery below it the harness stops before the next repeat, as low-battery voltage
sag lowers the numbers and can shut the phone down), `runs[{id,variant,binary,args,parser,threads?,prompts?,env?,tasks?}]`. `env` is a dict of environment variables for the binary
(e.g. `GGML_OP_PROFILE`); `tasks: true` also writes `tasks.tsv` (per sample and thread: uptime, tid, utime, stime, last core;
summarise with `tools/opprof/summarize.py --tasks`). `{model}` and `{prompt}` are substituted in `args`;
`prompts: ["prose","code","json"]` expands a run into one run per file in `bench/prompts/`.

## Parsers and the custom-engine hook

`parser` is `llama-bench-json`, `llama-cli` (the `[ Prompt: X t/s | Generation: Y t/s ]` line plus `llama_perf` timing lines
if present; this llama.cpp build's `llama-cli` prints only the former) or `generic`. For every parser, any stdout/stderr
line of the form `metric: name=value` is collected. `decode_tps`, `prompt_tps`, `ttft_ms`, `n_prompt`, `n_gen`, `threads` override
the standard columns; any other name (e.g. `cache_hit_rate`, `bytes_read_per_token`) lands in the JSON column `extra_metrics`.
Add a parser by adding a function to `PARSERS` in `run.py`.

## Columns (runs.csv)

Identity: `config run_id prompt_name rep warmup timestamp git_commit git_dirty variant binary model_file model_size_bytes threads cmdline exit_code wall_s`.
Speed: `decode_tps prompt_tps ttft_ms ttft_source n_prompt n_gen`. `ttft_ms` is *derived* (`n_prompt/pp_tps`) for llama-bench and
empty for llama-cli unless `llama_perf` lines or a `metric:` line provide it.
Memory: `peak_rss_mb` (max VmHWM, includes mmap'd model pages), `peak_rss_anon_mb`, `peak_rss_file_mb` (max RssAnon/RssFile sampled).
Temperature (C): `t_<zone>_{start,end,max}` for `shell_max shell_front shell_back battery cpu_max gpu_max` (cpu_max/gpu_max =
hottest `cpu-*`/`gpu-*` zone per sample), `rise_shell_max_c` (end-start), `rise_cpu_max_c` (max-start).
Frequency/throttling: `fmax_seen_pN_khz fmed_pN_khz fdrop_pN_pct` for policies 0,2,5,7 (fdrop = drop of median freq from first to last
third of the run); `cap_pN_khz` = lowest `scaling_max_freq` seen; `throttled=yes` if any policy's cap was below its `cpuinfo_max_freq` at any sample (the governor lowers the cap under heat and keeps it for a long time, so a run can start already capped).
Cool-down: `cooldown_zone cooldown_start_c cooldown_end_c cooldown_cpu_max_end_c cooldown_wait_s cooldown_reached`.
Phone: `batt_{level,voltage_mv,charge_counter_uah}_{start,end} charging power_source screen airplane_mode brightness`
(read-only; brightness is the 0-255 `screen_brightness` setting). `charging` and `power_source` are read from `dumpsys battery`
at the start of a run (`status` 2, or an `AC`/`USB`/`Wireless`/`Dock powered` flag): they say whether power reaches the
phone, not whether a cable is attached. From l19c at 11:08 to l21 (2026-12-07) they read `no` / `battery` while the
level fell 67% -> 4% and the phone shut down; the owner's account is that the phone was on the charger throughout, and the
cause of the mismatch is not known. With `AC`, `current_now` was still negative under load in the runs checked (l19c, l22):
the battery drained net during the run, so `charging = yes` does not mean the battery gained charge. Power: `current_ua_mean energy_status avg_power_w energy_j energy_j_per_token`.
Other: `sampler_interval_s samples extra_metrics`.

## Power: what an unrooted adb shell can read (probed 2026-12-02)

| Source | Result |
|---|---|
| `cmd battery get -f current_now` / `current_average` | Works. microamps, 1 mA steps, ~54 ms per call, value refreshes every ~0.25-0.3 s. Positive while charging. This is the battery pin current, not system power. |
| thermal zone `vbat` (sysfs) | Works, mV, cheap to read (used for V). |
| `dumpsys battery` | level, `voltage`, `Charge counter` (uAh, coarse, ~1 mAh steps), temperature (0.1 C). No current. `voltage` lags (broadcast based). |
| `/sys/class/power_supply/*` | Permission denied (current_now, uevent, everything). |
| `dumpsys powerstats` / `IPowerStats/default` | Service lists only RPMH state residencies. No energy meter channels, no energy consumers: no power rails. |
| health HAL dump, `dumpsys batterystats` | Health HAL dump fails (FAILED_TRANSACTION); batterystats has no current or energy-meter data (only charge steps). |
| Perfetto `android.power` (`battery_counters`, `collect_power_rails`) | Starts fine (Perfetto v49) but the 3 s trace contained no battery-counter or rail packets (1.4 kB, metadata only). |

Verdict: the only instantaneous number is `cmd battery get -f current_now` (about 3-4 distinct values/s) together with `vbat`.
While the phone charges this is not usable: it is the current *into* the battery after the charger has served the system
load. It read about 1.8 A idle and fell to about 1.0-1.4 A under load, so it moves with load but cannot be converted to
SoC power or energy. The harness therefore records `energy_status = "unavailable (charging)"` and leaves energy blank
whenever the battery status or any plug flag says charging at the start or end of a run. Only if the phone is on battery for
the whole run does it integrate `|current_now| * vbat` into `avg_power_w`, `energy_j`, and `energy_j_per_token`
(whole-process energy divided by prompt+generated tokens: includes model load and warm-up pass, so treat as an upper
bound, and compare only between runs of the same kind). That code path is implemented but untested on a real discharge.
Screen-on and radio power are included in any battery-side reading.

Running unplugged: `adb tcpip` needs the phone and Mac on the same Wi-Fi. At probe time Wi-Fi was enabled but
not associated (no IP, `service.adb.tcp.port` empty, wireless debugging off), so it is not currently viable without
the owner joining a network. Not changed. If done later, Wi-Fi adb adds latency but the harness is already robust to
that (all sampling is on-device), and unplugged runs would let the energy columns work; the Wi-Fi radio itself adds a
small constant load.

## Sampler overhead

Measured with `--calibrate-sampler 30` (sampler running against an idle `sleep`; `sh_ticks + child_ticks` from /proc, 100 Hz):

| interval | current_now | sampler CPU |
|---|---|---|
| 0.25 s | off / on | 13.4% / 18.5% of one core |
| 1.0 s | off / on | 4.5% / 6.8% of one core |

Default is 0.5 s with current on (roughly 8-12% of one of 8 cores; the actual loop period is a bit longer than the
interval because the work itself takes ~40 ms). A/B on the same llama-bench cpu run (`-t 6`, 4 alternating pairs):
without sampler pp64 36.16 / tg128 11.17 t/s (medians), with sampler 36.09 / 11.16, no measurable effect.

## Known limits

- Phone stays on USB charge with the screen on (brightness recorded, not changed): temperatures start high, skin
  temperature drifts upward over a session (skin cool-down is slow, so `cooldown_reached` can be `no (timeout)`),
  and energy is unavailable. Compare only runs from the same session or with similar `cooldown_*`/`t_*_start`.
- Peak RSS is sampled every `sample_interval_s`; a short spike or the final moments before exit can be missed (underestimates).
  It includes file-backed mmap pages of the model (see `peak_rss_file_mb`), so it is not "extra memory".
- GPU frequency/utilisation is not readable (`/sys/class/kgsl` denied); only `gpu-*` temperatures.
- `ttft_ms` is derived for llama-bench; llama-cli provides none in this build.
- `throttled` only sees cpufreq `scaling_max_freq` caps (not their cause); GPU or DDR throttling is invisible apart from the temperatures.
- Foreground apps and background load on the phone are not controlled.

## Validation run (results/e4b-baseline-20261202-155807)

cpu-t6 n=5, opencl-ngl99 n=4 (the run was stopped early to release the phone; the 5th opencl repeat is missing).
The governor had already capped `scaling_max_freq` (p0 1.90, p2 2.52, p5 2.61, p7 2.52 GHz instead of 2.02/3.01/2.80/3.21)
for the whole session, so every row has `throttled=yes`; absolute numbers are for the capped state.
