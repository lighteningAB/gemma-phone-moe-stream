#!/usr/bin/env python3
"""Benchmark harness: run binaries on an Android phone over adb, log one CSV row per repeat.

    python3 bench/run.py --config bench/configs/e4b-baseline.json
    python3 bench/run.py --calibrate-sampler 30      # measure the sampler's own CPU cost

A run = (variant, binary, args, parser). See bench/README.md. Python 3 stdlib only.
"""
import argparse, csv, datetime, json, os, re, shlex, statistics as st, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEV = "/data/local/tmp/gemma"           # variant dirs: DEV/cpu, DEV/opencl
DEV_BENCH = DEV + "/bench"
POLICIES = (0, 2, 5, 7)                 # cpufreq policies on SM8735 (2+3+2+1 cores)
ZONE_RE = re.compile(r"^(shell_.*|cpu-.*|gpu-.*|battery|vbat|ddr-0|nsphmx-0)$")
KEY_TEMPS = {"shell_max": "shell_max", "shell_front": "shell_front", "shell_back": "shell_back",
             "battery": "battery"}   # plus synthetic cpu_max / gpu_max (hottest cpu-*/gpu-* zone)


# ---------------------------------------------------------------- adb
class Phone:
    def __init__(self, serial):
        if not serial:  # no --serial, $ANDROID_SERIAL or config "serial": use the only attached device
            out = subprocess.run(["adb", "devices"], capture_output=True, text=True).stdout.splitlines()[1:]
            devs = [l.split()[0] for l in out if l.strip().endswith("device")]
            if len(devs) != 1:
                sys.exit(f"need exactly one attached device or --serial (found {len(devs)})")
            serial = devs[0]
        self.serial = serial

    def adb(self, *a, timeout=None):
        r = subprocess.run(["adb", "-s", self.serial, *a], capture_output=True, text=True, timeout=timeout)
        if r.returncode:
            raise RuntimeError(f"adb {a}: {r.stderr.strip()}")
        return r.stdout

    def sh(self, cmd, timeout=60):
        return self.adb("shell", cmd, timeout=timeout)

    def zones(self):
        out = self.sh('for z in /sys/class/thermal/thermal_zone*; do read t < $z/type; echo "$t $z/temp"; done')
        return [tuple(l.split()) for l in out.splitlines() if len(l.split()) == 2]

    def temp_c(self, path):
        return int(self.sh(f"cat {path}").strip()) / 1000

    def state(self):
        """Battery / display state, read-only."""
        out = self.sh("dumpsys battery; echo @@; settings get global airplane_mode_on; "
                      "settings get system screen_brightness; dumpsys power | grep -m1 mWakefulness=; "
                      "cmd battery get -f current_now")
        bat, _, rest = out.partition("@@")
        d = {}
        for m in re.finditer(r"^\s*([A-Za-z ]+): (\S+)\s*$", bat, re.M):
            d.setdefault(m.group(1).strip(), m.group(2))
        air, bright, wake, cur = (rest.strip().splitlines() + [""] * 4)[:4]
        powered = [k for k in ("AC powered", "USB powered", "Wireless powered", "Dock powered") if d.get(k) == "true"]
        return {"level": int(d["level"]), "status": int(d["status"]), "voltage_mv": int(d["voltage"]),
                "charge_counter_uah": int(d["Charge counter"]), "charging": "yes" if (d["status"] == "2" or powered) else "no",
                "power_source": "+".join(p.split()[0] for p in powered) or "battery",
                "airplane": air.strip(), "brightness": bright.strip(),
                "screen": "on" if "Awake" in wake else "off", "current_ua": cur.strip()}


# ---------------------------------------------------------------- parsers
METRIC_RE = re.compile(r"^metric:\s*(\w+)=(\S+)\s*$", re.M)
CLI_RE = re.compile(r"\[ Prompt: ([\d.]+) t/s \| Generation: ([\d.]+) t/s \]")
PERF_PE = re.compile(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens.*?([\d.]+) tokens per second")
PERF_EV = re.compile(r"(?<!prompt )eval time =\s*([\d.]+) ms /\s*(\d+) (?:runs|tokens).*?([\d.]+) tokens per second")


def parse_bench_json(out, err):
    data = json.loads(out[out.index("["):])
    r = {}
    for e in data:
        if e["n_prompt"] and not e["n_gen"]:
            r.update(prompt_tps=e["avg_ts"], n_prompt=e["n_prompt"])
        elif e["n_gen"] and not e["n_prompt"]:
            r.update(decode_tps=e["avg_ts"], n_gen=e["n_gen"])
        r["threads"] = e["n_threads"]
    if r.get("prompt_tps"):   # llama-bench has no TTFT: derive from the pp test
        r["ttft_ms"] = round(r["n_prompt"] / r["prompt_tps"] * 1000, 1)
        r["ttft_source"] = "derived n_prompt/pp_tps"
    return r


def parse_cli(out, err):
    """llama-cli summary line `[ Prompt: X t/s | Generation: Y t/s ]` and/or llama_perf_* lines."""
    txt, r = out + "\n" + err, {}
    if (m := CLI_RE.search(txt)):
        r.update(prompt_tps=float(m[1]), decode_tps=float(m[2]))
    if (m := PERF_PE.search(txt)):
        r.update(prompt_tps=float(m[3]), n_prompt=int(m[2]), ttft_ms=float(m[1]), ttft_source="llama_perf prompt eval")
    if (m := PERF_EV.search(txt)):
        r.update(decode_tps=float(m[3]), n_gen=int(m[2]))
    return r


PARSERS = {"llama-bench-json": parse_bench_json, "llama-cli": parse_cli, "generic": lambda o, e: {}}
STD_KEYS = {"decode_tps", "prompt_tps", "ttft_ms", "n_prompt", "n_gen", "threads"}


def parse_run(parser, out, err):
    """Parser result + `metric: name=value` lines (custom engine hook). Standard names override;
    anything else goes to the extra_metrics JSON column."""
    r = PARSERS[parser](out, err)
    extra = {}
    for k, v in METRIC_RE.findall(out + "\n" + err):
        try:
            v = float(v)
        except ValueError:
            pass
        if k in STD_KEYS:
            r[k] = v
            if k == "ttft_ms":
                r["ttft_source"] = "metric line"
        else:
            extra[k] = v
    r["extra_metrics"] = json.dumps(extra) if extra else ""
    return r


# ---------------------------------------------------------------- sample analysis
def load_samples(path):
    with open(path) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return [{k: (float(v) if v not in ("", None) else None) for k, v in r.items()} for r in rows]


def col(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


def analyse(rows, cpuinfo_max):
    """Temps, RSS, freq/throttle and (if discharging) energy from the on-device samples."""
    o = {"samples": len(rows)}
    if not rows:
        return o
    cpuz = [k for k in rows[0] if k.startswith("cpu-")]
    gpuz = [k for k in rows[0] if k.startswith("gpu-")]
    for r in rows:
        r["cpu_max"] = max((r[k] for k in cpuz if r[k] is not None), default=None)
        r["gpu_max"] = max((r[k] for k in gpuz if r[k] is not None), default=None)
    for name in list(KEY_TEMPS) + ["cpu_max", "gpu_max"]:
        c = col(rows, name)
        if c:
            o[f"t_{name}_start"], o[f"t_{name}_end"], o[f"t_{name}_max"] = c[0] / 1000, c[-1] / 1000, max(c) / 1000
    o["rise_shell_max_c"] = round(o["t_shell_max_end"] - o["t_shell_max_start"], 2)
    o["rise_cpu_max_c"] = round(o["t_cpu_max_max"] - o["t_cpu_max_start"], 2)
    for k, name in (("hwm_kb", "peak_rss_mb"), ("rssanon_kb", "peak_rss_anon_mb"), ("rssfile_kb", "peak_rss_file_mb")):
        c = col(rows, k)
        o[name] = round(max(c) / 1024, 1) if c else None
    capped = False
    for p in POLICIES:
        cur, mx = col(rows, f"fcur{p}"), col(rows, f"fmax{p}")
        o[f"fmax_seen_p{p}_khz"], o[f"fmed_p{p}_khz"] = max(cur), int(st.median(cur))
        k = len(cur) // 3
        # drop of median freq between first and last third of the run (needs >=6 samples)
        o[f"fdrop_p{p}_pct"] = round(100 * (1 - st.median(cur[-k:]) / st.median(cur[:k])), 1) if k else None
        o[f"cap_p{p}_khz"] = int(min(mx))    # lowest scaling_max_freq seen (the governor's cap)
        capped |= min(mx) < cpuinfo_max[p]
    o["throttled"] = "yes" if capped else "no"
    # energy: |I| * Vbat integrated over samples (cmd battery current_now, vbat thermal zone)
    pts = [(r["t_up"], abs(r["cur_ua"]) * 1e-6 * r["vbat"] * 1e-3) for r in rows if r.get("cur_ua") is not None and r.get("vbat")]
    o["current_ua_mean"] = int(st.mean(abs(r["cur_ua"]) for r in rows if r["cur_ua"] is not None)) if pts else None
    o["_power_pts"] = pts
    return o


def energy(o, a, b, tokens):
    """Only trustworthy when the phone was on battery for the whole run."""
    pts = o.pop("_power_pts", [])
    if a["charging"] == "yes" or b["charging"] == "yes":
        return {"energy_status": "unavailable (charging)"}
    if len(pts) < 2:
        return {"energy_status": "unavailable (no current samples)"}
    j = sum((t1 - t0) * (p0 + p1) / 2 for (t0, p0), (t1, p1) in zip(pts, pts[1:]))
    dur = pts[-1][0] - pts[0][0]
    return {"energy_status": "ok", "avg_power_w": round(j / dur, 3), "energy_j": round(j, 2),
            "energy_j_per_token": round(j / tokens, 4) if tokens else None}


# ---------------------------------------------------------------- harness
def git_info():
    def g(*a):
        return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()
    return g("rev-parse", "--short", "HEAD"), "yes" if g("status", "--porcelain", "--", ".", ":!results") else "no"


def cooldown(phone, ctx, cfg):
    """Wait until the skin zone <= target_c AND the hottest cpu-* zone <= cpu_target_c (SoC cools in
    seconds, skin in minutes; the skin alone let the cores start the next run at ~95 C)."""
    t0 = time.time()
    cpu_cmd = "cat " + " ".join(ctx["cpu_paths"])
    def read():
        skin = phone.temp_c(ctx["zpath"])
        return skin, max(int(x) for x in phone.sh(cpu_cmd).split()) / 1000
    first = cur = read()
    if cfg.get("enabled", True) is False:  # back-to-back heat series: record the zones, never wait
        return first[0], cur[0], cur[1], 0.0, "off"
    ok = lambda c: c[0] <= cfg["target_c"] and c[1] <= cfg.get("cpu_target_c", 50)
    if not ok(cur):
        time.sleep(cfg.get("min_wait_s", 5))
    while not ok(cur) and time.time() - t0 < cfg["timeout_s"]:
        time.sleep(cfg.get("poll_s", 10))
        cur = read()
    return first[0], cur[0], cur[1], round(time.time() - t0, 1), "yes" if ok(cur) else "no (timeout)"


def one_run(phone, cfg, run, rep, warm, outdir, ctx):
    """Execute one repeat on the phone and return a CSV row dict."""
    vdir = f"{DEV}/{run['variant']}"
    args = [a.replace("{model}", cfg["model"]) for a in run["args"]]
    if "prompt" in run:
        args = [a.replace("{prompt}", f"{DEV_BENCH}/prompts/{run['prompt']}.txt") for a in args]
    cmd = ["./" + run["binary"], *args]
    cmd = [*run.get("wrap", []), *cmd]  # e.g. ["taskset", "fc"]
    if run.get("env"):  # e.g. {"GGML_OP_PROFILE": "1"}
        cmd = ["env", *(f"{k}={v}" for k, v in run["env"].items()), *cmd]
    cd = cooldown(phone, ctx, cfg["cooldown"])
    before = phone.state()
    floor = cfg.get("min_battery_pct", 20)  # below ~20% on battery the voltage sags and the phone can shut down
    if before["charging"] == "no" and before["level"] < floor:
        sys.exit(f"battery {before['level']}% < min_battery_pct {floor}%: charge the phone, then rerun")
    dev_out = f"{DEV_BENCH}/out/current"
    phone.sh(f"rm -rf {dev_out}")
    t0, wall0 = datetime.datetime.now().astimezone().isoformat(timespec="seconds"), time.time()
    wd = run.get("timeout_s", cfg.get("timeout_s", 600))
    phone.adb("shell", f"WD_TIMEOUT={wd} WD_MIN_AVAIL_KB={cfg.get('min_avail_kb', 800000)} WD_LOW_N={cfg.get('low_samples', 4)} WD_TASKS={int(run.get('tasks', False))} "
              f"sh {DEV_BENCH}/device_run.sh {dev_out} {cfg['sample_interval_s']} {int(cfg.get('current', True))} "
              f"{vdir} {shlex.join(cmd)}", timeout=wd + 120)
    wall = time.time() - wall0
    after = phone.state()
    raw = os.path.join(outdir, "raw", run["id"] + (f"-{run['prompt']}" if "prompt" in run else ""), "warmup" if warm else f"rep{rep}")
    os.makedirs(raw, exist_ok=True)
    for f in ("stdout.txt", "stderr.txt", "samples.tsv", "meta.txt") + (("tasks.tsv",) if run.get("tasks") else ()):
        phone.adb("pull", f"{dev_out}/{f}", os.path.join(raw, f))
    meta = dict(kv.split("=") for kv in open(os.path.join(raw, "meta.txt")).read().split())
    out, err = (open(os.path.join(raw, f), errors="replace").read() for f in ("stdout.txt", "stderr.txt"))
    res = parse_run(run["parser"], out, err) if meta["rc"] == "0" else {"extra_metrics": ""}
    an = analyse(load_samples(os.path.join(raw, "samples.tsv")), ctx["cpuinfo_max"])
    en = energy(an, before, after, (res.get("n_prompt") or 0) + (res.get("n_gen") or 0))
    row = {"config": cfg["name"], "run_id": run["id"], "prompt_name": run.get("prompt", ""), "rep": rep, "warmup": int(warm),
           "timestamp": t0, "git_commit": ctx["git"][0], "git_dirty": ctx["git"][1], "variant": run["variant"],
           "binary": run["binary"], "model_file": os.path.basename(cfg["model"]), "model_size_bytes": ctx["model_size"],
           "cmdline": f"cd {vdir} && LD_LIBRARY_PATH=. " + shlex.join(cmd), "exit_code": meta["rc"], "abort": meta.get("abort", "none"), "wall_s": round(wall, 1),
           "sampler_interval_s": cfg["sample_interval_s"], "cooldown_zone": ctx["zone"], "cooldown_start_c": cd[0],
           "cooldown_end_c": cd[1], "cooldown_cpu_max_end_c": cd[2], "cooldown_wait_s": cd[3], "cooldown_reached": cd[4], **res, **an, **en,
           "charging": before["charging"], "power_source": before["power_source"], "screen": before["screen"],
           "airplane_mode": before["airplane"], "brightness": before["brightness"]}
    row["threads"] = run.get("threads", res.get("threads"))
    for k in ("level", "voltage_mv", "charge_counter_uah"):
        row[f"batt_{k}_start"], row[f"batt_{k}_end"] = before[k], after[k]
    return row


FIRST = ["config", "run_id", "prompt_name", "rep", "warmup", "timestamp", "git_commit", "git_dirty", "variant", "binary",
         "model_file", "model_size_bytes", "threads", "cmdline", "exit_code", "abort", "wall_s", "decode_tps", "prompt_tps", "ttft_ms",
         "ttft_source", "n_prompt", "n_gen", "peak_rss_mb", "peak_rss_anon_mb", "peak_rss_file_mb", "rise_shell_max_c",
         "rise_cpu_max_c", "throttled"]
SUMMARY_METRICS = ["decode_tps", "prompt_tps", "ttft_ms", "peak_rss_mb", "rise_shell_max_c", "rise_cpu_max_c",
                   "t_shell_max_max", "t_cpu_max_max", "avg_power_w", "energy_j_per_token"]


def write_csvs(outdir, rows):
    keys = FIRST + sorted({k for r in rows for k in r} - set(FIRST))
    with open(os.path.join(outdir, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys, restval="")
        w.writeheader()
        w.writerows(rows)
    groups = {}
    for r in rows:
        if not r["warmup"]:
            groups.setdefault((r["run_id"], r["prompt_name"]), []).append(r)
    out = []
    for (rid, pn), g in groups.items():
        s = {"run_id": rid, "prompt_name": pn, "variant": g[0]["variant"], "threads": g[0]["threads"], "n": len(g),
             "n_failed": sum(r["exit_code"] != "0" for r in g), "n_throttled": sum(r.get("throttled") == "yes" for r in g),
             "energy_status": g[0].get("energy_status", "")}
        for m in SUMMARY_METRICS:
            v = [r[m] for r in g if r.get(m) not in (None, "")]
            for suffix, fn in (("median", st.median), ("min", min), ("max", max)):
                s[f"{m}_{suffix}"] = round(fn(v), 2) if v else ""
        out.append(s)
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]) if out else ["n"])
        w.writeheader()
        w.writerows(out)


def setup(phone, cfg):
    """Push sampler + prompts + zone list; return context for runs."""
    zones = [(n, p) for n, p in phone.zones() if ZONE_RE.match(n)]
    zfile = os.path.join(ROOT, "results", ".zones.tmp")
    os.makedirs(os.path.dirname(zfile), exist_ok=True)
    open(zfile, "w").write("".join(f"{n} {p}\n" for n, p in zones))
    phone.sh(f"mkdir -p {DEV_BENCH}/prompts {DEV_BENCH}/out")
    phone.adb("push", zfile, f"{DEV_BENCH}/zones")
    os.remove(zfile)
    phone.adb("push", os.path.join(ROOT, "bench", "device_run.sh"), f"{DEV_BENCH}/device_run.sh")
    for f in os.listdir(os.path.join(ROOT, "bench", "prompts")):
        phone.adb("push", os.path.join(ROOT, "bench", "prompts", f), f"{DEV_BENCH}/prompts/{f}")
    zname = cfg["cooldown"].get("zone", "shell_max")
    zpath = dict(zones)[zname]
    size = int(phone.sh(f"stat -c %s {cfg['model']}").strip())
    cm = phone.sh("cat " + " ".join(f"/sys/devices/system/cpu/cpufreq/policy{p}/cpuinfo_max_freq" for p in POLICIES)).split()
    return {"cpuinfo_max": dict(zip(POLICIES, map(int, cm))), "zpath": zpath, "zone": zname, "cpu_paths": [p for n, p in zones if n.startswith("cpu-")], "git": git_info(), "model_size": size}


def calibrate(phone, seconds, interval, current):
    """Sampler CPU cost with an idle workload (`sleep`): ticks are clock ticks (100 Hz)."""
    cfg = {"name": "cal", "model": f"{DEV}/models/x", "cooldown": {}, "sample_interval_s": interval}
    phone.sh(f"mkdir -p {DEV_BENCH}/out")
    zones = [(n, p) for n, p in phone.zones() if ZONE_RE.match(n)]
    phone.sh("printf '%s' " + shlex.quote("".join(f"{n} {p}\n" for n, p in zones)) + f" > {DEV_BENCH}/zones")
    phone.adb("push", os.path.join(ROOT, "bench", "device_run.sh"), f"{DEV_BENCH}/device_run.sh")
    phone.adb("shell", f"sh {DEV_BENCH}/device_run.sh {DEV_BENCH}/out/cal {interval} {current} {DEV} sleep {seconds}", timeout=seconds + 60)
    meta = dict(kv.split("=") for kv in phone.sh(f"cat {DEV_BENCH}/out/cal/meta.txt").split())
    ticks = int(meta["sh_ticks"]) + int(meta["child_ticks"])
    print(f"interval={interval}s current={current}: {meta['samples']} samples in {seconds}s, "
          f"sampler CPU = {ticks/100:.2f} s ({ticks/seconds:.1f}% of one core)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--serial", default=os.environ.get("ANDROID_SERIAL"))
    ap.add_argument("--out", help="output dir (default results/<name>-<timestamp>)")
    ap.add_argument("--repeats", type=int, help="override config repeats")
    ap.add_argument("--only", help="run only this run id")
    ap.add_argument("--calibrate-sampler", type=int, metavar="SECONDS")
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--no-current", action="store_true")
    a = ap.parse_args()
    if sys.platform == "darwin":  # a sleeping host stalls the run between repeats and lets the phone cool
        subprocess.Popen(["caffeinate", "-i", "-s", "-w", str(os.getpid())])
    if a.calibrate_sampler:
        return calibrate(Phone(a.serial), a.calibrate_sampler, a.interval, 0 if a.no_current else 1)
    cfg = json.load(open(a.config))
    phone = Phone(a.serial or cfg.get("serial"))
    ctx = setup(phone, cfg)
    outdir = a.out or os.path.join(ROOT, "results", f"{cfg['name']}-{datetime.datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(outdir)
    runs = []
    for r in cfg["runs"]:
        if a.only and r["id"] != a.only:
            continue
        runs += [dict(r, prompt=p) for p in r.get("prompts", [])] or [r]
    rows = []
    for run in runs:
        for rep in range(0 if cfg.get("warmup", 1) else 1, (a.repeats or cfg.get("repeats", 5)) + 1):
            print(f"[{run['id']}{'/' + run['prompt'] if 'prompt' in run else ''}] {'warmup' if rep == 0 else f'rep {rep}'}", flush=True)
            row = one_run(phone, cfg, run, rep, rep == 0, outdir, ctx)
            print(f"   decode {row.get('decode_tps')} t/s  prompt {row.get('prompt_tps')} t/s  rss {row.get('peak_rss_mb')} MB  "
                  f"dT {row.get('rise_shell_max_c')} C  throttled={row.get('throttled')}  cooldown {row['cooldown_wait_s']}s", flush=True)
            rows.append(row)
            write_csvs(outdir, rows)    # rewrite each time so a crash keeps what exists
    print("wrote", outdir)


if __name__ == "__main__":
    sys.exit(main())
