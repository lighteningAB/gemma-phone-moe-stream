#!/usr/bin/env python3
"""collect.py [--pull] [DIR]   One table from one battery test.

--pull  copies the newest REAL or REHEARSAL log folder from the phone to ../logs/ first (adb; set ANDROID_SERIAL if several devices).
DIR     a log folder (default with --pull: the one just pulled). Folders and lines marked TEST or REHEARSAL never give energy
        numbers; for a rehearsal it prints which steps worked instead.

How a phase's energy is computed: time-weighted (trapezoid) mean of current x voltage inside the phase, without its first 3 s and
last 1 s (the gauge averages over about 1 s), times the length of the phase. Idle draw = mean of the two idle phases of the same
run, weighted by length (model loaded, same screen). Net = (phase power - idle power) x time / tokens. The battery's own charge
counter gives a second, independent-ish figure (steps of 1 mAh = about 14 J).

A reading the phone did not answer is an empty field in the samples: it is left out, never taken as 0. Runs are "not used" (left
out of every median, listed with the reason) or MARKED (used, shown with a * and the reason)."""
import glob, gzip, math, os, re, statistics as st, subprocess, sys

HEAD, TAIL = 3000, 1000                      # ms cut from the ends of a phase
JOB = (500, 150)                             # one realistic job: prompt tokens, reply tokens
PHONE = "/data/local/tmp/gemma/npu-battery/logs"
COLUMNS = "kind,boot_ms,mono_ms,run,current_ua,charge_uah,vbat_mv,status,plugged,level,fw_mv,battery_mc,skin_mc,cpu_mc,gpu_mc,nsp_mc,memavail_kb"
PHASES = ("idle", "prompt", "reply", "idle2")
STEP = 400                                   # ms between two battery readings
MISSING = 0.03                               # mark a run when more than this share of a phase has no reading
IDLE_MAX, BARE_MAX = 5, 4                    # W: more than this while idle = something else draws power, the run is not used


def pull(dest):
    names = subprocess.run(["adb", "shell", f"ls -d {PHONE}/REAL-* {PHONE}/REHEARSAL-* 2>/dev/null"], capture_output=True, text=True).stdout.split()
    if not names:
        sys.exit("no REAL or REHEARSAL log folder on the phone")
    names.sort(key=lambda n: os.path.basename(os.path.normpath(n)).split("-", 1)[-1])      # by date and time
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["adb", "pull", "-q", names[-1], dest], check=True)
    return os.path.join(dest, os.path.basename(names[-1]))


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def number(v):
    return float(v) if v else math.nan        # empty = the phone did not answer


def load(d):
    """-> kind, events [(word, dict)], samples [dict of numbers], logs {run: [line]}, notes"""
    base = os.path.basename(os.path.normpath(d))
    kind = base.split("-")[0]
    if kind not in ("REAL", "TEST", "REHEARSAL"):
        sys.exit(f"{d}: not a battery test folder")
    notes, kinds, events, samples, logs = [], {kind}, [], [], {}

    def lines(p):
        gz = not os.path.exists(p) and os.path.exists(p + ".gz")   # kept logs are zipped
        if not gz and not os.path.exists(p):
            notes.append(f"missing file {os.path.basename(p)}")
            return []
        with (gzip.open(p + ".gz", "rt", errors="replace", newline="\n") if gz else open(p, errors="replace", newline="\n")) as f:
            t = f.read()
        if t and not t.endswith("\n"):       # the phone stopped in the middle of a line
            notes.append(f"{os.path.basename(p)}: last line cut off, ignored")
            t = t[: t.rfind("\n") + 1]
        return t.split("\n")[:-1]                # only \n ends a line: a reply may hold \r and other odd line ends

    for l in lines(f"{d}/{kind}-events.log"):
        w = l.split(" ", 4)
        if len(w) < 4:
            continue
        kinds.add(w[0])
        events.append((w[3], {**kv(w[4] if len(w) > 4 else ""), "t": float(w[1])}))
    rows = lines(f"{d}/{kind}-samples.csv")
    if rows:
        head = COLUMNS.split(",")
        for l in rows[rows[0].startswith("kind,"):]:      # the header line may be missing
            c = l.split(",")
            if len(c) != len(head):
                notes.append("a damaged sample line was skipped")
                continue
            kinds.add(c[0])
            samples.append({k: number(v) for k, v in zip(head[1:], c[1:])})
    for p in sorted({x.removesuffix(".gz") for x in glob.glob(f"{d}/{kind}-run-*.log*")}):
        ls = lines(p)
        kinds |= {l.split(" ", 1)[0] for l in ls}
        logs[int(re.search(r"-run-(\d+)-", p).group(1))] = ls
    return kind if kinds <= {kind} else "REHEARSAL" if "REHEARSAL" in kinds else "TEST", events, samples, logs, notes


def steps_ma(s):
    """Mean current from the charge counter: whole mAh between its first and last change inside the window."""
    s = [x for x in s if not math.isnan(x["charge_uah"])]
    ch = [(b["boot_ms"], b["charge_uah"]) for a, b in zip(s, s[1:]) if a["charge_uah"] != b["charge_uah"]]
    if len(ch) < 3:
        return None
    return abs(ch[-1][1] - ch[0][1]) / 1000 / ((ch[-1][0] - ch[0][0]) / 3.6e6)


def tmean(s, lo, hi, val):
    """Time-weighted (trapezoid) mean of val(x) across [lo, hi], holding end samples to the window edges."""
    vs = [val(x) for x in s]
    if hi <= lo:
        return st.fmean(vs)
    ts = [x["boot_ms"] for x in s]
    area = vs[0] * (ts[0] - lo) + vs[-1] * (hi - ts[-1]) + sum((a + b) / 2 * (t2 - t1) for a, b, t1, t2 in zip(vs, vs[1:], ts, ts[1:]))
    return area / (hi - lo)


def analyse_run(no, start, end, samples, lines, real):
    """-> (result dict or None, reason)"""
    if end is None:
        return None, "run never ended (phone stopped?)"
    if end.get("valid") != "1":
        return None, end.get("why", "?")
    ph = {}
    for l in lines or []:
        w = kv(l)
        if l.split(" ", 1)[-1].startswith("E phase="):
            ph.setdefault(w["phase"], {}).update({k: float(v) for k, v in w.items() if k != "phase"})
    if not any(l.split(" ", 1)[-1].startswith("E done ") for l in lines or []) or any(p not in ph or "end" not in ph[p] or "start" not in ph[p] for p in PHASES + ("load",)):
        return None, "phase marks missing"
    r = {"mode": start["mode"], "no": no, "start_c": float(start["start_mc"]) / 1000, "level": int(start["level"]), "in_band": start.get("in_band") == "1", "p": {}, "marks": []}
    if float(end.get("slept_ms", 0)) > 100:
        return None, "phone slept"
    span = [x for x in samples if ph["load"]["start"] <= x["boot_ms"] < ph["idle2"]["end"]]
    if real and any(x["plugged"] > 0 or x["status"] in (2, 5) for x in span):      # -1 = no answer: says nothing about the cable
        return None, "power was connected during the run"
    known = [ph["load"]["start"]] + [x["boot_ms"] for x in span if x["plugged"] == 0] + [ph["idle2"]["end"]]
    if real and max(y - x for x, y in zip(known, known[1:])) > 3000:
        return None, "for more than 3 s the phone did not say whether the cable was in"
    for name in PHASES + ("load",):
        a, b = ph[name]["start"], ph[name]["end"]
        dur = (b - a) / 1000
        r["p"][name] = q = {"s": dur, "tokens": int(ph[name].get("tokens", 0)), "reps": int(ph[name].get("reps", 0))}
        if not real:
            continue
        win = [x for x in samples if a <= x["boot_ms"] < b]
        cut = (0, 0) if name == "load" else (HEAD, TAIL)      # a load is not steady: no cut
        lo, hi = a + cut[0], b - cut[1]
        s = [x for x in win if lo <= x["boot_ms"] <= hi and not math.isnan(x["current_ua"]) and not math.isnan(x["vbat_mv"])]
        edges = [lo] + [x["boot_ms"] for x in s] + [hi]
        gap = max([y - x for x, y in zip(edges, edges[1:])])
        if name != "load" and (len(s) < 20 or gap > 3000):
            return None, f"battery readings missing in {name} ({gap / 1000:.1f} s without one)"
        if not s:
            return None, f"battery readings missing in {name}"
        if name == "load" and gap > 1500:
            r["marks"].append(f"battery readings missing in load ({gap / 1000:.1f} s without one)")
        if max(x["current_ua"] for x in s) > 0:
            return None, f"battery was charging during {name}"
        lost = max(0.0, 1 - len(s) / max(1, (hi - lo) / STEP))
        if name != "load" and lost > MISSING:
            r["marks"].append(f"{lost:.0%} of the battery readings missing in {name}")
        q["w"] = tmean(s, lo, hi, lambda x: -x["current_ua"] * x["vbat_mv"] * 1e-9)
        q["ma"], q["count_ma"], q["v"] = tmean(s, lo, hi, lambda x: -x["current_ua"] / 1000), steps_ma(s), tmean(s, lo, hi, lambda x: x["vbat_mv"] / 1000)
    if real:
        i1, i2 = r["p"]["idle"], r["p"]["idle2"]
        r["idle_w"] = (i1["w"] * i1["s"] + i2["w"] * i2["s"]) / (i1["s"] + i2["s"])
        for name in ("prompt", "reply"):
            q = r["p"][name]
            q["gross"], q["net"] = q["w"] * q["s"] / q["tokens"], (q["w"] - r["idle_w"]) * q["s"] / q["tokens"]
        bare = [x for x in samples if start["t"] - 10000 <= x["boot_ms"] < start["t"] and not math.isnan(x["current_ua"] * x["vbat_mv"])]
        r["bare_w"] = tmean(bare, start["t"] - 10000, start["t"], lambda x: -x["current_ua"] * x["vbat_mv"] * 1e-9) if bare else None
        if r["idle_w"] > IDLE_MAX or (r["bare_w"] or 0) > BARE_MAX:
            return None, f"something else was drawing power: {r['idle_w']:.1f} W while idle, {f(r['bare_w'], 1)} W before the load"
    return r, ""


def analyse(d):
    kind, events, samples, logs, notes = load(d)
    real = kind == "REAL"
    begin = next((e for w, e in events if w == "begin"), {})
    if real and begin.get("kind") != "REAL":
        kind, real = "REHEARSAL" if begin.get("kind") == "REHEARSAL" else "TEST", False
        notes.append("the log does not say it is a REAL run")
    fin = next((e for w, e in events if w == "end"), None)
    starts = {int(e["n"]): e for w, e in events if w == "run_start"}
    ends = {int(e["n"]): e for w, e in events if w == "run_end"}
    good, bad, front, off = [], [], {}, {}
    for w, e in events:
        if w == "front" and (e.get("page") != "ok" or e.get("screen") == "off"):
            if e.get("page") == "screen_off" or e.get("screen") == "off":
                off.setdefault(int(e["run"]), f"the screen was off at {e.get('at')}")
            else:
                what = f"the test page was covered by {e.get('window')}" if e.get("page") == "covered" else "not known what was on the screen"
                front.setdefault(int(e["run"]), []).append(f"{what} at {e.get('at')}")
    for n, s in sorted(starts.items()):
        r, why = analyse_run(n, s, ends.get(n), samples, logs.get(n), real)
        if r and n in off:
            r, why = None, off[n]
        if r:
            r["marks"] += front.get(n, [])
        (good.append(r) if r else bad.append((n, s["mode"], why)))
    modes = [m for m in begin.get("modes", "").split(",") if m] or sorted({r["mode"] for r in good})
    want = int(begin.get("rounds", 3))
    return dict(kind=kind, real=real, good=good, bad=bad, notes=notes, modes=modes, want=want, begin=begin, end=fin, samples=samples, events=events, plan=next((e.get("runs", "") for w, e in events if w == "order"), ""))


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def report(a, out=print):
    end = a["end"]
    out(f"Test: {a['kind']}. {len(a['good'])} good runs of {a['want'] * len(a['modes'])} wanted. Ended: {end['reason'] if end else 'NO END LINE: the test was cut off'}.")
    if end and end.get("settings_restored") == "0":
        out("WARNING: the phone's screen settings were NOT put back. Run restore.sh.")
    for n, m, why in a["bad"]:
        out(f"  not used: run {n} ({m}): {why}")
    for r in a["good"]:
        for x in r["marks"]:
            out(f"  MARKED: run {r['no']} ({r['mode']}): {x}")
    for x in sorted(set(a["notes"])):
        out(f"  note: {x}" + (f" ({a['notes'].count(x)} times)" if a["notes"].count(x) > 1 else ""))
    by = {m: [r for r in a["good"] if r["mode"] == m] for m in a["modes"]}
    for m, rs in by.items():
        if len(rs) < a["want"]:
            out(f"  INCOMPLETE: {m} has {len(rs)} of {a['want']} runs")
    if not a["real"]:
        out(f"{a['kind']} data: no energy numbers are given. Speeds only:")
        out(f"{'mode':10} {'phase':7} {'runs':>4} {'tok/s':>7}  each run")
        for m, rs in by.items():
            for p in ("prompt", "reply"):
                v = [r["p"][p]["tokens"] / r["p"][p]["s"] for r in rs]
                if v:
                    out(f"{m:10} {p:7} {len(v):4} {st.median(v):7.1f}  {', '.join(f'{x:.1f}' for x in v)}")
        return
    if a["plan"]:
        out(f"Order of the runs: {a['plan'].replace(',', ', ')}")
    out("\nJoules per token. 'net' = idle draw subtracted, 'gross' = everything the battery gave.")
    out(f"{'mode':10} {'phase':7} {'runs':>4} {'net J/tok':>10} {'gross':>7} {'idle W':>7} {'load W':>7} {'tok/s':>7}  {'net, each run':26} {'start C':14} battery %")
    med = {}
    for m, rs in by.items():
        for p in ("prompt", "reply"):
            if not rs:
                continue
            net, gross = [r["p"][p]["net"] for r in rs], [r["p"][p]["gross"] for r in rs]
            med[m, p] = (st.median(net), st.median(gross))
            out(f"{m:10} {p:7} {len(rs):4} {st.median(net):10.4f} {st.median(gross):7.4f} {st.median(r['idle_w'] for r in rs):7.2f} {st.median(r['p'][p]['w'] for r in rs):7.2f} "
                f"{st.median(r['p'][p]['tokens'] / r['p'][p]['s'] for r in rs):7.1f}  {', '.join(f'{x:.4f}' + '*' * bool(r['marks']) for x, r in zip(net, rs)):26} {', '.join(('' if r['in_band'] else '!') + format(r['start_c'], '.0f') for r in rs):14} {', '.join(str(r['level']) for r in rs)}")
    out(f"\nOne job ({JOB[0]} prompt tokens, {JOB[1]}-token reply), from the medians. Model load is separate.")
    out(f"{'mode':10} {'net J':>7} {'gross J':>8} {'net mWh':>8} {'load J':>7} {'load s':>7} {'idle W loaded':>14} {'idle W before load':>19}")
    for m, rs in by.items():
        if rs:
            n, g = (JOB[0] * med[m, "prompt"][i] + JOB[1] * med[m, "reply"][i] for i in (0, 1))
            out(f"{m:10} {n:7.1f} {g:8.1f} {n / 3.6:8.2f} {st.median(r['p']['load']['w'] * r['p']['load']['s'] for r in rs):7.1f} {st.median(r['p']['load']['s'] for r in rs):7.1f} {st.median(r['idle_w'] for r in rs):14.2f} {f(st.median([r['bare_w'] for r in rs if r['bare_w'] is not None] or [float('nan')])):>19}")
    if any(m.startswith("split-") for m in a["modes"]):
        out("  split modes: the reply phase includes one handover of the chat state per reply. Two copies of the model are loaded;")
        out("  what the second copy draws while idle is in 'idle W loaded' and in the gross figures, not in the net ones.")
    if any(r["marks"] for r in a["good"]):
        out("  * = used, but MARKED above")
    if any(not r["in_band"] for r in a["good"]):
        out("  ! = started above the temperature band (the wait limit ran out)")
    # second source: the charge counter over every loaded phase, and over the whole unplugged time
    rat = [q["count_ma"] / q["ma"] for r in a["good"] for k, q in r["p"].items() if k in ("prompt", "reply") and q["count_ma"]]
    t0 = next((e["t"] for w, e in a["events"] if w == "unplugged"), -math.inf)
    stretches, cur_st = [], []
    for x in a["samples"]:
        if x["boot_ms"] < t0:
            continue
        if x["plugged"] > 0 or x["status"] in (2, 5):
            if cur_st:
                stretches.append(cur_st); cur_st = []
            continue
        if x["plugged"] != 0 or math.isnan(x["current_ua"] + x["charge_uah"]):
            continue
        if cur_st:
            prev = cur_st[-1]
            dt = x["boot_ms"] - prev["boot_ms"]
            slept = not math.isnan(x["mono_ms"] + prev["mono_ms"]) and abs((x["boot_ms"] - x["mono_ms"]) - (prev["boot_ms"] - prev["mono_ms"])) > 100
            if dt > 3000 or slept:
                stretches.append(cur_st); cur_st = []
        cur_st.append(x)
    if cur_st:
        stretches.append(cur_st)
    c = sum(st_s[0]["charge_uah"] - st_s[-1]["charge_uah"] for st_s in stretches if len(st_s) >= 2)
    i = sum((-(x["current_ua"] + y["current_ua"]) / 2) * (y["boot_ms"] - x["boot_ms"]) / 3.6e6 for st_s in stretches for x, y in zip(st_s, st_s[1:]))
    out("\nCheck against the battery's charge counter (1.00 = both agree):")
    if rat:
        out(f"  prompt and reply phases: median {st.median(rat):.3f}, range {min(rat):.3f} to {max(rat):.3f} ({len(rat)} phases)")
    if sum(len(st_s) for st_s in stretches) > 2 and c >= 20000:
        r_ci = c / i if i else float("inf")
        out(f"  whole unplugged time: counter {c / 1000:.0f} mAh, current x time {i / 1000:.0f} mAh, ratio {r_ci:.3f}")
        if not 0.93 <= r_ci <= 1.07:
            out("  WARNING: the two sources differ by more than 7%: do not trust the joules before this is explained")
    else:
        out("  whole unplugged time: too little charge used to compare")


def rehearsal(a, out=print):
    """A rehearsal proves steps, not numbers. -> did all of them work?"""
    ev, end = a["events"], a["end"] or {}
    at = lambda word, after=0: next((e["t"] for w, e in ev if w == word and e["t"] >= after), None)
    t0, press = at("unplugged"), at("press_the_power_button")
    back = next((e["t"] for w, e in ev if w == "stop" and e.get("reason") == "power_returned"), None)
    runs = [e for w, e in ev if w == "run_end"]
    run = runs[-1] if runs else {}
    n_starts = sum(1 for w, _ in ev if w == "run_start")
    not_tried = back is None and end.get("reason") == "finished"
    t1 = (back - 2000) if back is not None else (run["t"] if run else end.get("t"))
    s = [x for x in a["samples"] if t0 is not None and t1 is not None and t0 <= x["boot_ms"] <= t1]            # the last 2 s: the plug goes in
    lost = at("screen_lost", press) if press else None; lit = at("screen_back", lost) if lost else None
    valid_t = [x["boot_ms"] for x in s if not math.isnan(x["current_ua"]) and x["plugged"] == 0]
    edges = [t0] + valid_t + [t1] if t0 is not None and t1 is not None and t1 > t0 else []
    gap = max([y - x for x, y in zip(edges, edges[1:])] or [1e9])
    fr = [e.get("page") for w, e in ev if w == "front"]
    cur = [x["current_ua"] for x in s if not math.isnan(x["current_ua"])]
    if not_tried:
        plug_ok = None
    elif back is None or not run or n_starts != len(runs):
        plug_ok = False
    elif run["t"] >= back:
        plug_ok = run.get("why") == "power_returned" and run["t"] - back <= 5000
    else:
        plug_ok = run.get("valid") == "1" and end.get("reason") == "power_returned" and 0 <= end["t"] - back <= 10000
    dur_s = ((back if back is not None else (t1 or 0)) - (t0 or 0)) / 1000 if t0 is not None else 0
    checks = [
        ("the test saw the cable go", t0 is not None, ""),
        ("every reading says 'not plugged' until the cable came back", bool(s) and all(x["plugged"] in (0, -1) and x["status"] not in (2, 5) for x in s) and any(x["plugged"] == 0 for x in s), f"{len(s)} readings"),
        ("current is negative (the battery gives) in every reading", bool(cur) and max(cur) < 0, f"{len(cur)} readings, {len(s) - len(cur)} without an answer"),
        ("no gap in the readings over 1.5 s", gap <= 1500, f"longest {gap / 1000:.1f} s, {dur_s:.0f} s with the cable out"),
        ("the power button turned the screen off and the test lit it again", lit is not None, f"after {(lit - lost) / 1000:.1f} s" if lit else ""),
        ("the model read the prompt and wrote with the cable out", bool(fr) and any("reply:start" in e.get("at", "") for w, e in ev if w == "front"), ""),
        ("the test page was in front at every check", bool(fr) and all(x == "ok" for x in fr), f"{len(fr)} checks"),
        ("the cable coming back ended the test at once", plug_ok, ""),
        ("the screen settings are back", end.get("settings_restored") == "1", "")]
    out("\nRehearsal, step by step:")
    for what, good, more in checks:
        tag = "NOT TRIED" if good is None else "ok    " if good else "FAILED"
        out(f"  {tag} {what}" + (f" ({more})" if more else ""))
    passed = not any(c[1] is False for c in checks)
    out(("REHEARSAL PASSED, cable-back step not tried" if not_tried else "REHEARSAL PASSED") if passed else "REHEARSAL FAILED: do not start the real test yet")
    return passed


def main():
    args = sys.argv[1:]
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
    d = next((a for a in args if not a.startswith("-")), None)
    if "--pull" in args:
        d = pull(here)
        print("pulled", os.path.normpath(d))
    if not d:
        sys.exit(__doc__)
    a = analyse(d)
    report(a)
    if a["kind"] == "REHEARSAL":
        sys.exit(0 if rehearsal(a) else 1)
    sys.exit(0 if a["real"] and len(a["good"]) >= a["want"] * len(a["modes"]) else 1)


if __name__ == "__main__":
    main()
