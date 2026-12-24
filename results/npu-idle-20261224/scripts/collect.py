#!/usr/bin/env python3
"""collect.py [--pull] [DIR]   Summary and pass/fail check for the NPU idle-power test.

Reuses load/trapezoid/counter primitives from results/npu-battery-20261223/scripts/collect.py.
Refuses to mix TEST, REHEARSAL, and REAL logs (including .tokens files) and never prints power
numbers for TEST or REHEARSAL folders."""
import glob, gzip, importlib.util, math, os, re, statistics as st, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_COLLECT_PATH = os.path.normpath(os.path.join(HERE, "..", "..", "npu-battery-20261223", "scripts", "collect.py"))
_spec = importlib.util.spec_from_file_location("npu_battery_collect", BASE_COLLECT_PATH)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

PHONE = "/data/local/tmp/gemma/npu-idle/logs"
IDLE_PHASES = ("load", "idle", "wake")
PASS_IDLE_DELTA_W = 0.10
PASS_TPS_REL = 0.03
PASS_FIRST_MS = 100.0


def pull(dest):
    names = subprocess.run(
        ["adb", "shell", f"ls -d {PHONE}/REAL-* {PHONE}/REHEARSAL-* 2>/dev/null"],
        capture_output=True, text=True,
    ).stdout.split()
    if not names:
        sys.exit("no REAL or REHEARSAL log folder on the phone")
    names.sort(key=lambda n: os.path.basename(os.path.normpath(n)).split("-", 1)[-1])
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["adb", "pull", "-q", names[-1], dest], check=True)
    return os.path.join(dest, os.path.basename(names[-1]))


def _read_lines(p, notes):
    gz = not os.path.exists(p) and os.path.exists(p + ".gz")
    if not gz and not os.path.exists(p):
        return None
    with (gzip.open(p + ".gz", "rt", errors="replace", newline="\n") if gz else open(p, errors="replace", newline="\n")) as f:
        t = f.read()
    if t and not t.endswith("\n"):
        notes.append(f"{os.path.basename(p)}: last line cut off, ignored")
        t = t[: t.rfind("\n") + 1]
    return t.split("\n")[:-1]


def load_idle(d):
    kind, events, samples, logs, notes = base.load(d)
    folder_kind = os.path.basename(os.path.normpath(d)).split("-")[0]
    kinds = {kind, folder_kind}
    token_files = {}
    for p in sorted({x.removesuffix(".gz") for x in glob.glob(f"{d}/{folder_kind}-run-*.tokens*")}):
        ls = _read_lines(p, notes)
        if not ls:
            continue
        for l in ls:
            w = l.split(" ", 1)
            kinds.add(w[0])
        m = re.search(r"-run-(\d+)-", p)
        if m:
            parts = ls[0].split(" ", 1)
            token_files[int(m.group(1))] = parts[1].strip().split() if len(parts) > 1 else []
    # Also scan for any stray TEST/REHEARSAL files mixed into a REAL folder
    for p in glob.glob(f"{d}/*"):
        bn = os.path.basename(p)
        pref = bn.split("-", 1)[0]
        if pref in ("REAL", "TEST", "REHEARSAL"):
            kinds.add(pref)
    final_kind = folder_kind if kinds <= {folder_kind} else ("REHEARSAL" if "REHEARSAL" in kinds else "TEST")
    if final_kind != folder_kind:
        notes.append("mixed TEST/REHEARSAL/REAL files or lines detected")
    return final_kind, events, samples, logs, token_files, notes


def analyse_run(no, start, end, samples, lines, file_tokens, real):
    if end is None:
        return None, "run never ended (phone stopped?)"
    if end.get("valid") != "1":
        return None, end.get("why", "?")
    ph = {}
    wake_info = None
    log_tokens = None
    for l in lines or []:
        body = l.split(" ", 1)[-1]
        if body.startswith("E phase="):
            w = base.kv(body)
            ph.setdefault(w["phase"], {}).update({k: float(v) for k, v in w.items() if k != "phase"})
        elif body.startswith("E wake "):
            wake_info = base.kv(body)
        elif body.startswith("E reply_tokens "):
            log_tokens = body[len("E reply_tokens "):].strip().split()
    if not any(l.split(" ", 1)[-1].startswith("E done ") for l in lines or []) or any(
        p not in ph or "start" not in ph[p] or "end" not in ph[p] for p in IDLE_PHASES
    ):
        return None, "phase marks missing"
    if wake_info is None or "first_token_ms" not in wake_info or "reply_tps" not in wake_info:
        return None, "wake metrics missing"
    if not log_tokens and not file_tokens:
        return None, "reply tokens missing"
    if log_tokens and file_tokens and log_tokens != file_tokens:
        return None, "reply tokens differ between .log and .tokens file"
    tokens = file_tokens or log_tokens
    if float(end.get("slept_ms", 0)) > 100:
        return None, "phone slept"

    r = {
        "mode": start["mode"],
        "no": no,
        "start_c": float(start["start_mc"]) / 1000,
        "level": int(start["level"]),
        "in_band": start.get("in_band") == "1",
        "p": {},
        "marks": [],
        "first_token_ms": float(wake_info["first_token_ms"]),
        "reply_tps": float(wake_info["reply_tps"]),
        "reply_ms": float(wake_info.get("reply_ms", 0)),
        "first_decode_ms": float(wake_info.get("first_decode_ms", 0)),
        "tokens": tokens,
    }

    span = [x for x in samples if ph["load"]["start"] <= x["boot_ms"] < ph["wake"]["end"]]
    if real and any(x["plugged"] > 0 or x["status"] in (2, 5) for x in span):
        return None, "power was connected during the run"
    known = [ph["load"]["start"]] + [x["boot_ms"] for x in span if x["plugged"] == 0] + [ph["wake"]["end"]]
    if real and max(y - x for x, y in zip(known, known[1:])) > 3000:
        return None, "for more than 3 s the phone did not say whether the cable was in"

    for name in IDLE_PHASES:
        a, b = ph[name]["start"], ph[name]["end"]
        dur = (b - a) / 1000
        r["p"][name] = q = {"s": dur, "tokens": int(ph[name].get("tokens", 0)), "reps": int(ph[name].get("reps", 0))}
        if not real or name == "wake":
            continue
        win = [x for x in samples if a <= x["boot_ms"] < b]
        cut = (0, 0) if name == "load" else (base.HEAD, base.TAIL)
        lo, hi = a + cut[0], b - cut[1]
        s = [x for x in win if lo <= x["boot_ms"] <= hi and not math.isnan(x["current_ua"]) and not math.isnan(x["vbat_mv"])]
        edges = [lo] + [x["boot_ms"] for x in s] + [hi]
        gap = max(y - x for x, y in zip(edges, edges[1:]))
        if name == "idle" and (len(s) < 20 or gap > 3000):
            return None, f"battery readings missing in {name} ({gap / 1000:.1f} s without one)"
        if not s:
            return None, f"battery readings missing in {name}"
        if name == "load" and gap > 1500:
            r["marks"].append(f"battery readings missing in load ({gap / 1000:.1f} s without one)")
        if max(x["current_ua"] for x in s) > 0:
            return None, f"battery was charging during {name}"
        lost = max(0.0, 1 - len(s) / max(1, (hi - lo) / base.STEP))
        if name == "idle" and lost > base.MISSING:
            r["marks"].append(f"{lost:.0%} of the battery readings missing in {name}")
        q["w"] = base.tmean(s, lo, hi, lambda x: -x["current_ua"] * x["vbat_mv"] * 1e-9)
        q["ma"] = base.tmean(s, lo, hi, lambda x: -x["current_ua"] / 1000)
        q["count_ma"] = base.steps_ma(s)
        q["v"] = base.tmean(s, lo, hi, lambda x: x["vbat_mv"] / 1000)

    if real:
        r["idle_w"] = r["p"]["idle"]["w"]
        bare = [x for x in samples if start["t"] - 10000 <= x["boot_ms"] < start["t"] and not math.isnan(x["current_ua"] * x["vbat_mv"])]
        r["bare_w"] = base.tmean(bare, start["t"] - 10000, start["t"], lambda x: -x["current_ua"] * x["vbat_mv"] * 1e-9) if bare else None
        if r["idle_w"] > base.IDLE_MAX or (r["bare_w"] or 0) > base.BARE_MAX:
            return None, f"something else was drawing power: {r['idle_w']:.1f} W while idle, {base.f(r['bare_w'], 1)} W before the load"
    return r, ""


def analyse(d):
    kind, events, samples, logs, token_files, notes = load_idle(d)
    real = kind == "REAL"
    begin = next((e for w, e in events if w == "begin"), {})
    if real and begin.get("kind") != "REAL":
        kind, real = ("REHEARSAL" if begin.get("kind") == "REHEARSAL" else "TEST"), False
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
        r, why = analyse_run(n, s, ends.get(n), samples, logs.get(n), token_files.get(n), real)
        if r and n in off:
            r, why = None, off[n]
        if r:
            r["marks"] += front.get(n, [])
        (good.append(r) if r else bad.append((n, s["mode"], why)))
    modes = [m for m in begin.get("modes", "").split(",") if m] or sorted({r["mode"] for r in good})
    want = int(begin.get("rounds", 3))
    by = {m: [r for r in good if r["mode"] == m] for m in modes}
    checks = evaluate_pass_rule(by, real)
    return dict(
        kind=kind, real=real, good=good, bad=bad, notes=notes, modes=modes, want=want,
        begin=begin, end=fin, samples=samples, events=events, by=by, checks=checks,
        plan=next((e.get("runs", "") for w, e in events if w == "order"), ""),
    )


def evaluate_pass_rule(by, real):
    """Evaluates the 4 pre-registered pass criteria against npu and cpu."""
    npu_rs = by.get("npu", [])
    idle_rs = by.get("npu-idle", [])
    cpu_rs = by.get("cpu", [])
    checks = []

    # 1. Reply text / tokens identical to npu (checked in both TEST and REAL)
    if npu_rs and idle_rs:
        ref = npu_rs[0]["tokens"]
        npu_consistent = all(r["tokens"] == ref for r in npu_rs)
        idle_matches = all(r["tokens"] == ref for r in idle_rs)
        ok_tok = npu_consistent and idle_matches
        detail = f"{len(ref)} tokens, all {len(idle_rs)} npu-idle runs match npu" if ok_tok else (
            "npu runs disagree with each other" if not npu_consistent else "npu-idle tokens differ from npu"
        )
        checks.append(("reply_tokens_identical", ok_tok, detail))
    else:
        checks.append(("reply_tokens_identical", None, "missing npu or npu-idle runs"))

    # 2. Reply tokens/s within 3% of npu
    if npu_rs and idle_rs:
        med_npu = st.median(r["reply_tps"] for r in npu_rs)
        med_idle = st.median(r["reply_tps"] for r in idle_rs)
        rel = abs(med_idle - med_npu) / med_npu if med_npu else float("inf")
        checks.append(("reply_tps_within_3pct", rel <= PASS_TPS_REL, f"npu-idle {med_idle:.2f} vs npu {med_npu:.2f} tok/s ({rel * 100:.2f}%)"))
    else:
        checks.append(("reply_tps_within_3pct", None, "missing npu or npu-idle runs"))

    # 3. First token at most 100 ms later than npu
    if npu_rs and idle_rs:
        med_npu = st.median(r["first_token_ms"] for r in npu_rs)
        med_idle = st.median(r["first_token_ms"] for r in idle_rs)
        diff = med_idle - med_npu
        checks.append(("first_token_le_100ms", diff <= PASS_FIRST_MS, f"npu-idle {med_idle:.1f} vs npu {med_npu:.1f} ms ({diff:+.1f} ms)"))
    else:
        checks.append(("first_token_le_100ms", None, "missing npu or npu-idle runs"))

    # 4. Median idle draw within 0.10 W of cpu (REAL only)
    if real and cpu_rs and idle_rs:
        med_cpu = st.median(r["idle_w"] for r in cpu_rs)
        med_idle = st.median(r["idle_w"] for r in idle_rs)
        diff = med_idle - med_cpu
        checks.append(("idle_within_0.10W_of_cpu", abs(diff) <= PASS_IDLE_DELTA_W, f"npu-idle {med_idle:.3f} vs cpu {med_cpu:.3f} W ({diff:+.3f} W)"))
    elif real:
        checks.append(("idle_within_0.10W_of_cpu", None, "missing cpu or npu-idle runs"))

    return checks


def report(a, out=print):
    end = a["end"]
    out(f"Test: {a['kind']} (idle-wake). {len(a['good'])} good runs of {a['want'] * len(a['modes'])} wanted. Ended: {end['reason'] if end else 'NO END LINE: the test was cut off'}.")
    if end and end.get("settings_restored") == "0":
        out("WARNING: the phone's screen settings were NOT put back. Run restore.sh.")
    for n, m, why in a["bad"]:
        out(f"  not used: run {n} ({m}): {why}")
    for r in a["good"]:
        for x in r["marks"]:
            out(f"  MARKED: run {r['no']} ({r['mode']}): {x}")
    for x in sorted(set(a["notes"])):
        out(f"  note: {x}" + (f" ({a['notes'].count(x)} times)" if a["notes"].count(x) > 1 else ""))
    by = a["by"]
    for m, rs in by.items():
        if len(rs) < a["want"]:
            out(f"  INCOMPLETE: {m} has {len(rs)} of {a['want']} runs")

    npu_ref = by.get("npu", [None])[0]["tokens"] if by.get("npu") else None

    def tok_tag(rs):
        if not rs:
            return "-"
        same_self = all(r["tokens"] == rs[0]["tokens"] for r in rs)
        if npu_ref is None:
            return "self-ok" if same_self else "SELF-DIFF"
        if same_self and rs[0]["tokens"] == npu_ref:
            return "identical"
        return "DIFF"

    if not a["real"]:
        out(f"{a['kind']} data: no power/energy numbers are given. Wake speed and token identity only:")
        out(f"{'mode':14} {'runs':>4} {'1st ms':>8} {'tok/s':>7} {'tokens vs npu':>14}")
        for m, rs in by.items():
            if not rs:
                continue
            out(f"{m:14} {len(rs):4} {st.median(r['first_token_ms'] for r in rs):8.1f} {st.median(r['reply_tps'] for r in rs):7.2f} {tok_tag(rs):>14}")
        out("\nToken/wake checks (TEST only; power rule not evaluated):")
        for name, ok, detail in a["checks"]:
            tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
            out(f"  {tag:4} {name}: {detail}")
        return

    if a["plan"]:
        out(f"Order of the runs: {a['plan'].replace(',', ', ')}")
    out("\nLoaded idle power (60 s window, 3 s head / 1 s tail cut) and wake reply:")
    out(f"{'mode':14} {'runs':>4} {'idle W':>7} {'bare W':>7} {'1st ms':>8} {'tok/s':>7} {'vs npu':>10}  {'idle W, each run':22} {'start C':12} battery %")
    for m, rs in by.items():
        if not rs:
            continue
        bare_vals = [r["bare_w"] for r in rs if r["bare_w"] is not None]
        bare_med = base.f(st.median(bare_vals)) if bare_vals else "-"
        each_w = ", ".join(f"{r['idle_w']:.2f}" + ("*" if r["marks"] else "") for r in rs)
        starts_c = ", ".join(("" if r["in_band"] else "!") + f"{r['start_c']:.0f}" for r in rs)
        lvls = ", ".join(str(r["level"]) for r in rs)
        out(
            f"{m:14} {len(rs):4} {st.median(r['idle_w'] for r in rs):7.2f} {bare_med:>7} "
            f"{st.median(r['first_token_ms'] for r in rs):8.1f} {st.median(r['reply_tps'] for r in rs):7.2f} "
            f"{tok_tag(rs):>10}  {each_w:22} {starts_c:12} {lvls}"
        )

    # Charge counter cross-check over the whole unplugged time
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
    if sum(len(st_s) for st_s in stretches) > 2 and c >= 20000:
        r_ci = c / i if i else float("inf")
        out(f"  whole unplugged time: counter {c / 1000:.0f} mAh, current x time {i / 1000:.0f} mAh, ratio {r_ci:.3f}")
        if not 0.93 <= r_ci <= 1.07:
            out("  WARNING: the two sources differ by more than 7%: do not trust the watts before this is explained")
    else:
        out("  whole unplugged time: too little charge used to compare")

    out("\nPass rule evaluation:")
    for name, ok, detail in a["checks"]:
        tag = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        out(f"  {tag:4} {name}: {detail}")
    all_ok = all(ok is True for _, ok, _ in a["checks"]) and len(a["good"]) >= a["want"] * len(a["modes"])
    out(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")


def main():
    args = sys.argv[1:]
    dest = os.path.join(HERE, "..", "logs")
    d = next((a for a in args if not a.startswith("-")), None)
    if "--pull" in args:
        d = pull(dest)
        print("pulled", os.path.normpath(d))
    if not d:
        sys.exit(__doc__)
    a = analyse(d)
    report(a)
    passed = a["real"] and len(a["good"]) >= a["want"] * len(a["modes"]) and all(ok is True for _, ok, _ in a["checks"])
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
