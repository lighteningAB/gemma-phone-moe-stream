#!/usr/bin/env python3
"""Checks collect.py on made-up logs whose answer is known. Run: python3 test_collect.py [TEST-folder-from-the-phone]
With a folder: also takes the phone's own files, puts made-up battery readings of known power into them, and checks the answer."""
import contextlib, gzip, io, os, random, re, sys, tempfile
sys.dont_write_bytecode = True
sys.path.insert(0, os.environ.get("COLLECT_DIR") or os.path.dirname(os.path.abspath(__file__)))   # COLLECT_DIR: an older collect.py, to see what a fix changed
import collect

IDLE_W, V = 1.0, 4.0
TRUE = {  # mode: prompt net J/token, prompt tok/s, reply net J/token, reply tok/s
    "cpu": (0.05, 120, 0.60, 12), "gpu": (0.02, 250, 0.50, 12.5), "npu": (0.03, 73, 0.25, 15), "split-cpu": (0.05, 118, 0.26, 14.6)}
ORDER = "cpu gpu npu split-cpu gpu split-cpu npu cpu split-cpu cpu npu gpu".split()   # what order.h gives for 4 modes x 3 (test_order.c)


def make(root, kind="REAL", cut_run=None, charge_run=None, drift=0.0, leak=0, leak_runs=range(1, 13), odd_ends=False):
    """cut_run: the phone dies in the reply of that run. charge_run: power returns there and the test stops."""
    d = os.path.join(root, f"{kind}-20260101-000000"); os.makedirs(d)
    rnd = random.Random(1); t = 1_000_000.0; uah = 3_500_000.0; ev, sm, logs = [], [], {}
    say = lambda s: ev.append(f"{kind} {t:.0f} 2026-01-01T00:00:00 {s}")

    def power(sec, w, run, plugged=0):
        nonlocal t, uah
        end = t + sec * 1000
        while t < end:
            w_now = w * (1 + drift * (t - 1e6) / 3.6e6) + rnd.gauss(0, 0.05)
            ua = -w_now / V * 1e6
            sm.append(f"{kind},{t:.0f},{t:.0f},{run},{ua if not plugged else 500000:.0f},{uah // 1000 * 1000:.0f},{V * 1000:.0f},{2 if plugged else 3},{plugged},70,4000,34000,33000,50000,40000,40000,9000000")
            uah += ua * 400 / 3.6e6; t += 400
        t = end
    say(f"begin kind={kind} modes=cpu,gpu,npu,split-cpu rounds=3 phases=15,45,45,15,45,30"); say("order runs=" + ",".join(ORDER))
    for n, m in enumerate(ORDER, 1):
        jp, sp, jr, sr = TRUE[m]; L = logs.setdefault((n, m), [])
        power(10, 0.7, 0)
        say(f"run_start n={n} mode={m} start_mc={34000} in_band=1 waited_s=100 level={70 - n} plugged=0")

        def phase(name, sec, w, reps=0, tokens=0):
            L.append(f"{kind} E phase={name} start={t:.0f}"); power(sec, w, n); L.append(f"{kind} E phase={name} end={t:.0f} reps={reps} tokens={tokens}")
        phase("load", 5, 5.0); phase("settle", 15, IDLE_W); phase("idle", 45, leak if leak and n in leak_runs else IDLE_W)
        tok = 553 * 15; phase("prompt", tok / sp, IDLE_W + jp * sp, 15, tok); phase("gap", 10, IDLE_W)
        tok = 150 * 7
        if cut_run == n:
            L.append(f"{kind} E phase=reply start={t:.0f}"); power(20, IDLE_W + jr * sr, n); break
        if charge_run == n:
            L.append(f"{kind} E phase=reply start={t:.0f}"); power(20, IDLE_W + jr * sr, n); power(1, 3, n, 1)
            say("stop reason=power_returned"); say(f"run_end n={n} mode={m} valid=0 why=power_returned slept_ms=0"); say("end good=%d wanted=12 reason=power_returned settings_restored=1" % (n - 1)); break
        phase("reply", tok / sr, IDLE_W + jr * sr, 7, tok); phase("gap2", 10, IDLE_W); phase("idle2", 30, IDLE_W)
        L.append(f"{kind} text reply plain" if not odd_ends else f"{kind} text reply one line\rwith a carriage return,\x0b\x0c\x1c\x85\u2028and other odd line ends"); L.append(f"{kind} E done mode={m} prompt_tokens=553 reply_tokens=150"); say(f"run_end n={n} mode={m} valid=1 why=- slept_ms=0")
    else:
        say("end good=12 wanted=12 reason=finished settings_restored=1")
    head = collect.COLUMNS
    open(f"{d}/{kind}-events.log", "w").write("\n".join(ev) + "\n")
    open(f"{d}/{kind}-samples.csv", "w").write("\n".join([head] + sm) + ("\nREAL,123,4" if cut_run else "\n"))
    for (n, m), L in logs.items():
        open(f"{d}/{kind}-run-{n:02d}-{m}.log", "w", newline="").write("\n".join(L) + "\n")
    return d


def text(a):
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        collect.report(a)
    return o.getvalue()


def near(x, y, rel, what):
    assert abs(x - y) <= rel * abs(y), f"{what}: got {x}, expected {y}"


def like_phone(src, root):
    """The phone's real files, with invented readings: 1 W idle, 5 W prompt, 4 W reply, cable out."""
    d = os.path.join(root, "REAL-phone"); os.makedirs(d); marks, uah, last = [], 3_500_000.0, None
    for f in sorted(os.listdir(src)):
        t = (gzip.open(f"{src}/{f}", "rt", errors="replace", newline="\n") if f.endswith(".gz") else open(f"{src}/{f}", errors="replace", newline="\n")).read().replace("TEST", "REAL")
        if "samples" not in f:
            open(f"{d}/{f.replace('TEST', 'REAL').removesuffix('.gz')}", "w", newline="").write(t)
            if "-run-" in f:
                marks += [(m[1], m[2] == "start", float(m[3])) for m in re.finditer(r"E phase=(\w+) (start|end)=(\d+)", t)]
        else:
            rows = [r.split(",") for r in t.splitlines() if not r.startswith("kind")]
    marks.sort(key=lambda m: m[2])
    for r in rows:
        now, on = float(r[1]), None
        for name, start, t in marks:
            if t > now: break
            on = name if start else None
        ua = -{"prompt": 5, "reply": 4, "load": 3}.get(on, 1) / 4.0 * 1e6
        uah += ua * (now - (last or now)) / 3.6e6; last = now
        r[4], r[5], r[6], r[7], r[8] = f"{ua:.0f}", f"{uah // 1000 * 1000:.0f}", "4000", "3", "0"
    open(f"{d}/REAL-samples.csv", "w").write("\n".join(",".join(r) for r in rows) + "\n")
    a = collect.analyse(d); print("---- phone files, invented readings (NOT a measurement): idle 1 W, prompt 5 W, reply 4 W\n" + text(a)); assert a["good"]
    for r in a["good"]:
        for p, w in (("prompt", 5), ("reply", 4)):
            q = r["p"][p]; near(q["net"], (w - 1) * q["s"] / q["tokens"], 0.01, "phone files " + p)


def edit(d, run, first, n, change, name="REAL-samples.csv"):
    """changes n sample lines of a run, starting with its first-th"""
    p = f"{d}/{name}"; L = open(p).read().split("\n"); hit = next(i for i, l in enumerate(L) if l.split(",")[3:4] == [str(run)]) + first
    for i in range(hit, hit + n):
        c = L[i].split(","); change(c); L[i] = ",".join(c)
    open(p, "w").write("\n".join(L))


def no_plug(c): c[8] = "-1"
def no_current(c): c[4] = "0" if os.environ.get("COLLECT_DIR") else ""   # the old runner wrote 0 for "no answer"
IDLE1 = 60    # in made-up run logs: sample 60 lies in the idle phase (load 5 s, settle 15 s, 0.4 s a sample)


# ---- faults a review found: each of these fails with the collector of 17db88cb
def odd_line_ends(new):
    a = collect.analyse(new("cr", odd_ends=True)); assert a["real"] and len(a["good"]) == 12, (a["kind"], a["notes"][:2], a["bad"][:2])
def one_no_answer_keeps_the_run(new):
    d = new("noanswer"); edit(d, 2, 100, 1, no_plug); a = collect.analyse(d); assert not a["bad"], a["bad"]
def missing_current_is_not_zero(new):
    d = new("nocurrent"); edit(d, 1, IDLE1, 6, lambda c: None); base = collect.analyse(d)["good"][0]; edit(d, 1, IDLE1, 3, no_current); edit(d, 1, IDLE1 + 6, 3, no_current); a = collect.analyse(d); r = a["good"][0]
    near(r["p"]["idle"]["w"], base["p"]["idle"]["w"], 0.01, "idle with 6 readings missing"); s = text(a); assert "run 1 (cpu)" in s and "readings missing" in s and "MARKED" in s, s
def long_silence_drops_the_run(new):
    d = new("silence"); edit(d, 3, IDLE1, 12, no_current); a = collect.analyse(d); assert [b[0] for b in a["bad"]] == [3] and "missing" in a["bad"][0][2], a["bad"]
def do_not_use_is_not_used(new):
    clean, a = collect.analyse(new("noleak")), collect.analyse(new("leak1", leak=12, leak_runs=(1,))); s = text(a); assert [b[0] for b in a["bad"]] == [1] and "do not use" not in s and "drawing power" in s and "INCOMPLETE: cpu has 2 of 3" in s, s
    m = lambda x: collect.st.median(r["p"]["reply"]["net"] for r in x["good"] if r["mode"] == "cpu"); near(m(a), m(clean), 0.02, "cpu median without the bad run")
def covered_page_is_marked(new):
    d = new("covered"); p = f"{d}/REAL-events.log"; t = open(p).read().replace("run_end n=4 mode=split-cpu valid=1 why=- slept_ms=0", "front run=4 at=prompt:end screen=on window=com.example.alarm/.Ring page=covered\nREAL 9 2026-01-01T00:00:00 run_end n=4 mode=split-cpu valid=1 why=- slept_ms=0 covered=1")
    open(p, "w").write(t); a = collect.analyse(d); s = text(a); assert len(a["good"]) == 12 and re.search(r"MARKED: run 4 \(split-cpu\): .*covered by com.example.alarm/.Ring at prompt:end", s) and re.search(r"0\.\d+\*", s), s
def rehearsal_has_no_energy(new):
    a = collect.analyse(new("reh", kind="REHEARSAL")); s = text(a); assert not a["real"] and "J/tok" not in s and "no energy numbers" in s and all("net" not in r["p"]["prompt"] for r in a["good"]), s
    d = os.path.join(os.path.dirname(new("reh2", kind="REHEARSAL")), "REHEARSAL-20260101-000000"); q = os.path.join(os.path.dirname(d), "REAL-x"); os.makedirs(q)   # dressed up as REAL
    for f in os.listdir(d): open(os.path.join(q, f.replace("REHEARSAL", "REAL")), "w", newline="").write(open(os.path.join(d, f), newline="").read())
    a = collect.analyse(q); assert not a["real"] and "J/tok" not in text(a)
def screen_off_front_drops_the_run(new):
    d = new("screenoff"); p = f"{d}/REAL-events.log"; t = open(p).read().replace("run_end n=4 mode=split-cpu valid=1 why=- slept_ms=0", "front run=4 at=idle2:end screen=off window=? page=screen_off\nREAL 9 2026-01-01T00:00:00 run_end n=4 mode=split-cpu valid=1 why=- slept_ms=0 covered=1")
    open(p, "w").write(t); a = collect.analyse(d); s = text(a)
    assert len(a["good"]) == 11 and [b[0] for b in a["bad"]] == [4] and "screen was off" in a["bad"][0][2] and "INCOMPLETE: split-cpu has 2 of 3" in s, (a["bad"], s)


def counter_skips_replug_and_sleep(new):
    d = new("replug"); p_csv = f"{d}/REAL-samples.csv"; L = open(p_csv).read().splitlines(); head, body = L[0], L[1:]
    pre, t0 = [], 875_000.0; uah = 3_500_000.0 - 2_500_000.0 * 120_000 / 3.6e6 + 1_000_000.0 * 5_000 / 3.6e6
    for _ in range(13):
        pre.append(f"REAL,{t0:.0f},{t0:.0f},0,-1000000,{uah // 1000 * 1000:.0f},4000,3,0,68,4000,34000,33000,50000,40000,40000,9000000")
        uah += -1_000_000.0 * 400 / 3.6e6; t0 += 400
    while t0 < 1_000_000.0:
        pre.append(f"REAL,{t0:.0f},{t0:.0f},0,2500000,{uah // 1000 * 1000:.0f},4200,2,1,70,4200,34000,33000,50000,40000,40000,9000000")
        uah += 2_500_000.0 * 400 / 3.6e6; t0 += 400
    open(p_csv, "w").write("\n".join([head] + pre + body) + "\n")
    p_ev = f"{d}/REAL-events.log"; ev = open(p_ev).read().splitlines()
    ev.insert(1, "REAL 1000000 2026-01-01T00:00:00 unplugged level=70 battery_mc=34000 charge_uah=3500000")
    open(p_ev, "w").write("\n".join(ev) + "\n")
    s = text(collect.analyse(d)); m = re.search(r"whole unplugged time:.*ratio ([\d.]+)", s)
    assert m and 0.97 <= float(m[1]) <= 1.03 and "WARNING" not in s, s
    # Also verify a mid-test plugged-in charging stretch between two unplugged stretches does not corrupt the ratio
    d2 = new("replug_mid"); p2 = f"{d2}/REAL-samples.csv"; L2 = open(p2).read().splitlines()
    mid = len(L2) // 2; c_mid = L2[mid].split(","); t_mid = float(c_mid[1]); u_mid = float(c_mid[5])
    # Insert 120 s plugged in (+83.3 mAh) and shift all later timestamps +120 s and charge_uah +83 mAh
    ins = [f"REAL,{t_mid + k * 400:.0f},{t_mid + k * 400:.0f},0,2500000,{(u_mid + 2_500_000.0 * k * 400 / 3.6e6) // 1000 * 1000:.0f},4200,2,1,70,4200,34000,33000,50000,40000,40000,9000000" for k in range(1, 300)]
    shift_u = 2_500_000.0 * 120_000 / 3.6e6
    tail = []
    for line in L2[mid + 1:]:
        cols = line.split(","); cols[1] = f"{float(cols[1]) + 120_000:.0f}"; cols[2] = f"{float(cols[2]) + 120_000:.0f}"
        cols[5] = f"{(float(cols[5]) + shift_u) // 1000 * 1000:.0f}"; tail.append(",".join(cols))
    open(p2, "w").write("\n".join(L2[:mid + 1] + ins + tail) + "\n")
    s2 = text(collect.analyse(d2)); m2 = re.search(r"whole unplugged time:.*ratio ([\d.]+)", s2)
    assert m2 and 0.97 <= float(m2[1]) <= 1.03 and "WARNING" not in s2, s2


def rehearsal_edges_last_run_and_not_tried(new):
    root = os.path.dirname(new("reh_base", kind="REHEARSAL"))
    def run_reh(tag, ev, sm):
        d = os.path.join(root, f"REHEARSAL-{tag}"); os.makedirs(d)
        open(f"{d}/REHEARSAL-events.log", "w").write("\n".join(ev) + "\n")
        open(f"{d}/REHEARSAL-samples.csv", "w").write("\n".join([collect.COLUMNS] + sm) + "\n")
        o = io.StringIO()
        with contextlib.redirect_stdout(o):
            ok = collect.rehearsal(collect.analyse(d))
        return ok, o.getvalue()
    row = lambda t: f"REHEARSAL,{t},{t},1,-500000,3500000,4000,3,0,70,4000,34000,33000,50000,40000,40000,9000000"
    base_ev = [
        "REHEARSAL 100000 2026-01-01T00:00:00 begin kind=REHEARSAL modes=split-cpu rounds=3",
        "REHEARSAL 110000 2026-01-01T00:00:10 unplugged level=70 battery_mc=34000 charge_uah=3500000",
        "REHEARSAL 111000 2026-01-01T00:00:11 press_the_power_button",
        "REHEARSAL 113000 2026-01-01T00:00:13 screen_lost slept_ms=0",
        "REHEARSAL 115000 2026-01-01T00:00:15 screen_back slept_ms=0",
        "REHEARSAL 120000 2026-01-01T00:00:20 run_start n=1 mode=split-cpu start_mc=34000 in_band=1 waited_s=0 level=70 plugged=0",
        "REHEARSAL 250000 2026-01-01T00:02:30 front run=1 at=reply:start screen=on window=com.android.htmlviewer page=ok",
    ]
    # (a) 228 s outage at window edge before power_returned -> must FAIL
    ok, s = run_reh("edge", base_ev + [
        "REHEARSAL 350000 2026-01-01T00:04:10 stop reason=power_returned battery_mc=34000 level=69 memavail_kb=9000000 plugged=1 status=2",
        "REHEARSAL 350200 2026-01-01T00:04:10 run_end n=1 mode=split-cpu valid=0 why=power_returned slept_ms=0 covered=0",
        "REHEARSAL 351000 2026-01-01T00:04:11 end good=0 wanted=3 reason=power_returned settings_restored=1",
    ], [row(110000 + k * 400) for k in range(25)])
    assert not ok and "FAILED no gap" in s, s
    # (b) Run 1 valid=1, Run 2 stuck 30 s after power_returned -> must FAIL
    ok, s = run_reh("stuck2", base_ev + [
        "REHEARSAL 320000 2026-01-01T00:03:40 run_end n=1 mode=split-cpu valid=1 why=- slept_ms=0 covered=0",
        "REHEARSAL 330000 2026-01-01T00:03:50 run_start n=2 mode=split-cpu start_mc=34000 in_band=1 waited_s=0 level=68 plugged=0",
        "REHEARSAL 350000 2026-01-01T00:04:10 stop reason=power_returned battery_mc=34000 level=68 memavail_kb=9000000 plugged=1 status=2",
        "REHEARSAL 380000 2026-01-01T00:04:40 run_end n=2 mode=split-cpu valid=0 why=model_program_stuck_after_power_returned slept_ms=0 covered=0",
        "REHEARSAL 381000 2026-01-01T00:04:41 end good=1 wanted=3 reason=model_program_stuck_after_power_returned settings_restored=1",
    ], [row(t) for t in range(110000, 350000, 400)])
    assert not ok and "FAILED the cable coming back" in s, s
    # (c) All runs finished without cable returning -> NOT TRIED + PASSED
    ok, s = run_reh("nottried", base_ev + [
        "REHEARSAL 320000 2026-01-01T00:03:40 run_end n=1 mode=split-cpu valid=1 why=- slept_ms=0 covered=0",
        "REHEARSAL 322000 2026-01-01T00:03:42 end good=1 wanted=1 reason=finished settings_restored=1",
    ], [row(t) for t in range(110000, 320400, 400)])
    assert ok and "NOT TRIED the cable coming back" in s and "REHEARSAL PASSED, cable-back step not tried" in s, s
    # (d) Normal rehearsal ending soon after power_returned -> PASSED
    ok, s = run_reh("ok", base_ev + [
        "REHEARSAL 350000 2026-01-01T00:04:10 stop reason=power_returned battery_mc=34000 level=69 memavail_kb=9000000 plugged=1 status=2",
        "REHEARSAL 350400 2026-01-01T00:04:10 run_end n=1 mode=split-cpu valid=0 why=power_returned slept_ms=0 covered=0",
        "REHEARSAL 351000 2026-01-01T00:04:11 end good=0 wanted=3 reason=power_returned settings_restored=1",
    ], [row(t) for t in range(110000, 350000, 400)])
    assert ok and "REHEARSAL PASSED" in s and "not tried" not in s, s


def _one_run(root, name, prompt_fn=None, load_fn=None, idle2_fn=None):
    d = os.path.join(root, name); os.makedirs(d); t, uah = 100_000.0, 3_500_000.0
    ev = [
        "REAL 100000 2026-01-01T00:00:00 begin kind=REAL modes=cpu rounds=1 phases=15,45,45,15,45,30",
        "REAL 100000 2026-01-01T00:00:00 order runs=cpu",
        "REAL 100000 2026-01-01T00:00:00 unplugged level=70 battery_mc=34000 charge_uah=3500000",
    ]
    sm = [collect.COLUMNS]
    def row(cur, run, w, dt=400, miss_cur=False):
        nonlocal uah
        ua = -w / 4.0 * 1e6; ua_s = "" if miss_cur else f"{ua:.0f}"
        sm.append(f"REAL,{cur:.0f},{cur:.0f},{run},{ua_s},{uah // 1000 * 1000:.0f},4000,3,0,70,4000,34000,33000,50000,40000,40000,9000000")
        uah += ua * dt / 3.6e6
    for _ in range(38): row(t, 0, 1.0); t += 400
    ev.append(f"REAL {t:.0f} 2026-01-01T00:00:15 run_start n=1 mode=cpu start_mc=34000 in_band=1 waited_s=0 level=70 plugged=0")
    L = []
    def phase(pname, dur_s, w, reps=0, tokens=0, fn=None):
        nonlocal t
        t0, t1 = t, t + dur_s * 1000; L.append(f"REAL E phase={pname} start={t0:.0f}")
        if fn: fn(row, t0, t1)
        else:
            cur = t0
            while cur < t1: row(cur, 1, w); cur += 400
        t = t1; L.append(f"REAL E phase={pname} end={t1:.0f} reps={reps} tokens={tokens}")
    phase("load", 5, 5.0, 1, 0, load_fn); phase("settle", 15, 1.0); phase("idle", 45, 1.0)
    phase("prompt", 45, 8.0, 10, 5000, prompt_fn); phase("gap", 15, 1.0); phase("reply", 45, 8.0, 4, 600)
    phase("gap2", 15, 1.0); phase("idle2", 30, 1.0, fn=idle2_fn); L.append("REAL E done mode=cpu prompt_tokens=500 reply_tokens=150")
    ev.append(f"REAL {t:.0f} 2026-01-01T00:04:00 run_end n=1 mode=cpu valid=1 why=- slept_ms=0 covered=0")
    ev.append(f"REAL {t:.0f} 2026-01-01T00:04:00 end good=1 wanted=1 reason=finished settings_restored=1")
    open(f"{d}/REAL-events.log", "w").write("\n".join(ev) + "\n")
    open(f"{d}/REAL-samples.csv", "w").write("\n".join(sm) + "\n")
    open(f"{d}/REAL-run-01-cpu.log", "w").write("\n".join(L) + "\n")
    return d


def trapezoid_handles_gaps_and_marks_load_gap(new):
    root = os.path.dirname(new("trap_base"))
    def prompt_uneven(row, t0, t1):
        cur = t0
        while cur < t1:
            first = (cur - t0) < 23_000; dt = 800 if first else 400
            row(cur, 1, 9.0 if first else 7.0, dt=dt); cur += dt
    def load_gapped(row, t0, t1):
        for off, w in ((0, 1.0), (400, 1.0), (800, 1.0), (3600, 9.0), (4000, 9.0), (4400, 9.0)):
            row(t0 + off, 1, w)
    a = collect.analyse(_one_run(root, "REAL-trap", prompt_fn=prompt_uneven, load_fn=load_gapped))
    assert len(a["good"]) == 1, a["bad"]; r = a["good"][0]
    near(r["p"]["prompt"]["w"], (20 * 9.0 + 21 * 7.0) / 41, 0.01, "trapezoid prompt W")
    near(r["p"]["prompt"]["net"], ((20 * 9.0 + 21 * 7.0) / 41 - 1.0) * 45 / 5000, 0.01, "trapezoid prompt net")
    assert any("missing in load" in m for m in r["marks"]), r["marks"]


def pull_sorts_by_full_date_and_time(new):
    pulled, orig = [], collect.subprocess.run
    class R:
        def __init__(self, stdout=""): self.stdout = stdout
    def fake_run(cmd, **k):
        if cmd[:2] == ["adb", "shell"]:
            return R("/data/local/tmp/gemma/npu-battery/logs/REHEARSAL-20261223-200000\n/data/local/tmp/gemma/npu-battery/logs/REAL-20261224-090000\n")
        pulled.append(cmd[-2]); return R()
    try:
        collect.subprocess.run = fake_run
        dest = os.path.join(os.path.dirname(new("pull_base")), "pulled")
        got = collect.pull(dest)
    finally:
        collect.subprocess.run = orig
    assert os.path.basename(got) == "REAL-20261224-090000" and pulled == ["/data/local/tmp/gemma/npu-battery/logs/REAL-20261224-090000"], (got, pulled)


def missing_readings_count_edges_and_slow_cadence(new):
    root = os.path.dirname(new("miss_base"))
    def prompt_590(row, t0, t1):
        cur = t0
        while cur < t1: row(cur, 1, 8.0, dt=590); cur += 590
    def idle2_edges(row, t0, t1):
        cur = t0
        while cur < t1:
            row(cur, 1, 1.0, miss_cur=(t0 + 3000 <= cur < t0 + 5800) or (t1 - 3800 < cur <= t1 - 1000)); cur += 400
    a = collect.analyse(_one_run(root, "REAL-miss", prompt_fn=prompt_590, idle2_fn=idle2_edges))
    assert len(a["good"]) == 1, a["bad"]; ms = " | ".join(a["good"][0]["marks"])
    assert "missing in prompt" in ms and "missing in idle2" in ms, ms


FAULTS = [
    odd_line_ends, one_no_answer_keeps_the_run, missing_current_is_not_zero, long_silence_drops_the_run,
    do_not_use_is_not_used, covered_page_is_marked, rehearsal_has_no_energy,
    screen_off_front_drops_the_run, counter_skips_replug_and_sleep, rehearsal_edges_last_run_and_not_tried,
    trapezoid_handles_gaps_and_marks_load_gap, pull_sorts_by_full_date_and_time, missing_readings_count_edges_and_slow_cadence,
]


def main():
    with tempfile.TemporaryDirectory() as t:
        def new(name, **k): return make(os.path.join(t, name), **k)
        bad = 0
        for f in FAULTS:
            try: f(new); print("pass ", f.__name__)
            except Exception as e: bad += 1; print("FAIL ", f.__name__, "\n     ", (type(e).__name__ + ": " + str(e)).replace("\n", "\n      ")[:300])
            except SystemExit as e: bad += 1; print("FAIL ", f.__name__, "\n     ", e)
        print(f"collect.py, reviewed faults: {len(FAULTS) - bad} of {len(FAULTS)} pass")
        if bad or "--faults" in sys.argv: sys.exit(bad > 0)
        a = collect.analyse(new("full")); full = text(a); print(full)
        assert len(a["good"]) == 12 and not a["bad"]
        for r in a["good"]:
            jp, sp, jr, sr = TRUE[r["mode"]]
            near(r["p"]["prompt"]["net"], jp, 0.02, "prompt net"); near(r["p"]["reply"]["net"], jr, 0.02, "reply net")
            near(r["p"]["prompt"]["gross"], jp + IDLE_W / sp, 0.02, "prompt gross"); near(r["p"]["reply"]["gross"], jr + IDLE_W / sr, 0.02, "reply gross")
            near(r["idle_w"], IDLE_W, 0.01, "idle"); near(r["p"]["load"]["w"] * r["p"]["load"]["s"], 25, 0.05, "load J"); near(r["bare_w"], 0.7, 0.05, "bare idle")
        assert all(len([r for r in a["good"] if r["mode"] == m]) == 3 for m in TRUE) and "one handover" in full and "WARNING" not in full and "Order of the runs: cpu, gpu" in full
        near(collect.st.median(q["count_ma"] / q["ma"] for r in a["good"] for k, q in r["p"].items() if k in ("prompt", "reply")), 1, 0.02, "counter ratio")
        for m, (jp, sp, jr, sr) in TRUE.items():  # the job table: cpu 500 x 0.05 + 150 x 0.60 = 115 J
            row = re.search(rf"^{m} +([\d.]+) +([\d.]+) +[\d.]+ +([\d.]+) +5\.0 ", full, re.M)
            near(float(row[1]), 500 * jp + 150 * jr, 0.01, "job net"); near(float(row[2]), 500 * (jp + 1 / sp) + 150 * (jr + 1 / sr), 0.01, "job gross")
        assert "whole unplugged time" in full and "INCOMPLETE" not in full  # 500 x 0.05 + 150 x 0.60 = 115 J

        d = new("nohead"); p = f"{d}/REAL-samples.csv"; L = open(p).read().split("\n", 1)[1]; open(p, "w").write(L)
        assert text(collect.analyse(d)) == full  # a missing header line changes nothing

        a = collect.analyse(new("cut", cut_run=5)); s = text(a); print("---- phone died in run 5\n" + s)
        assert len(a["good"]) == 4 and a["bad"] == [(5, "gpu", "run never ended (phone stopped?)")] and "NO END LINE" in s and "INCOMPLETE: split-cpu has 1 of 3" in s and "last line cut off" in s

        a = collect.analyse(new("charge", charge_run=6)); s = text(a); print("---- power came back in run 6\n" + s)
        assert len(a["good"]) == 5 and a["bad"] == [(6, "split-cpu", "power_returned")] and "INCOMPLETE: split-cpu has 1 of 3" in s

        # the phone called a run good, but the samples show power: the collector must still drop it
        d = new("lie"); p = f"{d}/REAL-samples.csv"; L = open(p).read().split("\n"); hit = next(i for i, l in enumerate(L) if l.split(",")[3:4] == ["2"]) + 300
        c = L[hit].split(","); c[8] = "1"; L[hit] = ",".join(c); open(p, "w").write("\n".join(L))
        a = collect.analyse(d); assert [b[0] for b in a["bad"]] == [2] and "power was connected" in a["bad"][0][2], a["bad"]

        a = collect.analyse(new("test", kind="TEST")); s = text(a); print("---- TEST folder\n" + s)
        assert "no energy numbers" in s and "J/tok" not in s and all("net" not in r["p"]["prompt"] for r in a["good"])
        d = new("renamed", kind="TEST"); q = os.path.join(t, "renamed", "REAL-x"); os.makedirs(q)  # TEST logs dressed up as REAL
        for f in os.listdir(d): open(os.path.join(q, f.replace("TEST", "REAL")), "w").write(open(os.path.join(d, f)).read())
        a = collect.analyse(q); assert not a["real"] and "J/tok" not in text(a)
        a = collect.analyse(new("leak", leak=12)); s = text(a); assert not a["good"] and len(a["bad"]) == 12 and s.count("something else was drawing power") == 12 and "0 good runs" in s
        # screen or heat drift of 10% an hour: the balanced order keeps the medians within 4% of each other's bias
        a = collect.analyse(new("drift", drift=0.10)); m = {k: collect.st.fmean(r["p"]["reply"]["net"] / TRUE[k][2] for r in a["good"] if r["mode"] == k) for k in TRUE}
        print("---- drift +10%/h, mean error per mode:", {k: f"{v:.3f}" for k, v in m.items()}); assert max(m.values()) - min(m.values()) < 0.02
        if len(sys.argv) > 1:
            like_phone(sys.argv[1], t)
    print("ALL PASSED")


main()
