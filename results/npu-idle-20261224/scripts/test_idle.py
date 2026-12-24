#!/usr/bin/env python3
"""Host tests for results/npu-idle-20261224/scripts/collect.py (no phone required)."""
import contextlib, io, os, random, re, sys, tempfile
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import collect

V = 4.0
ORDER = "cpu npu npu-lowclock npu-idle npu npu-idle npu-lowclock cpu npu-idle cpu npu-lowclock npu".split()
BASE_TOKENS = [str(100 + i) for i in range(41)]


def make(root, kind="REAL", mode_cfg=None, extra_tokens_override=None, log_tokens_override=None):
    """Build a synthetic idle-wake run folder with known idle W, first_token_ms, reply_tps, and tokens."""
    cfg = {
        "cpu":          (0.63, 280.0, 11.7, BASE_TOKENS),
        "npu":          (1.00, 320.0, 15.7, BASE_TOKENS),
        "npu-lowclock": (0.85, 450.0,  9.0, BASE_TOKENS),
        "npu-idle":     (0.66, 350.0, 15.6, BASE_TOKENS),
    }
    if mode_cfg:
        cfg.update(mode_cfg)
    d = os.path.join(root, f"{kind}-20261224-120000")
    os.makedirs(d)
    rnd = random.Random(7)
    t, uah = 1_000_000.0, 3_500_000.0
    ev, sm = [], []
    say = lambda s: ev.append(f"{kind} {t:.0f} 2026-12-24T12:00:00 {s}")

    def power(sec, w, run, plugged=0):
        nonlocal t, uah
        end = t + sec * 1000
        while t < end:
            w_now = w + rnd.gauss(0, 0.01)
            ua = -w_now / V * 1e6
            sm.append(
                f"{kind},{t:.0f},{t:.0f},{run},{ua if not plugged else 500000:.0f},{uah // 1000 * 1000:.0f},"
                f"{V * 1000:.0f},{2 if plugged else 3},{plugged},70,4000,34000,33000,50000,40000,40000,9000000"
            )
            uah += ua * 400 / 3.6e6
            t += 400
        t = end

    say(f"begin kind={kind} protocol=idle-wake modes=cpu,npu,npu-lowclock,npu-idle rounds=3 phases=10,60 start_max_mc=35000 total_limit_s=1800 prompt=prompts/p40.txt reply=40")
    say("unplugged level=70 battery_mc=34000 charge_uah=3500000")
    say("order runs=" + ",".join(ORDER))
    for n, m in enumerate(ORDER, 1):
        idle_w, first_ms, tps, toks = cfg[m]
        power(12, 0.65, 0)
        say(f"run_start n={n} mode={m} start_mc=34000 in_band=1 waited_s=0 level={70 - n // 4} plugged=0")
        L = []

        def phase(name, sec, w, reps=0, tokens=0):
            L.append(f"{kind} E phase={name} start={t:.0f}")
            power(sec, w, n)
            L.append(f"{kind} E phase={name} end={t:.0f} reps={reps} tokens={tokens}")

        phase("load", 3, 3.0, 1, 0)
        phase("settle", 10, idle_w)
        phase("idle", 60, idle_w)
        phase("wake", 3, 4.0, 1, 40)
        L.append(f"{kind} E wake mode={m} prompt_tokens=40 reply_tokens=40 first_token_ms={first_ms:.1f} reply_ms={40 * 1000 / tps:.1f} reply_tps={tps:.2f} first_decode_ms={1000 / tps:.1f} ids_hash=0123456789abcdef")
        ltoks = log_tokens_override.get((n, m), toks) if log_tokens_override else toks
        ftoks = extra_tokens_override.get((n, m), toks) if extra_tokens_override else toks
        L.append(f"{kind} E reply_tokens " + " ".join(ltoks))
        L.append(f"{kind} text reply The tidal range is 4.2 m.")
        L.append(f"{kind} E done mode={m} prompt_tokens=40 reply_tokens=40")
        say(f"run_end n={n} mode={m} valid=1 why=- slept_ms=0 covered=0")
        open(f"{d}/{kind}-run-{n:02d}-{m}.log", "w").write("\n".join(L) + "\n")
        open(f"{d}/{kind}-run-{n:02d}-{m}.tokens", "w").write(f"{kind} " + " ".join(ftoks) + "\n")
    say("end good=12 wanted=12 reason=finished settings_restored=1")
    open(f"{d}/{kind}-events.log", "w").write("\n".join(ev) + "\n")
    open(f"{d}/{kind}-samples.csv", "w").write("\n".join([collect.base.COLUMNS] + sm) + "\n")
    return d


def render(a):
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        collect.report(a)
    return o.getvalue()


def main():
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Clean REAL pass
        a = collect.analyse(make(os.path.join(tmp, "ok")))
        s = render(a)
        assert a["real"] and len(a["good"]) == 12 and not a["bad"], (a["bad"], s)
        assert all(ok is True for _, ok, _ in a["checks"]), a["checks"]
        assert "OVERALL: PASS" in s and "identical" in s, s
        print("pass  real_pass_all_4_rules")

        # 2. Fail idle draw (> 0.10 W above cpu)
        a = collect.analyse(make(os.path.join(tmp, "bad_idle"), mode_cfg={"npu-idle": (0.80, 350.0, 15.6, BASE_TOKENS)}))
        s = render(a)
        chk = dict((k, ok) for k, ok, _ in a["checks"])
        assert chk["idle_within_0.10W_of_cpu"] is False and "OVERALL: FAIL" in s, s
        print("pass  fail_idle_draw_rule")

        # 3. Fail reply token identity
        diff_toks = BASE_TOKENS[:-1] + ["999"]
        a = collect.analyse(make(os.path.join(tmp, "bad_tok"), mode_cfg={"npu-idle": (0.66, 350.0, 15.6, diff_toks)}))
        s = render(a)
        chk = dict((k, ok) for k, ok, _ in a["checks"])
        assert chk["reply_tokens_identical"] is False and "DIFF" in s and "OVERALL: FAIL" in s, s
        print("pass  fail_reply_tokens_rule")

        # 4. Fail reply tok/s (> 3% slower than npu)
        a = collect.analyse(make(os.path.join(tmp, "bad_tps"), mode_cfg={"npu-idle": (0.66, 350.0, 14.5, BASE_TOKENS)}))
        chk = dict((k, ok) for k, ok, _ in a["checks"])
        assert chk["reply_tps_within_3pct"] is False, a["checks"]
        print("pass  fail_reply_tps_rule")

        # 5. Fail first token latency (> 100 ms later than npu)
        a = collect.analyse(make(os.path.join(tmp, "bad_first"), mode_cfg={"npu-idle": (0.66, 450.0, 15.6, BASE_TOKENS)}))
        chk = dict((k, ok) for k, ok, _ in a["checks"])
        assert chk["first_token_le_100ms"] is False, a["checks"]
        print("pass  fail_first_token_rule")

        # 6. Mismatch between .log and .tokens file drops that run
        a = collect.analyse(make(os.path.join(tmp, "tok_corrupt"), extra_tokens_override={(4, "npu-idle"): ["1", "2"]}))
        assert [b[0] for b in a["bad"]] == [4] and ".log and .tokens" in a["bad"][0][2], a["bad"]
        print("pass  log_vs_tokens_mismatch_dropped")

        # 7. TEST folder refuses power numbers
        a = collect.analyse(make(os.path.join(tmp, "test"), kind="TEST"))
        s = render(a)
        assert not a["real"] and "no power/energy numbers" in s and not re.search(r"\b\d+\.\d+\s+W\b", s), s
        print("pass  test_folder_no_power_numbers")

        # 8. Mixed TEST line in a .tokens file inside a REAL folder is refused
        d = make(os.path.join(tmp, "mixed"))
        p = os.path.join(d, "REAL-run-04-npu-idle.tokens")
        open(p, "w").write("TEST " + " ".join(BASE_TOKENS) + "\n")
        a = collect.analyse(d)
        s = render(a)
        assert not a["real"] and "mixed TEST/REHEARSAL/REAL" in s and "no power/energy numbers" in s, s
        print("pass  mixed_test_tokens_in_real_refused")

        # 9. Power connected during idle drops run
        d = make(os.path.join(tmp, "plugged"))
        p = os.path.join(d, "REAL-samples.csv")
        lines = open(p).read().splitlines()
        hit = next(i for i, l in enumerate(lines) if l.split(",")[3:4] == ["4"]) + 50
        cols = lines[hit].split(","); cols[8] = "1"; lines[hit] = ",".join(cols)
        open(p, "w").write("\n".join(lines) + "\n")
        a = collect.analyse(d)
        assert [b[0] for b in a["bad"]] == [4] and "power was connected" in a["bad"][0][2], a["bad"]
        print("pass  power_connected_drops_run")

    print("IDLE COLLECT TESTS PASSED")


if __name__ == "__main__":
    main()
