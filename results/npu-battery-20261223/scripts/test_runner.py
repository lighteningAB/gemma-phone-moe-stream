#!/usr/bin/env python3
"""Runs the real battery-run.c and the real phone scripts on the Mac, against a pretend phone (host/shim.h), 20 times faster. About 1 minute.
test_runner.py [--old COMMIT] [case...]   --old takes battery-run.c, order.h and phone/ from that commit: shows what a fix changed."""
import os, re, shutil, signal, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); SPEED = 20
OWNER = {"system_screen_off_timeout": "30000", "system_screen_brightness": "29", "system_screen_brightness_mode": "1", "global_stay_on_while_plugged_in": "15"}
TOOLS = {
    "settings": 'f="$FAKE/db/$2_$3"; case $1 in get) cat "$f" 2>/dev/null || echo null ;; put) echo "$4" > "$f" ;; delete) rm -f "$f" ;; esac',
    "am": 'n=$(($(ls "$FAKE/pages" | wc -l) + 1)); cp "$NPB/page.html" "$FAKE/pages/$(printf %03d $n)"; echo com.android.htmlviewer/.HTMLViewerActivity > "$FAKE/focus"',
    "input": 'case "$2" in KEYCODE_WAKEUP) [ -f "$FAKE/dead_screen" ] || echo 2 > "$FAKE/screen"; echo wake >> "$FAKE/wakes" ;; esac',
    "wm": '[ -f "$FAKE/pin" ] || rm -f "$FAKE/locked"',
    "dumpsys": 'case $1 in power) [ "$(cat "$FAKE/screen")" = 2 ] && echo mWakefulness=Awake || echo mWakefulness=Asleep ;; window) echo "  mCurrentFocus=Window{1a2b u0 $(cat "$FAKE/focus")}"; [ -f "$FAKE/locked" ] && echo mIsShowing=true || echo mIsShowing=false ;; esac',
    "cmd": 'echo buzz >> "$FAKE/buzzes"', "top": "", "sleep": "/bin/sleep 0.05", "sync": ""}


def source(old, tmp):
    """a copy of the sources with only the paths of the phone swapped for the pretend ones"""
    s = os.path.join(tmp, "source"); os.makedirs(s + "/phone")
    names = ["src/battery-run.c", "src/order.h"] + (["phone/" + f for f in os.listdir(ROOT + "/phone")])
    for n in names:
        if old:
            r = subprocess.run(["git", "show", f"{old}:./{n}"], cwd=ROOT, capture_output=True, text=True)
            if r.returncode: continue
            t = r.stdout
        else: t = open(f"{ROOT}/{n}").read()
        open(os.path.join(s, n if n.startswith("phone") else os.path.basename(n)), "w").write(t)
    return s


class Phone:
    def __init__(self, src, tmp, name, speed=SPEED):
        self.speed = speed
        self.d = d = os.path.join(tmp, name); self.npb, self.old = d + "/npb", False
        for x in ("db", "pages", "bin", "npb/prompts", "thermal/thermal_zone0", "thermal/thermal_zone1"): os.makedirs(f"{d}/{x}")
        for k, v in OWNER.items(): self.put("db/" + k, v)
        for k, v in dict(ua=0, uah=3000000, status=2, plugged=1, level=80, screen=2, slept_ms=0, focus="com.android.htmlviewer/.HTMLViewerActivity", meminfo="MemAvailable: 12000000 kB").items(): self.put(k, v)
        self.put("thermal/thermal_zone0/type", "battery"); self.put("thermal/thermal_zone1/type", "vbat"); self.put("thermal/thermal_zone1/temp", 4000); self.temp(33000)
        for k, v in TOOLS.items():
            open(f"{d}/bin/{k}", "w").write(f"#!/bin/sh\n{v}\n"); os.chmod(f"{d}/bin/{k}", 0o755)
        c = open(src + "/battery-run.c").read()
        for a, b in (('#define BASE "/data/local/tmp/gemma/npu-battery"', f'#define BASE "{self.npb}"'), ('"/sys/class/thermal/', f'"{d}/thermal/'), ('"/proc/meminfo"', f'"{d}/meminfo"'), ("/system/bin/sh", "/bin/sh"), ('"/proc/self/exe"', f'"{self.npb}/battery-run"')):
            assert a in c, a
            c = c.replace(a, b)
        c = re.sub(r"\bchar p\[96\], t\[64\]", "char p[400], t[64]", c); c = re.sub(r"(zbat|zvbat|zskin|zg|zn|zc)\[96\]", r"\1[400]", c)   # room for the longer Mac paths
        open(d + "/b.c", "w").write(c)
        cc = ["cc", "-O1", "-w", f"-DSPEED={speed}", "-I" + HERE + "/host/include", "-I" + HERE + "/host", "-I" + src, "-include", HERE + "/host/shim.h"]
        subprocess.run(cc + ["-o", self.npb + "/battery-run", d + "/b.c"], check=True); subprocess.run(cc + ["-o", self.npb + "/split-gate", HERE + "/host/gate.c"], check=True)
        for f in os.listdir(src + "/phone"):
            t = open(f"{src}/phone/{f}").read().replace("/data/local/tmp/gemma/npu-battery", self.npb)
            t = t.replace('grep -q battery-run "/proc/$(cat pid)/cmdline"', 'ps -o command= -p "$(cat pid)" | grep -q battery-run')
            open(f"{self.npb}/{f}", "w").write(t)
        self.env = dict(os.environ, FAKE=d, NPB=self.npb, PATH=d + "/bin:" + os.environ["PATH"], FAKE_T0=str(time.clock_gettime(time.CLOCK_MONOTONIC)))
        for t in [self.npb + "/battery-run", self.npb + "/split-gate"] + [f"{d}/bin/{k}" for k in TOOLS]:  # the Mac checks a new program once; do that before time counts
            subprocess.run([t, "get", "x", "y"] if t.endswith("settings") else [t], env=dict(self.env, GGML_HEXAGON_NHMX="1"), capture_output=True)
        for x in os.listdir(d + "/pages"): os.remove(f"{d}/pages/{x}")
        self.put("screen", 2); self.put("focus", "com.android.htmlviewer/.HTMLViewerActivity")
        for x in ("buzzes", "wakes"): os.path.exists(f"{d}/{x}") and os.remove(f"{d}/{x}")
        self.put("buzzes", ""); self.env["FAKE_T0"] = str(time.clock_gettime(time.CLOCK_MONOTONIC))

    def put(self, f, v):
        t = f"{self.d}/{f}.w"; open(t, "w").write(f"{v}\n"); os.rename(t, f"{self.d}/{f}")
    def get(self, f): return open(f"{self.d}/{f}").read().strip()
    def temp(self, v): self.put("thermal/thermal_zone0/temp", v)
    def sh(self, line): return subprocess.run(["sh", "-c", f"cd {self.npb} && {line}"], env=self.env, capture_output=True, text=True, errors="replace")
    def start(self, line):
        r = self.sh(line); assert r.returncode == 0, r.stdout + r.stderr
        self.log = r.stdout.strip().split("\n")[-1]; self.kind = os.path.basename(self.log).split("-")[0]
    def events(self): return open(f"{self.log}/{self.kind}-events.log").read()
    def see(self, pat, limit=400, count=1):
        """waits for a line in the log, limit in pretend seconds"""
        for _ in range(int(limit / self.speed / 0.02)):
            m = re.findall(f"^.*{pat}.*$", self.events(), re.M)
            if len(m) >= count: return m[-1]
            time.sleep(0.02)
        raise AssertionError(f"not seen in {limit} s: {pat}\n" + "\n".join("      " + " ".join(l.split()[3:])[:150] for l in self.events().splitlines()[-7:]))
    def unplug(self): self.put("status", 3); self.put("ua", -500000); self.put("plugged", 0)
    def plug(self): self.put("plugged", 1); self.put("status", 2)
    def sleep(self, s, seen_first_by_watchdog=True):
        """the phone sleeps s seconds. The two programs wake in any order; here the watchdog is first by 1 s"""
        p = int(open(self.npb + "/pid").read()); os.kill(p, signal.SIGSTOP); self.put("slept_ms", float(self.get("slept_ms")) + s * 1000); time.sleep(1.0 / self.speed)
        if "watchdog supervisor_hung" not in self.events(): os.kill(p, signal.SIGCONT)
    def last_page(self): p = sorted(os.listdir(self.d + "/pages"))[-1]; return self.get("pages/" + p)
    def restored(self):
        for k, v in OWNER.items(): assert self.get("db/" + k) == v or k.endswith("brightness"), f"{k} is {self.get('db/' + k)}, not {v}"
    def real(self, modes="npu", rounds=1): self.start(f"./battery-run --modes {modes} --rounds {rounds}"); self.see("waiting_for_unplug", 600); self.unplug(); self.see("run_start n=1 ")
    def in_phase(self, name, n=1): # the model program has begun this phase
        for _ in range(6000):
            f = [x for x in os.listdir(self.log) if f"-run-{n:02d}-" in x]
            if f and f"phase={name} start" in open(f"{self.log}/{f[0]}", errors="replace").read(): return
            time.sleep(0.01)
        raise AssertionError("phase not reached: " + name)
    def end(self):
        subprocess.run(["pkill", "-9", "-f", self.npb], capture_output=True)


# ---- 1: a battery reading that fails
def one_bad_battery(p): p.real(); p.in_phase("prompt"); p.put("fail_dump", 1); time.sleep(.2); p.put("fail_prop", 1); p.see("end good=1 wanted=1 reason=finished"); p.restored()
def one_bad_temperature(p): p.real(); p.in_phase("prompt"); p.put("fail_temp", 1); p.see("end good=1 wanted=1 reason=finished"); p.restored()
def one_bad_while_waiting(p): p.real(rounds=2); p.see("run_end n=1 .*valid=1"); p.temp(36000); time.sleep(.3); p.put("fail_dump", 1); p.put("fail_temp", 1); time.sleep(.3); p.temp(34000); p.see("end good=2 wanted=2 reason=finished")
def three_bad_battery(p):
    p.real(); p.in_phase("prompt"); p.put("fail_dump", 3); p.see("run_end n=1 .*valid=0 why=battery_service_silent", 10); p.see("end good=0 .*reason=battery_service_silent settings_restored=1"); p.see('page "Stopped early"')
    assert "stopped answering" in p.last_page() and "cable was plugged in" not in p.last_page(), p.last_page(); p.restored()
def three_bad_temperature(p): p.real(); p.in_phase("prompt"); p.put("fail_temp", 3); p.see("run_end n=1 .*valid=0 why=battery_temperature_unreadable", 5); p.see('page "Stopped early"'); assert "temperature" in p.last_page(); p.restored()
def cable_back(p): p.real(); p.in_phase("prompt"); p.plug(); p.see("run_end n=1 .*valid=0 why=power_returned", 6); p.see('page "Stopped early"'); assert "cable was plugged in" in p.last_page(); p.restored()
def heat_while_program_hangs(p): # the runner is stuck; the watchdog must end the model program at 45 C, long before its own 60 s
    p.real(); p.in_phase("prompt"); os.kill(int(open(p.npb + "/pid").read()), signal.SIGSTOP); p.temp(45000); p.see("watchdog_heat_stop", 6); p.see("reason=watchdog settings_restored=1", 90); p.restored()

# ---- 2: the phone sleeps, the screen goes off
def sleep_90s_cooling(p):
    p.real(rounds=2); p.see("run_end n=1 .*valid=1"); p.temp(37000); time.sleep(.6); p.put("screen", 1); p.sleep(90)
    p.see("screen_back", 60); p.temp(34000); p.see("end good=2 wanted=2 reason=finished"); assert "watchdog " not in p.events(); p.restored()
def sleep_90s_in_run(p): p.real(); p.in_phase("reply"); p.sleep(90); p.see("run_end n=1 .*valid=0 why=phone_slept", 10); p.see("end good=1 wanted=1 reason=finished"); p.restored()
def button_before_unplug(p): p.start("./battery-run --modes npu --rounds 1"); p.see("waiting_for_unplug", 600); p.put("screen", 1); p.see("screen_back", 30); p.unplug(); p.see("run_start n=1 ")
def locked_with_pin(p):
    p.real(rounds=2); p.see("run_end n=1 .*valid=1"); p.temp(37000); p.put("pin", 1); p.put("locked", 1); p.put("screen", 1); time.sleep(2.5); assert "screen_back" not in p.events() and p.get("buzzes").count("buzz") > 5
    os.remove(p.d + "/locked"); p.see("screen_back", 60); p.temp(34000); p.see("end good=2 wanted=2 reason=finished")

# ---- 3: the model program ignores the kill
def stuck_program(p):
    p.real(); p.in_phase("prompt"); p.put("nokill", 1); p.temp(45000); p.see("stop reason=battery_45C", 5); t = float(p.see("stop reason=battery_45C").split()[1])
    e = p.see("model_program_stuck", 60); assert 28000 < float(e.split()[1]) - t < 34000, e
    p.see("end good=0 .*settings_restored=1", 20); p.see('page "Stopped early"'); assert "#ff6b5e" in p.last_page() and "stuck" in p.last_page(); p.restored()

# ---- 4: the final page
def stop_on_final_page(p):
    p.real(); p.see('page "Finished"', 600); time.sleep(.3); r = p.sh("sh restore.sh"); assert r.returncode == 0 and "nothing to restore" in r.stdout, r.stdout
    p.sh("sh stop.sh"); p.see("watchdog_exit", 40); assert p.sh("sh stop.sh").stdout.strip() == "no test is running"
def stop_on_watchdog_page(p): p.real(); os.kill(int(open(p.npb + "/pid").read()), signal.SIGKILL); p.see('page "Stopped early"', 60); time.sleep(.3); assert p.sh("sh restore.sh").returncode == 0; p.sh("sh stop.sh"); p.see("watchdog_exit", 40); p.restored()
def stop_in_run(p): p.real(); p.in_phase("prompt"); r = p.sh("sh stop.sh"); p.see("run_end n=1 .*why=stopped_by_command", 10); p.see('page "Stopped early"'); assert "settings are back" in r.stdout, r.stdout; p.restored()

# ---- 6: another window in front of the test page
def page_covered(p):
    p.real(); p.in_phase("prompt"); time.sleep(.2); p.put("focus", "com.example.alarm/.Ring"); e = p.see("run_end n=1 .*valid=1"); assert "covered=1" in e, e
    ev = p.events(); assert "at=idle:start" in ev and "at=idle:end+prompt:start screen=on window=com.android.htmlviewer" in ev and re.search("at=prompt:end\\S* screen=on window=com.example.alarm/.Ring page=covered", ev), ev
def page_not_covered(p): p.real(); assert "covered=0" in p.see("run_end n=1 .*valid=1"); assert p.events().count(" front ") == 7, p.events()

# ---- the rehearsal, from start to the collector
def rehearsal(p):
    p.start("sh start-rehearsal.sh"); assert p.kind == "REHEARSAL"; p.see("waiting_for_unplug", 600); p.unplug(); p.see("press_the_power_button", 60); time.sleep(.5); assert "Press the power button" in p.last_page(); p.put("screen", 1)
    p.see("screen_back", 30); p.see("run_start n=1 "); p.in_phase("reply"); p.plug(); p.see("end good=0 .*reason=power_returned settings_restored=1"); p.see('page "Stopped early"'); assert "#ff6b5e" in p.last_page() and "cable was plugged in" in p.last_page()
    p.restored(); time.sleep(.5); r = subprocess.run([sys.executable, HERE + "/collect.py", p.log], capture_output=True, text=True); print("---- rehearsal, what the collector says\n" + r.stdout); assert r.returncode == 0 and "REHEARSAL PASSED" in r.stdout and "J/tok" not in r.stdout and not re.search(r"\d W\b|joule|\d J\b", r.stdout), r.stdout + r.stderr


# ---- 7: idle-wake mode with the 4 new modes (cpu, npu, npu-lowclock, npu-idle) + token capture
def idle_wake_modes(p):
    p.start("./battery-run --idle-wake --modes cpu,npu,npu-lowclock,npu-idle --rounds 1"); p.see("waiting_for_unplug", 600); p.unplug()
    p.see("end good=4 wanted=4 reason=finished settings_restored=1", 600); p.restored()
    toks = sorted(f for f in os.listdir(p.log) if f.endswith(".tokens") and "-run-" in f)
    assert len(toks) == 4, toks
    for f in toks:
        line = open(f"{p.log}/{f}").read().strip()
        assert line == "REAL 101 202 303 404 505", (f, line)
    idle_collect = os.path.normpath(os.path.join(ROOT, "..", "npu-idle-20261224", "scripts", "collect.py"))
    if os.path.exists(idle_collect):
        r = subprocess.run([sys.executable, idle_collect, p.log], capture_output=True, text=True)
        assert r.returncode == 0 and "OVERALL: PASS" in r.stdout, r.stdout + r.stderr


rehearsal.speed = 5   # it checks for gaps in the readings: 20 times faster, a hiccup of the Mac of 0.1 s would count as 2 s
CASES = [one_bad_battery, one_bad_temperature, one_bad_while_waiting, three_bad_battery, three_bad_temperature, cable_back, heat_while_program_hangs, sleep_90s_cooling, sleep_90s_in_run, button_before_unplug, locked_with_pin,
         stuck_program, stop_on_final_page, stop_on_watchdog_page, stop_in_run, page_covered, page_not_covered, rehearsal, idle_wake_modes]


def main():
    a = sys.argv[1:]; old = a[a.index("--old") + 1] if "--old" in a else None; want = [x for x in a if x != "--old" and x != old]
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="npb") as tmp:
        src = source(old, tmp)
        def one(c):
            p = Phone(src, tmp, c.__name__, getattr(c, "speed", SPEED))
            try: c(p); return c.__name__, None
            except AssertionError as e: return c.__name__, str(e) or "assertion failed at line %d" % e.__traceback__.tb_next.tb_lineno
            except Exception as e: return c.__name__, repr(e)
            finally:
                p.end()
                if os.environ.get("KEEP") and hasattr(p, "log"): shutil.copytree(p.log, os.path.join(os.environ["KEEP"], c.__name__), dirs_exist_ok=True)   # look at the logs afterwards
        with ThreadPoolExecutor(len(CASES)) as ex: res = list(ex.map(one, [c for c in CASES if not want or c.__name__ in want]))
    for n, e in res: print(f"{'FAIL' if e else 'pass'}  {n}" + (f"\n    {e}" if e else ""))
    bad = sum(e is not None for _, e in res); print(f"battery-run ({old or 'now'}): {len(res) - bad} of {len(res)} cases pass"); sys.exit(bad > 0)


main()
