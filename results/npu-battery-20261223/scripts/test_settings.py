#!/usr/bin/env python3
"""Kills phone/settings.sh at every step (as a crash, a kill or a reboot would) and checks that the owner's values always come
back. Runs on the Mac against a pretend `settings` command. The real script runs unchanged."""
import atexit, os, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPT = os.path.join(HERE, "..", "phone", "settings.sh")
OWNER = {"system/screen_off_timeout": "30000", "system/screen_brightness": "29", "system/screen_brightness_mode": "1", "global/stay_on_while_plugged_in": "15"}
FAKE = """#!/bin/sh
# every call counts; at call number $KILL_AT everything in this process group dies, before or after the change
n=$(($(cat "$FAKE_DB/n") + 1)); echo $n > "$FAKE_DB/n"
[ "$n" = "$KILL_AT" ] && [ "$KILL_WHEN" = before ] && kill -9 0
f="$FAKE_DB/$2_$3"
case $1 in get) cat "$f" 2>/dev/null || echo null ;; put) printf '%s\\n' "$4" > "$f" ;; delete) rm -f "$f" ;; esac
[ "$n" = "$KILL_AT" ] && [ "$KILL_WHEN" = after ] && kill -9 0
exit 0
"""


BIN = tempfile.mkdtemp(); atexit.register(shutil.rmtree, BIN)   # one set for all cases: the Mac checks every new program once, which is slow
for name, text in (("settings", FAKE), ("input", "#!/bin/sh\n"), ("sleep", "#!/bin/sh\n"), ("sync", "#!/bin/sh\n")):
    p = os.path.join(BIN, name); open(p, "w").write(text); os.chmod(p, 0o755)


class Phone:
    def __init__(self, root, owner):
        self.dir, self.db = (os.path.join(root, x) for x in ("npb", "db"))
        for d in (self.dir, self.db): os.makedirs(d)
        shutil.copy(SCRIPT, self.dir)
        for k, v in owner.items():
            if v != "null": open(os.path.join(self.db, k.replace("/", "_")), "w").write(v + "\n")
        self.calls()

    def calls(self): open(os.path.join(self.db, "n"), "w").write("0")

    def run(self, *cmds, kill_at=0, when="before"):
        """the given settings.sh calls one after the other, in one process group"""
        self.calls()
        line = " && ".join(f"sh {self.dir}/settings.sh {c}" for c in cmds)
        env = dict(os.environ, PATH=BIN + ":" + os.environ["PATH"], FAKE_DB=self.db, NPB_DIR=self.dir, KILL_AT=str(kill_at), KILL_WHEN=when)
        r = subprocess.run(["sh", "-c", line], env=env, start_new_session=True, capture_output=True, text=True)
        return r.returncode, int(open(os.path.join(self.db, "n")).read()), r.stdout

    def now(self, keys):
        r = {}
        for k in keys:
            p = os.path.join(self.db, k.replace("/", "_")); r[k] = open(p).read().strip() if os.path.exists(p) else "null"
        return r


def case(owner, test, how, at=0, when="before"):
    with tempfile.TemporaryDirectory() as t:
        p, start = Phone(t, owner), ("save", "apply" + test)
        if how == "clean":
            assert p.run(*start)[0] == 0 and p.now(owner) != owner and p.run("restore")[0] == 0 and "nothing to restore" in p.run("restore")[2]
        elif how == "killed in restore":
            p.run(*start); p.run("restore", kill_at=at, when=when)
        else:
            assert p.run(*start, kill_at=at, when=when)[0] != 0
            if how == "second start": assert p.run(*start)[0] == 0                # must not take our own values for the owner's
            if how == "second start killed too": p.run(*start, kill_at=at, when=when)
        assert p.run("restore")[0] == 0 and p.now(owner) == owner, (how, at, when, p.now(owner))


def main():
    with tempfile.TemporaryDirectory() as t: steps = Phone(t, OWNER).run("save", "apply test")[1]
    jobs = []
    for owner in (OWNER, dict(OWNER, **{"global/stay_on_while_plugged_in": "null"})):      # null = never set by the owner
        for test in ("", " test"):
            n = steps - (test == ""); jobs.append((owner, test, "clean"))
            jobs += [(owner, test, how, at, when) for how in ("restore", "second start", "second start killed too") for at in range(1, n + 1) for when in ("before", "after")]
            jobs += [(owner, test, "killed in restore", at, when) for at in range(1, 9) for when in ("before", "after")]
    with ThreadPoolExecutor(6) as ex: list(ex.map(lambda j: case(*j), jobs))
    print(f"settings.sh: the owner's values came back in all {len(jobs)} cases (killed at each of {steps} steps, second start, killed while restoring)")


main()
