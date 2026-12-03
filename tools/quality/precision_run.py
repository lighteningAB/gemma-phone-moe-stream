#!/usr/bin/env python3
"""Expert-precision experiment: quality and engine check for one GGUF variant (core Q4_0, routed experts requantized).

  python3 tools/quality/precision_run.py NAME GGUF [--steps ppl,self,engine]

One 26B process at a time: every step waits until no other llama binary and no other tools/quality driver is
running, and kills its own process again if another llama binary shows up right after its start.
  ppl     llama-perplexity -c 512 --chunks 16 on results/quality/wiki.test.raw (same command as run_all.py ppl), KL
          divergence and same-top-1 against the all-Q4_0 k=8 logits saved by run_all.py ($KLD_BASE)
  self    the same on results/quality/selftext.txt against $KLD_BASE with "-self" (run_all.py self)
  engine  greedy 96 tokens of bench/prompts/prose.txt, --no-repack: the GGUF fully in RAM (stock path) vs
          --moe-flash-mib 4096 --moe-flash-direct --moe-flash-io-threads 4; output must be byte-identical
Logs and summary.json go to results/precision/NAME/.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precision_gguf  # noqa: E402

BIN = os.path.join(ROOT, "build/quality-bin")
WIKI = os.path.join(ROOT, "results/quality/wiki.test.raw")
SELF = os.path.join(ROOT, "results/quality/selftext.txt")
KLD_BASE = os.environ.get("KLD_BASE", "/private/tmp/claude-501/quality-k8.kld")
POOL = ["--moe-flash-mib", "4096", "--moe-flash-direct", "--moe-flash-io-threads", "4"]
BINARIES = "llama-(server|completion|perplexity|cli|bench|imatrix)"
DRIVERS = "tools/quality/(tasks|ppl_big|run_all|speed)\\.py"


def others(own=None):
    out = []
    for pat in (BINARIES, DRIVERS):
        r = subprocess.run(["pgrep", "-f", pat], capture_output=True, text=True)
        for l in r.stdout.split():
            pid = int(l)
            if pid in (own, os.getpid(), r.args and 0):
                continue
            c = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
            if not c.strip() or c.startswith("pgrep") or "/adb " in c or c.startswith("adb "):
                continue
            out.append(f"{pid} {c[:80]!r}")
    return out


def run(cmd, log):
    """Run one 26B process exclusively; returns (stdout bytes, stderr text)."""
    while True:
        while others():
            time.sleep(20)
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        time.sleep(1.0)
        if others(p.pid):  # lost a race with another job: back off
            p.kill(); p.wait()
            time.sleep(15)
            continue
        t0 = time.time()
        out, err = p.communicate()
        err = err.decode("utf-8", "replace")
        open(log, "w").write("$ " + " ".join(cmd) + f"\n# exit {p.returncode}, {time.time()-t0:.0f}s\n--- stdout\n"
                             + out.decode("utf-8", "replace") + "\n--- stderr\n" + err)
        return p.returncode, out, err


def num(pat, text):
    m = re.search(pat, text)
    return float(m.group(1)) if m else None


def kl(model, text, base, log, chunks):
    cmd = [f"{BIN}/llama-perplexity", "-m", model, "-f", text, "-c", "512", "-t", "6", "--seed", "1"] + chunks + POOL \
        + ["--kl-divergence", "--kl-divergence-base", base]
    rc, out, err = run(cmd, log)
    t = out.decode("utf-8", "replace") + err
    return dict(rc=rc, ppl=num(r"Mean PPL\(Q\)\s*:\s*([\d.]+)", t), ppl_base=num(r"Mean PPL\(base\)\s*:\s*([\d.]+)", t),
                ppl_ratio=num(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)", t), kld=num(r"Mean\s+KLD:\s*([\d.]+)", t),
                kld_median=num(r"Median\s+KLD:\s*([\d.]+)", t), kld_99=num(r"99\.0%\s+KLD:\s*([\d.]+)", t),
                same_top1=num(r"Same top p:\s*([\d.]+)", t), same_top1_err=num(r"Same top p:\s*[\d.]+ ± ([\d.]+)", t))


def engine(model, d):
    common = [f"{BIN}/llama-completion", "-m", model, "-f", os.path.join(ROOT, "bench/prompts/prose.txt"), "-n", "96",
              "-c", "2048", "-t", "6", "--temp", "0", "--seed", "1", "-no-cnv", "--no-display-prompt", "--no-repack"]
    res = {}
    for name, extra in (("ram", []), ("flash", POOL)):
        rc, out, err = run(common + extra, f"{d}/engine-{name}.log")
        open(f"{d}/engine-{name}.txt", "wb").write(out)
        res[name] = dict(rc=rc, bytes=len(out), sha1=hashlib.sha1(out).hexdigest(),
                         metrics=dict(re.findall(r"metric: (\w+)=([\d.]+)", err)),
                         decode_tps=num(r"eval time =.*?([\d.]+) tokens per second", err.split("prompt eval time")[-1]))
    res["identical"] = res["ram"]["rc"] == 0 and res["flash"]["rc"] == 0 and res["ram"]["bytes"] > 0 \
        and res["ram"]["sha1"] == res["flash"]["sha1"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("gguf")
    ap.add_argument("--steps", default="ppl,self,engine")
    a = ap.parse_args()
    d = os.path.join(ROOT, "results/precision", a.name)
    os.makedirs(d, exist_ok=True)
    sj = f"{d}/summary.json"
    s = json.load(open(sj)) if os.path.exists(sj) else {}
    g = precision_gguf.summary(a.gguf)
    g.pop("expert_tensors_blk0")
    s["gguf"] = g
    for step in a.steps.split(","):
        t0 = time.time()
        if step == "ppl":
            s["ppl"] = kl(a.gguf, WIKI, KLD_BASE, f"{d}/ppl.log", ["--chunks", "16"])
        elif step == "self":
            s["self"] = kl(a.gguf, SELF, KLD_BASE.replace(".kld", "-self.kld"), f"{d}/self.log", [])
        elif step == "engine":
            s["engine"] = engine(a.gguf, d)
        json.dump(s, open(sj, "w"), indent=1)
        print(a.name, step, f"{time.time()-t0:.0f}s", json.dumps(s[step])[:400], flush=True)


if __name__ == "__main__":
    main()
