#!/usr/bin/env python3
"""Decode tok/s per k, interleaved (k=8,6,4,2 repeated R times) and gated on the Mac being quiet.
A run starts only when no process other than this one's children (e.g. the other agent's llama-*) uses
more than 100% CPU, waiting up to --wait seconds (then it runs anyway and is marked `noisy`).
Writes results/quality/speed2/k{K}-r{R}.log and speed2/summary.json. Same flags as the phone harness."""
import argparse, json, os, re, subprocess, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = f"{ROOT}/build/quality-bin/llama-completion"
MODEL = f"{ROOT}/models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf"
OUT = f"{ROOT}/results/quality/speed2"


def other_cpu():
    out = subprocess.run(["ps", "-A", "-o", "pid=,%cpu=,command="], capture_output=True, text=True).stdout
    tot = 0.0
    for l in out.splitlines():
        pid, cpu, cmd = l.split(None, 2)
        if int(pid) != os.getpid() and re.search(r"llama-|cmake|ninja|cc1|clang\+\+", cmd.split()[0]):
            tot += float(cpu)
    return tot


ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--wait", type=int, default=240)
a = ap.parse_args()
os.makedirs(OUT, exist_ok=True)
res = []
for r in range(a.reps):
    for k in (8, 6, 4, 2):
        t0 = time.time()
        while other_cpu() > 100 and time.time() - t0 < a.wait:
            time.sleep(5)
        busy = other_cpu()
        cmd = [BIN, "-m", MODEL, "-f", f"{ROOT}/bench/prompts/prose-turn.txt", "-n", "128", "-c", "2048", "-t", "6",
               "--temp", "0", "--seed", "1", "-no-cnv", "--no-display-prompt", "--moe-flash-policy", "lfu",
               "--moe-flash-mib", "4096", "--moe-flash-direct", "--moe-flash-io-threads", "4"]
        if k != 8:
            cmd += ["--override-kv", f"gemma4.expert_used_count=int:{k}"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        open(f"{OUT}/k{k}-r{r}.log", "w").write(p.stderr)
        m = re.search(r"\n.*?  eval time =.*?([\d.]+) tokens per second", p.stderr)
        hit = re.search(r"hit_rate_decode=([\d.]+)", p.stderr)
        res.append(dict(k=k, rep=r, tps=float(m[1]) if m else None, hit=float(hit[1]) if hit else None,
                        other_cpu_at_start=busy, noisy=busy > 100))
        print(res[-1], flush=True)
json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1)
