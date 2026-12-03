#!/usr/bin/env python3
"""Experts-per-token experiment driver. Runs everything sequentially (one 26B process at a time).

  run_all.py [--ks 8,6,4,2] [--steps ppl,gen,speed]

k is set with `--override-kv gemma4.expert_used_count=int:K` (K=8 is run with no override).
Binaries are private copies in build/quality-bin/. Outputs go to results/quality/.
  ppl:   llama-perplexity on wikitext-2 test, -c 512 --chunks 16 (8,192 tokens), KL vs the k=8 logits
  gen:   9 short prompts (3 prose, 3 code, 3 json) greedy 300 tokens, text + --moe-trace per k
  speed: prose-turn prompt, 128 tokens, 3 repeats, no trace, phone-harness flags
"""
import argparse, gzip, os, re, shutil, subprocess, sys, tempfile, json, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.path.join(ROOT, "build/quality-bin")
MODEL = os.path.join(ROOT, "models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf")
WIKI = os.environ.get("WIKI_TEST", os.path.join(ROOT, "results/quality/wiki.test.raw"))
OUT = os.path.join(ROOT, "results/quality")
POOL = ["--moe-flash-mib", "4096", "--moe-flash-direct", "--moe-flash-io-threads", "4"]
sys.path.insert(0, os.path.join(ROOT, "tools/trace"))
import collect  # noqa: E402

GEN = ["prose-sky", "prose-press", "prose-advice", "code-intervals", "code-lru", "code-rust",
       "json-people", "json-products", "json-schema"]
SANITY = ["prose-sky", "prose-press", "code-intervals", "code-lru", "json-people", "json-products"]


def kv(k):
    return [] if k == 8 else ["--override-kv", f"gemma4.expert_used_count=int:{k}"]


def sh(cmd, log):
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(log, "w").write("$ " + " ".join(cmd) + "\n--- stdout\n" + r.stdout + "\n--- stderr\n" + r.stderr)
    return r


KLD_BASE = os.environ.get("KLD_BASE", "/private/tmp/claude-501/quality-k8.kld")  # large; not committed


def ppl(k):
    """k=8 saves its logits; other k compute perplexity and KL divergence against them (same text)."""
    os.makedirs(f"{OUT}/ppl", exist_ok=True)
    log = f"{OUT}/ppl/k{k}.log"
    if os.path.exists(log) and ("Final estimate" in open(log).read() or "Same top" in open(log).read()):
        return
    mode = ["--kl-divergence-base", KLD_BASE] if k == 8 else ["--kl-divergence", "--kl-divergence-base", KLD_BASE]
    sh([f"{BIN}/llama-perplexity", "-m", MODEL, "-f", WIKI, "-c", "512", "--chunks", "16", "-t", "6",
        "--seed", "1"] + POOL + kv(k) + mode, log)


def self_ppl(k):
    """Same as ppl() on results/quality/selftext.txt (prompts + the k=8 model's own answers)."""
    log = f"{OUT}/ppl/self-k{k}.log"
    if os.path.exists(log) and ("Final estimate" in open(log).read() or "Same top" in open(log).read()):
        return
    base = KLD_BASE.replace(".kld", "-self.kld")
    mode = ["--kl-divergence-base", base] if k == 8 else ["--kl-divergence", "--kl-divergence-base", base]
    sh([f"{BIN}/llama-perplexity", "-m", MODEL, "-f", f"{OUT}/selftext.txt", "-c", "512", "-t", "6", "--seed", "1"]
       + POOL + kv(k) + mode, log)


def gen(k):
    d = f"{OUT}/gen/k{k}"
    os.makedirs(d, exist_ok=True)
    for name in GEN:
        if os.path.exists(f"{d}/{name}.trace.gz"):
            continue
        kind, n, turns = collect.PROMPTS[name]
        text = collect.render(turns)
        with tempfile.TemporaryDirectory() as td:
            pf, tf = f"{td}/p.txt", f"{td}/t.trace"
            open(pf, "w").write(text)
            r = sh([f"{BIN}/llama-completion", "-m", MODEL, "-f", pf, "-n", "300", "-c", "2048", "--temp", "0",
                    "--seed", "1", "-no-cnv", "--no-display-prompt", "-t", "6", "--moe-trace", tf] + POOL + kv(k),
                   f"{d}/{name}.log")
            open(f"{d}/{name}.txt", "w").write(r.stdout)
            with open(tf, "rb") as f, gzip.open(f"{d}/{name}.trace.gz", "wb", 6) as g:
                shutil.copyfileobj(f, g)
        print("gen", k, name, flush=True)


def speed(k):
    d = f"{OUT}/speed"
    os.makedirs(d, exist_ok=True)
    pf = os.path.join(ROOT, "bench/prompts/prose-turn.txt")
    for rep in range(3):
        log = f"{d}/k{k}-r{rep}.log"
        if os.path.exists(log):
            continue
        sh([f"{BIN}/llama-completion", "-m", MODEL, "-f", pf, "-n", "128", "-c", "2048", "-t", "6", "--temp", "0",
            "--seed", "1", "-no-cnv", "--no-display-prompt", "--moe-flash-policy", "lfu"] + POOL + kv(k), log)
        print("speed", k, rep, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="8,6,4,2")
    ap.add_argument("--steps", default="ppl,gen,speed")
    a = ap.parse_args()
    for step in a.steps.split(","):
        for k in map(int, a.ks.split(",")):
            t0 = time.time()
            {"ppl": ppl, "gen": gen, "speed": speed, "self": self_ppl}[step](k)
            print(step, k, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
