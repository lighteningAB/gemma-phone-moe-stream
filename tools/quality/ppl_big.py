#!/usr/bin/env python3
"""Larger wikitext-2 perplexity slice for k = 8 / 6 / 4 (same method as run_all.py ppl, more text).

  python3 tools/quality/ppl_big.py [--ks 8,6,4] [--chunks 40]

llama-perplexity -c 512 --chunks N on results/quality/wiki.test.raw: N*512 tokens fed, N*256 scored (second half of
each chunk); default 40 chunks = 20,480 fed / 10,240 scored. k=8 saves logits to $KLD_BIG (about 5 GB at 40 chunks,
not committed); k<8 report KL divergence and same-top-1 against them. Logs: results/quality/ppl/big-k{K}.log.
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_all as R
import tasks as T

KLD = os.environ.get("KLD_BIG", "/private/tmp/claude-501/quality-k8-big.kld")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="8,6,4")
    ap.add_argument("--chunks", default="40")
    a = ap.parse_args()
    for k in map(int, a.ks.split(",")):
        log = f"{R.OUT}/ppl/big-k{k}.log"
        if os.path.exists(log) and ("Final estimate" in open(log).read() or "Same top" in open(log).read()):
            continue
        while T.other_llama():
            time.sleep(30)
        t0 = time.time()
        mode = ["--kl-divergence-base", KLD] if k == 8 else ["--kl-divergence", "--kl-divergence-base", KLD]
        R.sh([f"{R.BIN}/llama-perplexity", "-m", R.MODEL, "-f", R.WIKI, "-c", "512", "--chunks", a.chunks, "-t", "6",
              "--seed", "1"] + R.POOL + R.kv(k) + mode, log)
        print("ppl-big", k, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
