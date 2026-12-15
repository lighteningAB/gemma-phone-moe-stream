#!/usr/bin/env python3
"""Per-token decode times of hybrid-session phone runs against the background model G load (Gate 4c).
Needs a llama-moe-session from fb61e9f or later (hyb_tok_ms ... at=, metric hyb_clock0_ms, 'model G background load' line).
python3 bench/prod-tok.py DIR [DIR ...]
Per run: decode tok/s, median / p90 / max token ms, tokens > 150 ms, model G load start / end (s from main()),
and the token ms split into tokens sampled while the load ran vs after it ended."""
import glob, os, re, statistics as st, sys


def one(d):
    err = open(glob.glob(os.path.join(d, "raw", "*", "rep1", "stderr.txt"))[0], errors="replace").read()
    m = dict(re.findall(r"^metric: (\w+)=(\S+)", err, re.M))
    c0 = float(m.get("hyb_clock0_ms", "nan"))
    tok = [(int(c), float(ms), float(at) - c0) for c, ms, at in re.findall(r"^hyb_tok_ms: chunk=(\d+) i=\d+ ms=(\S+) at=(\S+)", err, re.M)]
    g = re.search(r"model G background load: start (\d+) ms, end (\d+) ms", err)
    gs, ge = (float(g.group(1)) - c0, float(g.group(2)) - c0) if g else (None, None)
    ms = [x for c, x, _ in tok if c == 0]
    q = sorted(ms)
    during = [x for c, x, at in tok if c == 0 and ge is not None and at <= ge]
    after = [x for c, x, at in tok if c == 0 and (ge is None or at > ge)]
    f = lambda v: f"{st.median(v):.0f} (n={len(v)})" if v else "-"
    return (f"| {os.path.basename(d)[-15:]} | {m.get('hyb_c0_decode_tps', '-')} | {m.get('hyb_c0_first_token_ms', m.get('hyb_ttft_ms', '-'))} | "
            f"{st.median(q):.0f} | {q[int(0.9 * (len(q) - 1))]:.0f} | {q[-1]:.0f} | {sum(x > 150 for x in q)} | "
            f"{'-' if gs is None else f'{gs/1000:.1f}-{ge/1000:.1f}'} | {tok[0][2]/1000:.1f} | {f(during)} | {f(after)} | {m.get('hyb_memavail_min_kb', '-')} |")


if __name__ == "__main__":
    print("| dir | c0 decode tok/s | c0 first token ms | median ms | p90 ms | max ms | tokens > 150 ms | model G load s (from main) | first decode step at s | median ms while load ran | median ms after load | MemAvail min kB |")
    print("|" + "---|" * 12)
    for d in sys.argv[1:]:
        try:
            print(one(d))
        except (IndexError, FileNotFoundError, ValueError) as e:
            print(f"| {os.path.basename(d)} | error {e} |")
