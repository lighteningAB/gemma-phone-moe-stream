#!/usr/bin/env python3
"""Part 1: the Gemma 4 E4B (dense 4B, QAT Q4_0) on the 290-item set of tools/quality/tasks.py.

  python3 tools/demo-gap/part1_e4b.py            # run (resumable), retry truncated replies, then print the report

Same items, prompts, grammar, token limits, greedy settings and scorers as the 26B run (functions imported from
tools/quality/tasks.py). The only differences: the model file, and no --moe-flash pool flags (the E4B is dense).
Replies go to results/demo-gap/part1/e4b/{mc,gsm,code}.jsonl; the 26B side is read from results/quality/tasks/k8/.
"""
import json, math, os, sys, tempfile, time, subprocess, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "quality"))
sys.path.insert(0, HERE)
import tasks as T  # noqa: E402
import run as R  # noqa: E402
from stats import paired_report, wilson  # noqa: E402

E4B = os.path.join(ROOT, "models/gemma-4-e4b-qat-q4_0/gemma-4-E4B_q4_0-it.gguf")
DATA = os.path.join(ROOT, "results/quality/tasks/data")
BIG = os.path.join(ROOT, "results/quality/tasks/k8")
OUT = os.path.join(ROOT, "results/demo-gap/part1/e4b")
BIG_NP = os.path.join(ROOT, "results/demo-gap/part1/26b")
RETRY = 1536
PREFILL = "<|channel>thought\n<channel|>"


def run_mc_noprefill(out):
    """The multiple-choice set again without the prefilled empty thinking channel (same question text, same grammar)."""
    items = [json.loads(l) for l in open(f"{DATA}/mc.jsonl")]
    path = f"{out}/mc_noprefill.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    with open(path, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            prompt = T.prompt_for("mc", it)
            assert prompt.endswith(PREFILL)
            r = T.complete(prompt[:-len(PREFILL)], 1, 'root ::= [ABCD]')
            got, ok = T.score_mc(it, r["content"])
            f.write(json.dumps(dict(id=it["id"], ok=ok, got=got, n=r["tokens_predicted"], truncated=False,
                                    tps=r["timings"]["predicted_per_second"], text=r["content"]), ensure_ascii=False) + "\n")
            f.flush()


def start(big=False):
    if R.other_llama():          # process-name match; tasks.other_llama() matches full command lines
        raise SystemExit(f"another llama process is running: {R.other_llama()}")
    out = BIG_NP if big else OUT
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(tempfile.gettempdir(), "demo-gap-server-part1.log"), "a")   # holds absolute paths: kept out of results/
    p = subprocess.Popen([T.SERVER, "-m", T.MODEL if big else E4B, "-c", "4096", "-np", "1", "-t", "6", "--host", "127.0.0.1",
                          "--port", str(T.PORT), "--no-webui"] + (T.POOL if big else []), stdout=log, stderr=log)
    for _ in range(300):
        if p.poll() is not None:
            raise SystemExit("server exited")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{T.PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except Exception:
            time.sleep(1)
    p.kill()
    raise SystemExit("server did not come up")


def run_pass(kind, npred, redo_truncated):
    items = [json.loads(l) for l in open(f"{DATA}/{kind}.jsonl")]
    path = f"{OUT}/{kind}.jsonl"
    old = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    if redo_truncated:
        old = [d for d in old if not (d["truncated"] and d["n"] < npred)]
        open(path, "w").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in old))
    done = {d["id"] for d in old}
    with open(path, "a") as f:
        for it in items:
            if it["id"] in done:
                continue
            r = T.complete(T.prompt_for(kind, it), npred, 'root ::= [ABCD]' if kind == "mc" else None)
            got, ok = T.SCORE[kind](it, r["content"])
            f.write(json.dumps(dict(id=it["id"], ok=ok, got=got, n=r["tokens_predicted"],
                                    truncated=bool(r.get("stopped_limit", r.get("stop_type") == "limit")),
                                    tps=r["timings"]["predicted_per_second"], text=r["content"]), ensure_ascii=False) + "\n")
            f.flush()


def load(d, kind, prefix=None):
    p = f"{d}/{kind}.jsonl"
    return {x["id"]: x for x in map(json.loads, open(p)) if prefix is None or x["id"].startswith(prefix)}


def report():
    """Each row: label, (E4B dir, file kind), (26B dir, file kind), id prefix. "native" = each model in the reply format it
    produces by itself: the 26B opens with an empty thought channel (prefilled, as in the published run), the E4B does not."""
    np26 = os.path.exists(f"{BIG_NP}/mc_noprefill.jsonl")
    rows = [("MC, prefilled thought channel for both (26B harness as is)", (OUT, "mc"), (BIG, "mc"), None),
            ("MC, native: E4B no prefill, 26B prefill", (OUT, "mc_noprefill"), (BIG, "mc"), None),
            ("  MMLU (native)", (OUT, "mc_noprefill"), (BIG, "mc"), "mmlu-"),
            ("  ARC-Challenge (native)", (OUT, "mc_noprefill"), (BIG, "mc"), "arc-")]
    if np26:
        rows.append(("MC, no prefill for both", (OUT, "mc_noprefill"), (BIG_NP, "mc_noprefill"), None))
    rows += [("GSM8K", (OUT, "gsm"), (BIG, "gsm"), None), ("HumanEval", (OUT, "code"), (BIG, "code"), None)]
    out, pooled_s, pooled_b = {}, {}, {}
    for name, (sd, sk), (bd, bk), prefix in rows:
        s, b = load(sd, sk, prefix), load(bd, bk, prefix)
        if name.startswith(("MC, native", "GSM", "Human")):
            pooled_s.update({f"{sk}:{i}": v for i, v in s.items()})
            pooled_b.update({f"{sk}:{i}": v for i, v in b.items()})
        ids = [i for i in b if i in s]
        out[name] = paired_report([float(s[i]["ok"]) for i in ids], [float(b[i]["ok"]) for i in ids], binary=True)
        out[name]["ci_small"] = list(wilson(sum(s[i]["ok"] for i in ids), len(ids)))
        out[name]["ci_big"] = list(wilson(sum(b[i]["ok"] for i in ids), len(ids)))
        out[name]["tokens_small"] = sum(s[i]["n"] for i in ids)
        out[name]["tokens_big"] = sum(b[i]["n"] for i in ids)
        out[name]["tps_small"] = sum(s[i]["tps"] for i in ids) / len(ids)
        out[name]["tps_big"] = sum(b[i]["tps"] for i in ids) / len(ids)
    ids = list(pooled_b)
    name = "all 290 (MC native + GSM8K + HumanEval)"
    out[name] = paired_report([float(pooled_s[i]["ok"]) for i in ids], [float(pooled_b[i]["ok"]) for i in ids], binary=True)
    out[name]["ci_small"] = list(wilson(sum(pooled_s[i]["ok"] for i in ids), len(ids)))
    out[name]["ci_big"] = list(wilson(sum(pooled_b[i]["ok"] for i in ids), len(ids)))
    json.dump(out, open(os.path.join(ROOT, "results/demo-gap/part1/summary.json"), "w"), indent=1)
    pc = lambda r, k, c: f"{r[k]*100:.1f} % [{r[c][0]*100:.1f}, {r[c][1]*100:.1f}]"  # noqa: E731
    print("| set | n | E4B [95 % Wilson] | 26B [95 % Wilson] | 26B - E4B, points [95 % paired bootstrap] | 26B only / E4B only right | McNemar p |")
    print("|---|---|---|---|---|---|---|")
    for name, r in out.items():
        print(f"| {name} | {r['n']} | {pc(r, 'small', 'ci_small')} | {pc(r, 'big', 'ci_big')} | {r['diff']*100:+.1f} "
              f"[{r['ci'][0]*100:+.1f}, {r['ci'][1]*100:+.1f}] | {r['big_only']} / {r['small_only']} | {r['p']:.3g} |")
    for k in ("GSM8K", "HumanEval"):
        r = out[k]
        print(f"{k}: generated tokens E4B {r['tokens_small']} / 26B {r['tokens_big']}; mean decode tok/s E4B {r['tps_small']:.1f} / 26B {r['tps_big']:.1f}")


def main():
    if "--mc-noprefill-26b" in sys.argv:      # 200 one-token answers from the 26B without the prefill
        srv = start(big=True)
        try:
            run_mc_noprefill(BIG_NP)
        finally:
            srv.terminate()
            srv.wait()
        return
    if "--report-only" not in sys.argv:
        srv = start()
        try:
            run_mc_noprefill(OUT)
            for kind in ("mc", "gsm", "code"):
                run_pass(kind, T.NPRED[kind], False)
                if kind != "mc":
                    run_pass(kind, RETRY, True)
                print(kind, "done", flush=True)
        finally:
            srv.terminate()
            srv.wait()
    report()


if __name__ == "__main__":
    main()
