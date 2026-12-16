#!/usr/bin/env python3
"""Gate 10: the long set through llama-moe-session at the service defaults (plain GGUF, k 8), GPU route by the policy,
vs a CPU reference at k 8 plain (--hybrid-gpu off) run only on some items.

Rule for the CPU side (no full k 8 CPU reference exists): run the CPU at k 8 for every item where the k 8 session
answer is wrong, or where its scored answer differs from the k 6 session answer (results/quality-session, gate 8).
So the count "CPU right, session wrong" is complete; "session right, CPU wrong" is only known on the items run
(a lower bound). Items not run on the CPU are counted as right on the CPU (they are right on the GPU and agree with k 6).

  python3 tools/quality/session_k8_report.py cpu-ids     # comma list for phone_session.py run --off --ids
  python3 tools/quality/session_k8_report.py report      # results/quality-session-k8/report.md, summary.json
"""
import json, os, statistics as stt, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import phone_tasks as PT
import tasks as T
import tasks_report as TR

K6 = os.path.join(ROOT, "results/quality-session/long.jsonl")
K8 = os.path.join(ROOT, "results/quality-session-k8/long.jsonl")


def load(p, off):
    items = {it["fid"]: it for it in PT.load_items()}
    out = {}
    if os.path.exists(p):
        for d in map(json.loads, open(p)):
            if d["off"] == off:
                d["got"], d["ok"] = T.SCORE[d["kind"]](items[d["fid"]]["item"], d["text"])
                out[d["fid"]] = d
    return out


def cpu_ids():
    k6, k8 = load(K6, False), load(K8, False)
    return [f for f, d in k8.items() if not d["ok"] or (f in k6 and str(d["got"]) != str(k6[f]["got"]))]


def report():
    k6, g, c = load(K6, False), load(K8, False), load(K8, True)
    c4 = PT.results("cpu", "long")   # gate 4 CPU at k 6 prepacked
    ids = sorted(g)
    need = cpu_ids()
    missing = [f for f in need if f not in c]
    cpu_ok = {f: (c[f]["ok"] if f in c else True) for f in ids}   # not run -> counted right (see the rule)
    co = sum(cpu_ok[f] and not g[f]["ok"] for f in ids)
    so = sum(g[f]["ok"] and not cpu_ok[f] for f in ids)
    both = sum(cpu_ok[f] and g[f]["ok"] for f in ids)
    md = [f"### Long set at k 8 plain: {len(ids)} items, llama-moe-session defaults (GPU route by the policy)\n",
          f"CPU k 8 side run on {len(c)} items (rule: k 8 session answer wrong, or scored answer differs from the k 6 session run: {len(need)} items; missing {missing or 'none'}).\n",
          "| side | n | right |", "|---|---|---|",
          f"| k 8 session (GPU route) | {len(ids)} | {sum(g[f]['ok'] for f in ids)} |",
          f"| k 8 CPU (run items + rule) | {len(ids)} | {sum(cpu_ok.values())} |",
          f"| k 6 session (gate 8) | {sum(f in k6 for f in ids)} | {sum(k6[f]['ok'] for f in ids if f in k6)} |",
          f"| k 6 CPU (gate 4) | {sum(f in c4 for f in ids)} | {sum(c4[f]['ok'] for f in ids if f in c4)} |",
          f"\nk 8 session vs k 8 CPU: both right {both}, CPU only {co} (complete), session only {so} (lower bound), both wrong {len(ids) - both - co - so}, McNemar p {TR.mcnemar(co, so):.2f}.",
          f"Scored answer of k 8 session = k 6 session in {sum(f in k6 and str(g[f]['got']) == str(k6[f]['got']) for f in ids)} of {len(ids)}; reply text equal to k 6 session in {sum(f in k6 and g[f]['text'] == k6[f]['text'] for f in ids)}.",
          "\n| item | k 6 session | k 8 session | k 8 CPU | k 8 session = k 8 CPU text |", "|---|---|---|---|---|"]
    for f in need:
        md.append(f"| `{f}` | {k6[f]['got'] if f in k6 else '-'} ({'ok' if f in k6 and k6[f]['ok'] else 'wrong'}) | {g[f]['got']} ({'ok' if g[f]['ok'] else 'wrong'}) | "
                  + (f"{c[f]['got']} ({'ok' if c[f]['ok'] else 'wrong'}) | {g[f]['text'] == c[f]['text']} |" if f in c else "not run | - |"))
    R = {}
    for f in ids:
        R.setdefault((g[f]["route"], g[f]["why"], g[f]["ubatch"]), []).append(g[f])
    md += ["\n| route (why, ubatch) | items | heat stops | fell back | TTFT median s [min, max] | zone at chunk C [min, max] | engine heat max C | harness GPU zone max C |", "|---|---|---|---|---|---|---|---|"]
    for (rt, why, ub), L in sorted(R.items(), key=lambda x: -len(x[1])):
        tt = [d["ttft_ms"] / 1000 for d in L]
        z = [float(d["zone_at_chunk"]) for d in L if d["zone_at_chunk"]]
        hm = [float(d["heat_max_c"]) for d in L if d["heat_max_c"]]
        gz = [float(d["gpu_zone_max"]) for d in L if d["gpu_zone_max"]]
        md.append(f"| {rt} ({why}, {ub}) | {len(L)} | {sum(d['heat_stop'] == '1' for d in L)} | {sum(d['fell_back'] == '1' for d in L)} | "
                  f"{stt.median(tt):.2f} [{min(tt):.2f}, {max(tt):.2f}] | {min(z, default=0):.1f}, {max(z, default=0):.1f} | {max(hm, default='-')} | {max(gz, default='-')} |")
    stops = [f for f in ids if g[f]["heat_stop"] == "1"]
    md.append(f"\nHeat stops: {len(stops)} " + "; ".join(f"`{f}` ({g[f]['n_gpu']} GPU rows, engine max {g[f]['heat_max_c']})" for f in stops))
    if c:
        ct = [d["ttft_ms"] / 1000 for d in c.values()]
        md.append(f"CPU k 8 TTFT median {stt.median(ct):.2f} s [{min(ct):.2f}, {max(ct):.2f}] (n {len(ct)}); routes {sorted(set(d['why'] for d in c.values()))}.")
    S = dict(n=len(ids), session_right=sum(g[f]["ok"] for f in ids), cpu_right=sum(cpu_ok.values()), cpu_run=sorted(c), rule_ids=need,
             both=both, cpu_only=co, session_only_lower_bound=so, mcnemar_p=TR.mcnemar(co, so),
             routes={"/".join(map(str, k)): len(v) for k, v in R.items()}, stops=stops)
    os.makedirs(os.path.dirname(K8), exist_ok=True)
    json.dump(S, open(os.path.join(os.path.dirname(K8), "summary.json"), "w"), indent=1)
    open(os.path.join(os.path.dirname(K8), "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1:] == ["cpu-ids"]:
        print(",".join(cpu_ids()))
    else:
        report()
