#!/usr/bin/env python3
"""Blind side-by-side rating of the interpreter outputs.

  python3 tools/demo-gap/judge.py prepare   # writes interpreter/blind.md (A/B shuffled per item) and interpreter/key/key.json
  ... the rater writes interpreter/ratings.json: {"i01": {"A": [adequacy, register], "B": [adequacy, register]}, ...}
  python3 tools/demo-gap/judge.py score     # joins ratings and key, writes interpreter/scores.jsonl, prints the comparison

adequacy 1-5: is the meaning preserved (numbers, names, idiom sense, no additions)?  register 1-5: is the tone that
was asked for respected (formal address / plain form / neutral)?  The rater in this run is a single language model
that did not see the key until all ratings were written. Outputs are cleaned as the app does (first non-empty line,
wrapping quotes and a "Translation:" label removed).
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from stats import paired_report  # noqa: E402

BASE = os.path.join(ROOT, "results/demo-gap")
D = f"{BASE}/interpreter"


def clean(raw):
    s = next((l.strip() for l in raw.splitlines() if l.strip()), "")
    s = re.sub(r"^(translation|traducción|traduction|übersetzung)\s*:\s*", "", s, flags=re.I)
    for o, c in (('"', '"'), ("“", "”"), ("「", "」"), ("«", "»"), ("'", "'")):
        if len(s) > 2 and s.startswith(o) and s.endswith(c):
            s = s[len(o):len(s) - len(c)].strip()
    return s


def load():
    items = [json.loads(l) for l in open(f"{BASE}/items/interpreter.jsonl")]
    raw = {m: {x["id"]: x["outs"][0] for x in map(json.loads, open(f"{BASE}/raw/{m}/interpreter.jsonl"))} for m in ("e4b", "26b")}
    return items, raw


def prepare():
    items, raw = load()
    os.makedirs(f"{D}/key", exist_ok=True)
    rng = random.Random(20261125)
    key, lines = {}, ["# Interpreter outputs, blinded\n",
                      "Two systems, shown as A and B in an order shuffled per item. Rate each: adequacy 1-5, register 1-5.\n"]
    for it in items:
        order = ["e4b", "26b"]
        rng.shuffle(order)
        key[it["id"]] = dict(A=order[0], B=order[1])
        a, b = (clean(raw[m][it["id"]]["content"]) for m in order)
        lines.append(f"## {it['id']}  {it['src']} -> {it['dst']}, tone: {it['tone']}  ({it['category']})\n")
        lines.append(f"Source: {it['input']}\n\nLook for: {it['needs']}\n\nA: {a}\n\nB: {b}\n" + ("\n(A and B are identical)\n" if a == b else ""))
    open(f"{D}/blind.md", "w").write("\n".join(lines))
    json.dump(key, open(f"{D}/key/key.json", "w"), indent=1)
    print(f"wrote {D}/blind.md ({len(items)} items); key in {D}/key/key.json")


def score():
    items, raw = load()
    key = json.load(open(f"{D}/key/key.json"))
    ratings = json.load(open(f"{D}/ratings.json"))
    rows = []
    for it in items:
        k, r = key[it["id"]], ratings[it["id"]]
        row = dict(id=it["id"], src=it["src"], dst=it["dst"], tone=it["tone"], category=it["category"], input=it["input"],
                   note=r.get("note", ""))
        for side in "AB":
            m = k[side]
            row[m] = dict(adequacy=r[side][0], register=r[side][1], score=(r[side][0] + r[side][1]) / 2,
                          output=clean(raw[m][it["id"]]["content"]))
        rows.append(row)
    with open(f"{D}/scores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = {}
    for name, key_ in (("adequacy", "adequacy"), ("register", "register"), ("mean of both", "score")):
        out[name] = paired_report([float(r["e4b"][key_]) for r in rows], [float(r["26b"][key_]) for r in rows])
    for direction, pred in (("from English", lambda r: r["src"] == "English"), ("into English", lambda r: r["dst"] == "English")):
        sel = [r for r in rows if pred(r)]
        out[f"adequacy, {direction}"] = paired_report([float(r["e4b"]["adequacy"]) for r in sel], [float(r["26b"]["adequacy"]) for r in sel])
    out["identical_outputs"] = sum(r["e4b"]["output"] == r["26b"]["output"] for r in rows)
    out["adequacy_below_4"] = {m: sum(r[m]["adequacy"] < 4 for r in rows) for m in ("e4b", "26b")}
    json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
    print("| measure | n | E4B | 26B | 26B - E4B [95 % CI] | 26B better / E4B better | p (sign-flip) |")
    print("|---|---|---|---|---|---|---|")
    for name, r in out.items():
        if isinstance(r, dict) and "diff" in r:
            print(f"| {name} | {r['n']} | {r['small']:.2f} | {r['big']:.2f} | {r['diff']:+.2f} [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                  f"{r['big_only']} / {r['small_only']} | {r['p']:.3g} |")
    print("identical outputs:", out["identical_outputs"], " adequacy below 4:", out["adequacy_below_4"])


if __name__ == "__main__":
    {"prepare": prepare, "score": score}[sys.argv[1]]()
