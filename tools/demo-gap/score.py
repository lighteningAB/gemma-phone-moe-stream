#!/usr/bin/env python3
"""Scores the raw replies of run.py for both models and compares them item by item.

  python3 tools/demo-gap/score.py            # writes results/demo-gap/scores/*, summary.json, examples.md; prints the table

Per family the primary score of an item is:
  agent        1 if the plan is right (see items_agent.py), else 0
  extract      fraction of the gold fields that are right (also reported: all fields right, type classification)
  digest       fraction of the 8 notifications given the gold tier, strict; a notification the model did not return is
               filed under "later", as the app does (also: lenient tier, recall on "now", dropped ids)
  share        1 if every gold fact is kept, no number is invented (and "shorter" is under 75 % of the source), else 0
  interpreter  scored by judge.py, not here
Two variants: "app" = the app's token limits; "lifted" = replies that hit the limit replaced by the re-run with a
larger limit (run.py --retry-truncated), when that file exists.
Paired statistics: stats.py (bootstrap CI over items; exact McNemar for 0/1 scores, sign-flip permutation otherwise).
"""
import itertools, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from stats import paired_report, wilson  # noqa: E402

BASE = os.path.join(ROOT, "results/demo-gap")
SMALL, BIG = "e4b", "26b"


def norm(s):
    return "".join(c for c in str(s).lower() if c.isalnum())


def has(text, groups):
    t = str(text).lower()
    return all(any(a.lower() in t for a in ([g] if isinstance(g, str) else g)) for g in groups)


def clock(s):
    m = re.match(r"^(\d{1,2})[:.](\d{2})$", str(s).strip())
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else str(s).strip()


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        return None


# ------------------------------------------------------------------ agent

TEXT_FIELDS = {"alarm": ["label"], "timer": ["label"], "event": ["title"], "sms": ["body"], "email": ["subject", "body"],
               "map": ["query"], "note": ["text"]}


def step_ok(gold, step, tool_only=False):
    if "alt" in gold:
        return any(step_ok(g, step, tool_only) for g in gold["alt"])
    if step.get("tool") != gold["tool"]:
        return False
    if tool_only:
        return True
    if "time" in gold and clock(step.get("time", "")) != gold["time"]:
        return False
    if "minutes" in gold and step.get("minutes") != gold["minutes"]:
        return False
    if "date" in gold and str(step.get("date", "")).strip() != gold["date"]:
        return False
    if "to" in gold and norm(gold["to"]) not in norm(step.get("to", "")):
        return False
    text = " ".join(str(step.get(f, "")) for f in TEXT_FIELDS[gold["tool"]])
    if gold["tool"] == "event":
        place = str(step.get("place", ""))
        if "place" in gold:
            if not has(place, gold["place"]):
                return False
        elif place.strip():
            return False
        text += " " + place      # a title keyword may sit in the place and the other way round is not accepted
    if not has(text, gold.get("has", [])):
        return False
    if any(w.lower() in text.lower() for w in gold.get("forbid", [])):
        return False
    return True


def match_steps(gold, steps, tool_only=False):
    if len(gold) != len(steps):
        return False
    return any(all(step_ok(g, s, tool_only) for g, s in zip(gold, perm)) for perm in itertools.permutations(steps))


def score_agent(it, outs):
    o = parse_json(outs[0]["content"])
    steps = o.get("steps") if isinstance(o, dict) else None
    if not isinstance(steps, list):
        return dict(score=0.0, why="not complete JSON", tools_ok=False)
    steps = [s for s in steps if isinstance(s, dict)]
    gold = it["gold"]
    if gold == "NOTOOL":
        ok = len(steps) == 1 and steps[0].get("tool") in ("note", "map")
        return dict(score=float(ok), tools_ok=ok, why="" if ok else "invented " + ",".join(str(s.get("tool")) for s in steps))
    ok, tools_ok = match_steps(gold, steps), match_steps(gold, steps, tool_only=True)
    why = "" if ok else ("wrong tools or step count" if not tools_ok else "wrong field value")
    return dict(score=float(ok), tools_ok=tools_ok, why=why)


# ------------------------------------------------------------------ extract

def field_ok(rule, o, key):
    kind = rule[0]
    if key == "n_ingredients":
        return len(o.get("ingredients") or []) == rule[1]
    if kind == "items":
        items = [str(i.get("item", "")).lower() for i in o.get("ingredients") or [] if isinstance(i, dict)]
        return all(any(any(a.lower() in x for a in ([g] if isinstance(g, str) else g)) for x in items) for g in rule[1])
    if kind == "amounts":
        ings = [i for i in o.get("ingredients") or [] if isinstance(i, dict)]
        for kws, amount in rule[1].items():
            if not any(any(k in str(i.get("item", "")).lower() for k in kws.split("|")) and amount in str(i.get("amount", ""))
                       for i in ings):
                return False
        return True
    if kind == "prices":
        got = sorted(round(float(i.get("price", 0)), 2) for i in o.get("items") or [] if isinstance(i, dict) and float(i.get("price", 0)) >= 0)
        return got == sorted(round(float(x), 2) for x in rule[1])
    v = o.get(key, "")
    if kind == "empty":
        return v == 0 or str(v).strip() == ""
    if kind == "eq":
        return norm(v) == norm(rule[1])
    if kind == "any":
        return norm(v) in [norm(x) for x in rule[1]]
    if kind == "in":
        return any(norm(x) in norm(v) for x in rule[1])
    if kind == "has":
        return has(v, rule[1])
    if kind == "date":
        return str(v).strip() == rule[1]
    if kind == "time":
        return clock(v) == rule[1]
    if kind == "num":
        try:
            return abs(float(v) - float(rule[1])) < 0.005
        except (TypeError, ValueError):
            return False
    if kind == "digits":
        d = "".join(c for c in str(v) if c.isdigit())
        return d in ["".join(c for c in x if c.isdigit()) for x in rule[1]]
    raise ValueError(kind)


def score_extract(it, outs):
    cls_ok = outs[0]["content"].strip().lower() == it["type"]
    o = parse_json(outs[1]["content"])
    gold = it["gold"]
    if not isinstance(o, dict):
        return dict(score=0.0, all_ok=False, cls_ok=cls_ok, wrong=list(gold), why="not complete JSON")
    wrong = [k for k, rule in gold.items() if not field_ok(rule, o, k)]
    return dict(score=1 - len(wrong) / len(gold), all_ok=not wrong, cls_ok=cls_ok, wrong=wrong, n_fields=len(gold),
                why=("wrong: " + ", ".join(f"{k}={json.dumps(o.get('ingredients' if k in ('n_ingredients', 'amounts') else k), ensure_ascii=False)[:90]}"
                                           for k in wrong)) if wrong else "")


# ------------------------------------------------------------------ digest

def digest_tiers(text, n=8):
    """ids -> tier as the app reads them: ids outside 1..n ignored, first use of an id wins. Returns (tiers, complete)."""
    o = parse_json(text)
    objs = o.get("items") if isinstance(o, dict) else None
    complete = isinstance(objs, list)
    if not complete:                     # cut at max_tokens: keep the objects that closed, like scanItems()
        objs = [x for x in (parse_json(m) for m in re.findall(r"\{[^{}]*\}", text)) if isinstance(x, dict)]
    tiers = {}
    for x in objs:
        for i in x.get("ids") or []:
            if isinstance(i, int) and 1 <= i <= n and i not in tiers:
                tiers[i] = x.get("tier")
    return tiers, complete


def score_digest(it, outs):
    gold, alt = it["gold"]["tiers"], it["gold"]["alt"]
    tiers, complete = digest_tiers(outs[0]["content"], len(gold))
    got = [tiers.get(i + 1) for i in range(len(gold))]
    eff = [g or "later" for g in got]                       # the app files unreturned notifications under "later"
    strict = sum(e == g for e, g in zip(eff, gold))
    lenient = sum(e == g or e == a for e, g, a in zip(eff, gold, alt))
    now_gold = [i for i, g in enumerate(gold) if g == "now"]
    return dict(score=strict / len(gold), lenient=lenient / len(gold), strict_n=strict, lenient_n=lenient, n=len(gold),
                per=[e == g for e, g in zip(eff, gold)],
                now_gold=len(now_gold), now_hit=sum(eff[i] == "now" for i in now_gold),
                false_now=sum(e == "now" and g == "later" and a != "now" for e, g, a in zip(eff, gold, alt)),
                later_gold=sum(g == "later" and a != "now" for g, a in zip(gold, alt)),
                dropped=sum(g is None for g in got), complete=complete, got=got,
                why="" if strict == len(gold) else "got " + " ".join(f"{i + 1}:{(g or 'DROPPED')}" + ("" if e == gd else f"(gold {gd})")
                                                                      for i, (g, e, gd) in enumerate(zip(got, eff, gold))))


# ------------------------------------------------------------------ share

WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12, "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "half": 30, "noon": 12,
           "midnight": 0, "fifteen": 15, "twenty": 20, "thirty": 30}
STOP_CAPS = {"I", "I'm", "I'll", "I've", "I'd", "Hi", "Hello", "Dear", "Thanks", "Thank", "Best", "Regards", "Kind", "Sincerely",
             "Please", "Mr", "Mrs", "Ms", "Dr", "OK"}


def allowed_numbers(src):
    s = set(re.findall(r"\d+", src))
    s |= {m.replace(",", "") for m in re.findall(r"\d{1,3}(?:,\d{3})+", src)}
    s |= {str(v) for w, v in WORDNUM.items() if re.search(rf"\b{w}\b", src.lower())}
    s |= {str(int(x) + 12) for x in list(s) if x.isdigit() and int(x) <= 12}         # 2pm -> 14:00
    s |= {f"{int(x):02d}" for x in list(s) if x.isdigit() and int(x) < 10}
    return s | {"00", "0"}


def invented_numbers(out, src):
    ok = allowed_numbers(src)
    bad = []
    for m in re.findall(r"\d[\d,]*", re.sub(r"\[[^\]]*\]", " ", out)):
        m = m.rstrip(",")
        parts = [p for p in m.split(",") if p]
        if m.replace(",", "") in ok or all(p in ok or p.lstrip("0") in ok for p in parts):
            continue
        bad.append(m)
    return bad


def invented_names(out, src):
    words = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z'’-]*", src)}
    bad = []
    for sent in re.split(r"(?<=[.!?:\n])\s+|\n", re.sub(r"\[[^\]]*\]", " ", out)):
        toks = re.findall(r"[A-Za-z][A-Za-z'’-]*", sent)
        for t in toks[1:]:
            if t[0].isupper() and t.lower() not in words and t not in STOP_CAPS and t.rstrip("'s").lower() not in words:
                bad.append(t)
    return bad


def fact_in(alts, out):
    """Any accepted spelling, case-insensitive; ordinals ignored ("7th" = "7"); "7 Dec" also matches "December 7"."""
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", out.lower())
    for a in alts:
        a = a.lower()
        if a in t:
            return True
        m = re.match(r"^(\d{1,2}) ([a-z]{3,})$", a)
        if m and re.search(rf"\b{m.group(2)}[a-z]*\.? {m.group(1)}\b", t):
            return True
    return False


def score_share(it, outs):
    out, src = outs[0]["content"].strip(), it["input"]
    nums, names = invented_numbers(out, src), invented_names(out, src)
    placeholders = re.findall(r"\[[^\]\n]{1,40}\]", out)
    r = dict(invented_numbers=nums, invented_names=names, placeholders=len(placeholders), cut=outs[0]["finish"] == "length")
    if it["action"] == "reply":
        r.update(score=float(not nums), why=("invented " + ", ".join(nums)) if nums else "")
        return r
    facts = it["gold"]["facts"]
    missing = [f[0] for f in facts if not fact_in(f, out)]
    r.update(fact_frac=1 - len(missing) / len(facts), missing=missing, ratio=len(out) / len(src))
    ok = not missing and not nums
    why = []
    if missing:
        why.append("missing " + ", ".join(missing))
    if nums:
        why.append("invented " + ", ".join(nums))
    if it["action"] == "summarise":
        r["sentences"] = len([s for s in re.split(r"(?<=[.!?])\s+", out) if s.strip()])
    if it.get("tone") == "shorter" and r["ratio"] >= 0.75:
        ok = False
        why.append(f"not shorter ({r['ratio']:.2f} of the source)")
    r.update(score=float(ok), why="; ".join(why))
    return r


SCORERS = {"agent": score_agent, "extract": score_extract, "digest": score_digest, "share": score_share}
BINARY = {"agent": True, "extract": False, "digest": False, "share": True}


# ------------------------------------------------------------------ driver

def load_raw(model, fam, lifted):
    d = {x["id"]: x["outs"] for x in map(json.loads, open(f"{BASE}/raw/{model}/{fam}.jsonl"))}
    p = f"{BASE}/raw/{model}/{fam}.retry.jsonl"
    if lifted and os.path.exists(p):
        d.update({x["id"]: x["outs"] for x in map(json.loads, open(p))})
    return d


def speed(model, fam):
    outs = [o for x in map(json.loads, open(f"{BASE}/raw/{model}/{fam}.jsonl")) for o in x["outs"]]
    return dict(gen_tokens=sum(o["gen_tokens"] for o in outs), prompt_tokens=sum(o["prompt_tokens"] for o in outs),
                wall_s=sum(o["wall_s"] for o in outs), gen_s=sum(o["gen_ms"] or 0 for o in outs) / 1000,
                prompt_s=sum(o["prompt_ms"] or 0 for o in outs) / 1000, cut=sum(o["finish"] == "length" for o in outs), calls=len(outs))


def sub(rows, pred, key="score", binary=False):
    rows = [r for r in rows if pred(r)]
    if not rows:
        return None
    return paired_report([float(r[SMALL][key]) for r in rows], [float(r[BIG][key]) for r in rows], binary=binary)


def main():
    os.makedirs(f"{BASE}/scores", exist_ok=True)
    summary = {}
    for fam, scorer in SCORERS.items():
        if not all(os.path.exists(f"{BASE}/raw/{m}/{fam}.jsonl") for m in (SMALL, BIG)):
            continue
        items = [json.loads(l) for l in open(f"{BASE}/items/{fam}.jsonl")]
        S = summary[fam] = {}
        for variant in ("app", "lifted"):
            raw = {m: load_raw(m, fam, variant == "lifted") for m in (SMALL, BIG)}
            rows = []
            for it in items:
                if it["id"] not in raw[SMALL] or it["id"] not in raw[BIG]:
                    continue
                row = dict(id=it["id"], category=it["category"], type=it.get("type"), action=it.get("action"), input=it["input"])
                for m in (SMALL, BIG):
                    row[m] = scorer(it, raw[m][it["id"]])
                    row[m]["output"] = raw[m][it["id"]][-1]["content"]
                    row[m]["finish"] = [o["finish"] for o in raw[m][it["id"]]]
                rows.append(row)
            if len(rows) < len(items):
                print(f"{fam}: only {len(rows)} of {len(items)} items have replies from both models, skipped", file=sys.stderr)
                summary.pop(fam, None)
                break
            with open(f"{BASE}/scores/{fam}.{variant}.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            V = S[variant] = dict(main=paired_report([r[SMALL]["score"] for r in rows], [r[BIG]["score"] for r in rows], BINARY[fam]))
            cats = sorted({r["category"] for r in rows}) if fam != "extract" else sorted({r["type"] for r in rows})
            V["by_category"] = {c: sub(rows, (lambda r, c=c: (r["type"] if fam == "extract" else r["category"]) == c), binary=BINARY[fam])
                                for c in cats}
            if fam == "agent":
                V["without_notool"] = sub(rows, lambda r: r["category"] != "notool", binary=True)
                V["tools_ok"] = sub(rows, lambda r: True, "tools_ok", True)
            if fam == "extract":
                V["all_fields_right"] = sub(rows, lambda r: True, "all_ok", True)
                V["classification"] = sub(rows, lambda r: True, "cls_ok", True)
                for m in (SMALL, BIG):
                    V[f"fields_{m}"] = [sum(r[m].get("n_fields", len(items[0]["gold"])) - len(r[m]["wrong"]) for r in rows if "n_fields" in r[m]),
                                        sum(len(it["gold"]) for it in items)]
            if fam == "digest":
                V["lenient"] = sub(rows, lambda r: True, "lenient")
                for m in (SMALL, BIG):
                    tot = lambda k: sum(r[m][k] for r in rows)  # noqa: E731
                    V[f"counts_{m}"] = dict(notifications=tot("n"), strict=tot("strict_n"), lenient=tot("lenient_n"),
                                            now_gold=tot("now_gold"), now_hit=tot("now_hit"), false_now=tot("false_now"),
                                            later_gold=tot("later_gold"), dropped=tot("dropped"),
                                            incomplete_json=sum(not r[m]["complete"] for r in rows))
                # recall on "now" and dropped ids, paired by batch
                V["now_recall"] = paired_report([r[SMALL]["now_hit"] / r[SMALL]["now_gold"] for r in rows],
                                                [r[BIG]["now_hit"] / r[BIG]["now_gold"] for r in rows])
                V["dropped_per_batch"] = paired_report([float(r[SMALL]["dropped"]) for r in rows], [float(r[BIG]["dropped"]) for r in rows])
                flat_s = [float(x) for r in rows for x in r[SMALL]["per"]]
                flat_b = [float(x) for r in rows for x in r[BIG]["per"]]
                V["per_notification_mcnemar"] = paired_report(flat_s, flat_b, binary=True)
            if fam == "share":
                for a in ("summarise", "rewrite", "reply"):
                    V[a] = sub(rows, lambda r, a=a: r["action"] == a, binary=True)
                for m in (SMALL, BIG):
                    V[f"counts_{m}"] = dict(
                        invented_numbers=sum(len(r[m]["invented_numbers"]) for r in rows),
                        invented_names=sum(len(r[m]["invented_names"]) for r in rows),
                        reply_placeholders=sum(r[m]["placeholders"] for r in rows if r["action"] == "reply"),
                        reply_invented_numbers=sum(len(r[m]["invented_numbers"]) for r in rows if r["action"] == "reply"),
                        fact_frac=sum(r[m]["fact_frac"] for r in rows if "fact_frac" in r[m]) / max(1, sum("fact_frac" in r[m] for r in rows)),
                        cut=sum(r[m]["cut"] for r in rows))
        if fam in summary:
            S["speed"] = {m: speed(m, fam) for m in (SMALL, BIG)}
    if os.path.exists(f"{BASE}/raw/{SMALL}/interpreter.jsonl") and os.path.exists(f"{BASE}/raw/{BIG}/interpreter.jsonl"):
        summary.setdefault("interpreter", {})["speed"] = {m: speed(m, "interpreter") for m in (SMALL, BIG)}
    json.dump(summary, open(f"{BASE}/summary.json", "w"), indent=1, ensure_ascii=False)

    print("| family | variant | n | E4B | 26B | 26B - E4B [95 % CI] | 26B only / E4B only better | p | test |")
    print("|---|---|---|---|---|---|---|---|---|")
    for fam, S in summary.items():
        for variant in ("app", "lifted"):
            if variant not in S:
                continue
            r = S[variant]["main"]
            print(f"| {fam} | {variant} | {r['n']} | {r['small'] * 100:.1f} | {r['big'] * 100:.1f} | {r['diff'] * 100:+.1f} "
                  f"[{r['ci'][0] * 100:+.1f}, {r['ci'][1] * 100:+.1f}] | {r['big_only']} / {r['small_only']} | {r['p']:.3g} | {r['test']} |")
    print("\n| family | gen tokens E4B / 26B | calls cut at limit E4B / 26B | wall s E4B / 26B | 26B time / E4B time | decode tok/s E4B / 26B |")
    print("|---|---|---|---|---|---|")
    for fam, S in summary.items():
        a, b = S["speed"][SMALL], S["speed"][BIG]
        print(f"| {fam} | {a['gen_tokens']} / {b['gen_tokens']} | {a['cut']} / {b['cut']} of {a['calls']} | {a['wall_s']:.0f} / {b['wall_s']:.0f} | "
              f"x{b['wall_s'] / a['wall_s']:.2f} | {a['gen_tokens'] / a['gen_s']:.1f} / {b['gen_tokens'] / b['gen_s']:.1f} |")


if __name__ == "__main__":
    main()
