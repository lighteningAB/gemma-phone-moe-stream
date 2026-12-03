#!/usr/bin/env python3
"""Build the fixed task item sets for the k=8/6/4 task-level check (tools/quality/tasks.py).

Downloads small slices of public benchmarks through the Hugging Face datasets-server rows API (no account),
samples with a fixed seed, and writes results/quality/tasks/data/{mc,gsm,code}.jsonl:
  mc    120 MMLU test (cais/mmlu, all subjects) + 80 ARC-Challenge test (allenai/ai2_arc), 4 choices, letter answer
  gsm   60 GSM8K test (openai/gsm8k, main), numeric answer
  code  30 HumanEval (openai/openai_humaneval), function prompt + unit test
Run with `python3 -I tools/quality/build_tasks.py`. Existing files are kept (delete to rebuild).
"""
import json, os, random, time, urllib.parse, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "results/quality/tasks/data")
API = "https://datasets-server.huggingface.co/rows?"
SEED = 1


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=offset, length=length))
    for attempt in range(6):
        try:
            req = urllib.request.Request(API + q, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return [x["row"] for x in json.load(r)["rows"]]
        except Exception as e:  # rate limit / transient
            print("retry", dataset, offset, e, flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"download failed: {dataset} {offset}")


def write(name, items):
    with open(os.path.join(OUT, name), "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(name, len(items))


def build_mc():
    rng = random.Random(SEED)
    items = []
    # MMLU: 14,042 test rows ordered by subject; 24 random pages of 100, 5 random rows from each -> 120
    for off in sorted(rng.sample(range(0, 14000, 100), 24)):
        page = rows("cais/mmlu", "all", "test", off, 100)
        for i in sorted(rng.sample(range(len(page)), 5)):
            r = page[i]
            items.append(dict(id=f"mmlu-{off + i}", src="mmlu", subject=r["subject"], question=r["question"],
                              choices=r["choices"], answer="ABCD"[r["answer"]]))
        time.sleep(0.5)
    # ARC-Challenge: 1,172 test rows; keep 4-choice A-D items, sample 80
    arc = []
    for off in range(0, 1172, 100):
        arc += rows("allenai/ai2_arc", "ARC-Challenge", "test", off, 100)
        time.sleep(0.5)
    arc = [r for r in arc if r["choices"]["label"] == ["A", "B", "C", "D"] and r["answerKey"] in "ABCD"]
    for r in rng.sample(arc, 80):
        items.append(dict(id=f"arc-{r['id']}", src="arc", subject="science", question=r["question"],
                          choices=r["choices"]["text"], answer=r["answerKey"]))
    write("mc.jsonl", items)


def build_gsm():
    rng = random.Random(SEED)
    items = []
    for off in sorted(rng.sample(range(0, 1300, 100), 6)):
        page = rows("openai/gsm8k", "main", "test", off, 100)
        for i in sorted(rng.sample(range(len(page)), 10)):
            r = page[i]
            items.append(dict(id=f"gsm-{off + i}", question=r["question"],
                              answer=r["answer"].split("####")[-1].strip().replace(",", "")))
        time.sleep(0.5)
    write("gsm.jsonl", items)


def build_code():
    rng = random.Random(SEED)
    he = rows("openai/openai_humaneval", "openai_humaneval", "test", 0, 100) + \
        rows("openai/openai_humaneval", "openai_humaneval", "test", 100, 100)
    items = [dict(id=r["task_id"], prompt=r["prompt"], test=r["test"], entry_point=r["entry_point"])
             for r in sorted(rng.sample(he, 30), key=lambda r: int(r["task_id"].split("/")[1]))]
    write("code.jsonl", items)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in (("mc.jsonl", build_mc), ("gsm.jsonl", build_gsm), ("code.jsonl", build_code)):
        if not os.path.exists(os.path.join(OUT, name)):
            fn()
