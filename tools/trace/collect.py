#!/usr/bin/env python3
"""Collect MoE routing traces for the prompt corpus (greedy, Gemma turn format, no thinking).

  collect.py [--only NAME ...] [--model GGUF] [--tag TAG] [--out DIR]

Writes DIR/<TAG>/<name>.trace.gz and DIR/<TAG>/manifest.json (prompt text, command, token counts).
The prompt is rendered by hand as <|turn>user ... <turn|> <|turn>model, which makes the model answer
directly (the model's own jinja template turns thinking on, which wastes tokens on a thought channel).
"""
import argparse, gzip, json, os, shutil, subprocess, sys, tempfile, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BIN = os.path.join(ROOT, "build/host/bin/llama-completion")
P = os.path.join(ROOT, "bench/prompts")
PT = os.path.join(P, "trace")


def rd(path):
    with open(path) as f:
        return f.read().strip()


def doc_prompt(path, instr):
    return f"{instr}\n\n---\n{rd(path)}\n---"


# name -> (kind, n_predict, [(role, text), ...]); the last turn must be "user"
PROMPTS = {
    "prose-sky":    ("prose", 500, [("user", rd(f"{P}/prose.txt") + " Make it rich in detail; be thorough rather than brief.")]),
    "prose-press":  ("prose", 500, [("user", "Write a clear explanatory essay on how the printing press changed European society between 1450 and 1600. Cover economics, religion, science and literacy, with concrete examples.")]),
    "prose-advice": ("prose", 500, [("user", "I'm moving to a new city for work next month and I don't know anyone there. Give me practical, friendly advice on building a social life from scratch, with specific steps for the first week, first month and first three months.")]),
    "code-intervals": ("code", 500, [("user", rd(f"{P}/code.txt"))]),
    "code-lru":     ("code", 500, [("user", "Implement a thread-safe LRU cache class in Python with get, put, and delete methods, a configurable capacity, and TTL expiry. Include type hints, docstrings and a short usage example.")]),
    "code-rust":    ("code", 500, [("user", "Write a Rust program that reads lines from stdin, counts word frequencies case-insensitively, and prints the top 10 words with counts. Use only the standard library, handle punctuation, and explain the design in a few sentences.")]),
    "json-people":  ("json", 500, [("user", rd(f"{P}/json.txt"))]),
    "json-products": ("json", 500, [("user", "Generate a JSON array of 8 fictional products for an online shop. Each object needs: id (int), name, price (number), currency, in_stock (bool), dimensions (object with width, height, depth in cm), and reviews (array of 2 objects with author, rating 1-5, comment). Output only valid JSON.")]),
    "json-schema":  ("json", 500, [("user", "Write a JSON Schema (draft 2020-12) for a customer order object with nested address, line items, payment details and status enum, then give two valid example documents that conform to it. Output the schema and examples as fenced JSON blocks.")]),
    "long-design":  ("long", 450, [("user", doc_prompt(f"{PT}/doc-design.md", "Summarise the following design document for an engineer who has not seen it. Cover the goal, the main components, the risks, and the open questions."))]),
    "long-research": ("long", 450, [("user", doc_prompt(f"{PT}/doc-research.md", "Read these two research notes and write a structured briefing: key findings from each, how they relate, and the three most important things to do next."))]),
    "long-gen":     ("longgen", 1500, [
        ("user", "I want to write a science-fiction short story about a lighthouse keeper on a tidally locked planet. What are three possible premises? Keep it brief."),
        ("model", "1. The keeper tends a beam that keeps a migrating colony's caravan on the narrow habitable twilight band.\n2. The lighthouse signals to something in the permanent night that has started signalling back.\n3. The keeper is the last human on the dayside and the light is the only thing holding back a slow sunward drift of the ice shelf."),
        ("user", "Take the second premise and write the full story, at least 1,200 words, in a literary, slow-burning style with dialogue and a quiet ending."),
    ]),
}


def render(turns):
    return "".join(f"<|turn>{r}\n{t}<turn|>\n" for r, t in turns) + "<|turn>model\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--model", default=os.path.join(ROOT, "models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf"))
    ap.add_argument("--tag", default="q4_0-qat")
    ap.add_argument("--extra", default="", help="extra llama-completion args, e.g. '-ub 64'")
    ap.add_argument("--n", type=int, help="override tokens to generate (prompt-phase-only controls)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/traces"))
    a = ap.parse_args()
    outdir = os.path.join(a.out, a.tag)
    os.makedirs(outdir, exist_ok=True)
    mpath = os.path.join(outdir, "manifest.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else {}
    for name, (kind, n, turns) in PROMPTS.items():
        if a.only and name not in a.only:
            continue
        text = render(turns)
        with tempfile.TemporaryDirectory() as td:
            pf, tf = os.path.join(td, "p.txt"), os.path.join(td, "t.trace")
            open(pf, "w").write(text)
            cmd = [BIN, "-m", a.model, "-f", pf, "-n", str(n), "-c", "6144", "--temp", "0", "--seed", "1",
                   "-no-cnv", "--moe-trace", tf] + a.extra.split()
            if a.n: cmd[cmd.index("-n") + 1] = str(a.n)
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            dt = time.time() - t0
            if r.returncode != 0 or not os.path.exists(tf):
                print(name, "FAILED", r.stderr[-500:], file=sys.stderr); continue
            with open(tf, "rb") as f, gzip.open(os.path.join(outdir, name + ".trace.gz"), "wb", 6) as g:
                shutil.copyfileobj(f, g)
        manifest[name] = dict(kind=kind, n_predict=n, seconds=round(dt, 1), prompt_rendered=text if len(text) < 3000 else text[:600] + " ...[truncated]",
                              cmd="build/host/bin/llama-completion -m <model> -f <prompt> -n %d -c 6144 --temp 0 --seed 1 -no-cnv --moe-trace <out> %s" % (a.n or n, a.extra),
                              output_head=r.stdout[len(text):][:300].replace("\n", "\\n"))
        print(name, kind, f"{dt:.0f}s", flush=True)
        json.dump(manifest, open(mpath, "w"), indent=1)


if __name__ == "__main__":
    main()
