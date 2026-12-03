#!/usr/bin/env python3
"""Task-level check of fewer routed experts per token: objectively scored answers at k = 8 / 6 / 4.

  python3 tools/quality/tasks.py [--ks 8,6,4] [--sets mc,gsm,code] [--limit N]

One llama-server (build/host-cpu/bin, moe-flash, same pool flags as run_all.py) per k, one k at a time; refuses to
start while another local llama process is running. Greedy (temperature 0, seed 1), Gemma turn format, raw /completion.
Item sets come from tools/quality/build_tasks.py (results/quality/tasks/data/):
  mc    200 four-choice questions (120 MMLU + 80 ARC-Challenge); one token, grammar-constrained to A-D after the
        model's usual empty thinking channel, i.e. the argmax over the four letters
  gsm   60 GSM8K word problems; short working, last "Answer: <number>" compared numerically
  code  30 HumanEval problems; the generated function is executed with the benchmark's unit test in a subprocess
        (python3 -I, temp dir, 20 s timeout)
Token limits: gsm 400, code 640; `--retry-truncated 1536` then re-runs only the replies that hit the limit.
Raw replies and per-item scores go to results/quality/tasks/k{K}/{set}.jsonl (resumable). Report: tasks_report.py.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SERVER = os.path.join(ROOT, "build/host-cpu/bin/llama-server")
MODEL = os.path.join(ROOT, "models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf")
OUT = os.environ.get("TASKS_OUT", os.path.join(ROOT, "results/quality/tasks"))
POOL = ["--moe-flash-mib", "4096", "--moe-flash-direct", "--moe-flash-io-threads", "4"]
PORT = 18473
NPRED = {"mc": 1, "gsm": 400, "code": 640}


def kv(k):
    return [] if k == 8 else ["--override-kv", f"gemma4.expert_used_count=int:{k}"]


def turn(user):
    return f"<|turn>user\n{user}<turn|>\n<|turn>model\n"


def prompt_for(kind, it):
    if kind == "mc":
        ch = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", it["choices"]))
        # the model opens every reply with an empty thinking channel; prefill it so the next token is the answer letter
        return turn(f"{it['question']}\n\n{ch}\n\nAnswer with the letter of the correct option only (A, B, C or D).") \
            + "<|channel>thought\n<channel|>"
    if kind == "gsm":
        return turn(f"{it['question']}\n\nWork through it briefly, then give the final result on the last line in the "
                    f"form \"Answer: <number>\".")
    return turn("Complete the following Python function. Reply with the complete function in one ```python code "
                f"block and nothing else.\n\n```python\n{it['prompt']}```")


def visible(text):
    """Drop the (usually empty) thinking channel and stray markers."""
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    return re.sub(r"<\|?[a-z_]+\|?>", "", text).strip()


def score_mc(it, text):
    m = re.match(r"\W*(?:the\s+)?(?:correct\s+)?(?:answer|option)?\s*(?:is)?\W*([ABCD])\b", visible(text), re.I)
    got = m.group(1).upper() if m else None
    return got, got == it["answer"]


def score_gsm(it, text):
    t = visible(text).replace(",", "")
    m = re.findall(r"Answer:\s*\**\s*\$?\s*(-?\d+(?:\.\d+)?)", t)
    if not m:
        m = re.findall(r"-?\d+(?:\.\d+)?", t)  # fallback: last number in the reply
    if not m:
        return None, False
    try:
        return m[-1], abs(float(m[-1]) - float(it["answer"])) < 1e-6
    except ValueError:
        return m[-1], False


def score_code(it, text):
    t = visible(text)
    blocks = re.findall(r"```(?:python|py)?\n(.*?)(?:```|\Z)", t, re.S)
    code = next((b for b in blocks if f"def {it['entry_point']}" in b), blocks[0] if blocks else t)
    prog = f"{it['prompt']}\n\n{code}\n\n{it['test']}\n\ncheck({it['entry_point']})\n"
    with tempfile.TemporaryDirectory() as td:
        open(os.path.join(td, "prog.py"), "w").write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", "prog.py"], cwd=td, capture_output=True, text=True, timeout=20,
                               stdin=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin", "HOME": td, "TMPDIR": td})
            ok, why = r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:200]
        except subprocess.TimeoutExpired:
            ok, why = False, "timeout"
    return why if not ok else "pass", ok


SCORE = {"mc": score_mc, "gsm": score_gsm, "code": score_code}


def other_llama():
    r = subprocess.run(["pgrep", "-fl", "llama-(server|completion|perplexity|cli|bench)"], capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if " adb " not in f" {l} " and "/adb " not in l and "pgrep" not in l]


def complete(prompt, n, grammar=None):
    body = dict(prompt=prompt, n_predict=n, temperature=0, seed=1, cache_prompt=False)
    if grammar:
        body["grammar"] = grammar
    body = json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def start(k):
    while other_llama():
        print("another llama process is running, waiting:", other_llama(), flush=True)
        time.sleep(30)
    os.makedirs(f"{OUT}/k{k}", exist_ok=True)
    log = open(f"{OUT}/k{k}/server.log", "a")
    p = subprocess.Popen([SERVER, "-m", MODEL, "-c", "4096", "-np", "1", "-t", "6", "--host", "127.0.0.1", "--port",
                          str(PORT), "--no-webui"] + POOL + kv(k), stdout=log, stderr=log)
    for _ in range(300):
        if p.poll() is not None:
            raise SystemExit(f"server exited, see {OUT}/k{k}/server.log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except Exception:
            time.sleep(1)
    p.kill()
    raise SystemExit("server did not come up")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="8,6,4")
    ap.add_argument("--sets", default="mc,gsm,code")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retry-truncated", type=int, metavar="N",
                    help="re-generate gsm/code replies that hit the token limit with n_predict=N and replace them")
    a = ap.parse_args()
    for k in map(int, a.ks.split(",")):
        srv, t0 = start(k), time.time()
        try:
            for kind in a.sets.split(","):
                items = [json.loads(l) for l in open(f"{OUT}/data/{kind}.jsonl")][:a.limit]
                path = f"{OUT}/k{k}/{kind}.jsonl"
                done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
                npred = NPRED[kind]
                if a.retry_truncated and kind != "mc" and os.path.exists(path):
                    old = [json.loads(l) for l in open(path)]
                    keep = [d for d in old if not (d["truncated"] and d["n"] < a.retry_truncated)]
                    open(path, "w").write("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in keep))
                    done, npred = {d["id"] for d in keep}, a.retry_truncated
                with open(path, "a") as f:
                    for it in items:
                        if it["id"] in done:
                            continue
                        r = complete(prompt_for(kind, it), npred, 'root ::= [ABCD]' if kind == "mc" else None)
                        got, ok = SCORE[kind](it, r["content"])
                        f.write(json.dumps(dict(id=it["id"], ok=ok, got=got, n=r["tokens_predicted"],
                                                truncated=bool(r.get("stopped_limit", r.get("stop_type") == "limit")),
                                                tps=r["timings"]["predicted_per_second"], text=r["content"]),
                                           ensure_ascii=False) + "\n")
                        f.flush()
                rs = [json.loads(l) for l in open(path)]
                print(f"k={k} {kind}: {sum(x['ok'] for x in rs)}/{len(rs)}  {time.time()-t0:.0f}s", flush=True)
        finally:
            srv.terminate()
            srv.wait()


if __name__ == "__main__":
    main()
