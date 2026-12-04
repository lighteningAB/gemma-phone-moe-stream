#!/usr/bin/env python3
"""Runs the demo-gap items through one model at a time on the Mac.

  python3 tools/demo-gap/run.py --models e4b,26b [--families agent,extract,digest,interpreter,share] [--limit N]

One llama-server (build/host-cpu/bin) per model, the two models strictly one after the other; refuses to start while
another llama process is running. Every call goes through /v1/chat/completions, so the model's own chat template is
applied to the app's system + user messages exactly as the phone service does (common_chat_templates_apply), with
thinking disabled, temperature 0, seed 1, no prompt cache. JSON-schema and grammar constraints are the app's.
The 26B runs with the same moe-flash pool flags as tools/quality/tasks.py; the E4B is dense and takes none.
Raw replies: results/demo-gap/raw/<model>/<family>.jsonl (resumable: finished items are skipped).
"""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SERVER = os.path.join(ROOT, "build/host-cpu/bin/llama-server")
MODELS = {
    "e4b": (os.path.join(ROOT, "models/gemma-4-e4b-qat-q4_0/gemma-4-E4B_q4_0-it.gguf"), []),
    "26b": (os.path.join(ROOT, "models/gemma-4-26b-qat-q4_0/gemma-4-26B_q4_0-it.gguf"),
            ["--moe-flash-mib", "4096", "--moe-flash-direct", "--moe-flash-io-threads", "4"]),
}
ITEMS = os.path.join(ROOT, "results/demo-gap/items")
RAW = os.path.join(ROOT, "results/demo-gap/raw")
PORT = 18473
FAMILIES = ["agent", "extract", "digest", "interpreter", "share"]


def other_llama():
    """Running llama binaries, matched on the process name only (a full-command-line match also hits shells whose
    command text merely mentions the name)."""
    out = []
    for name in ("llama-server", "llama-completion", "llama-perplexity", "llama-cli", "llama-bench"):
        r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
        out += [f"{name} {pid}" for pid in r.stdout.split()]
    return out


def start(model):
    if other_llama():
        raise SystemExit(f"another llama process is running, not starting: {other_llama()}")
    path, extra = MODELS[model]
    os.makedirs(f"{RAW}/{model}", exist_ok=True)
    log = open(os.path.join(tempfile.gettempdir(), f"demo-gap-server-{model}.log"), "a")   # holds absolute paths: kept out of results/
    p = subprocess.Popen([SERVER, "-m", path, "-c", "4096", "-np", "1", "-t", "6", "--host", "127.0.0.1", "--port", str(PORT),
                          "--no-webui", "--jinja"] + extra, stdout=log, stderr=log)
    for _ in range(300):
        if p.poll() is not None:
            raise SystemExit(f"server exited, see {log.name}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return p
        except Exception:
            time.sleep(1)
    p.kill()
    raise SystemExit("server did not come up")


def chat(call):
    body = dict(messages=call["messages"], max_tokens=call["max_tokens"], temperature=0, seed=1, cache_prompt=False,
                chat_template_kwargs={"enable_thinking": False})
    if call.get("json_schema"):
        body["response_format"] = {"type": "json_schema", "json_schema": {"schema": call["json_schema"]}}
    if call.get("grammar"):
        body["grammar"] = call["grammar"]
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    m, tm = d["choices"][0]["message"], d.get("timings", {})
    return dict(content=m.get("content") or "", reasoning=m.get("reasoning_content") or "",
                finish=d["choices"][0].get("finish_reason"), prompt_tokens=d["usage"]["prompt_tokens"],
                gen_tokens=d["usage"]["completion_tokens"], prompt_ms=tm.get("prompt_ms"), gen_ms=tm.get("predicted_ms"),
                wall_s=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="e4b,26b")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--retry-truncated", type=int, metavar="N",
                    help="second pass: re-generate, with max_tokens=N, the items of which a reply hit the app's token limit; "
                         "written to <family>.retry.jsonl and scored separately as 'limit lifted'")
    a = ap.parse_args()
    for model in a.models.split(","):
        todo = []
        for fam in a.families.split(","):
            items = [json.loads(l) for l in open(f"{ITEMS}/{fam}.jsonl")][:a.limit]
            path = f"{RAW}/{model}/{fam}.jsonl"
            if a.retry_truncated:
                cut = {d["id"] for d in map(json.loads, open(path)) if any(o["finish"] == "length" for o in d["outs"])}
                path = f"{RAW}/{model}/{fam}.retry.jsonl"
                items = [it for it in items if it["id"] in cut]
                for it in items:
                    for c in it["calls"]:
                        if not c.get("grammar"):
                            c["max_tokens"] = a.retry_truncated
            done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
            todo.append((fam, path, [it for it in items if it["id"] not in done]))
        if not any(t[2] for t in todo):
            print(f"{model}: nothing to do")
            continue
        srv, t0 = start(model), time.time()
        try:
            chat(dict(messages=[dict(role="user", content="Say OK.")], max_tokens=4))     # warm-up, not recorded
            for fam, path, items in todo:
                with open(path, "a") as f:
                    for it in items:
                        outs = [chat(c) for c in it["calls"]]
                        f.write(json.dumps(dict(id=it["id"], outs=outs), ensure_ascii=False) + "\n")
                        f.flush()
                print(f"{model} {fam}: {len(items)} items, {time.time() - t0:.0f}s since start", flush=True)
        finally:
            srv.terminate()
            srv.wait()


if __name__ == "__main__":
    main()
