#!/usr/bin/env python3
"""Expert picks for finished chats: every token of a transcript, all layers, reading and writing kept apart.

  chat_trace.py --server BIN --model GGUF --out DIR NAME=transcript.json ...

Reads each chat once in a single batch with llama-server --embedding --pooling none. That makes every row an output row,
so the last layer is traced too. Writes DIR/NAME.npz: ids uint8 [layer, token, 8] (best first), w float16 (same shape),
writing bool [token] (True: the model wrote this token; the scripted first message counts as reading),
turn int16 [token] (which reply or which read it belongs to). No text and no token ids are saved.
"""
import argparse, json, os, struct, subprocess, sys, tempfile, time, urllib.request

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=8131)
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--max-tokens", type=int, default=4608)
ap.add_argument("chats", nargs="+")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
MARKER = "<|channel>thought\n<channel|>"
URL = f"http://127.0.0.1:{a.port}"


def post(path, body, parse=True):
    r = urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200)
    if parse:
        return json.load(r)
    while r.read(1 << 22):  # the embeddings are not needed
        pass


def tokens_of(msgs):
    """Gemma turn format, the same as the model's template with thinking off."""
    toks, writing, turn = [2], [False], [0]
    reply = 0
    for i, m in enumerate(msgs):
        role = "model" if m["role"] == "assistant" else m["role"]
        wrote = role == "model" and i > 2  # message 2 is the scripted opening
        marker = MARKER if wrote else ""  # what the app's template puts before a reply with thinking off; it changes the picks
        for text, w, special in ((f"<|turn>{role}\n{marker}", False, True), (m["content"].strip(), wrote, False), ("<turn|>", wrote, True), ("\n", False, True)):
            t = post("/tokenize", {"content": text, "parse_special": special})["tokens"]
            toks += t
            writing += [w] * len(t)
            turn += [reply] * len(t)
        reply += wrote
    return toks, np.array(writing), np.array(turn, np.int16)


with tempfile.TemporaryDirectory() as td:
    trace = f"{td}/t"
    n = str(a.max_tokens)
    p = subprocess.Popen([a.server, "-m", a.model, "-c", n, "-b", n, "-ub", n, "-np", "1", "-t", str(a.threads), "-ngl", "0", "--port", str(a.port),
                          "--fit", "off", "--cache-ram", "0", "--no-warmup", "--embedding", "--pooling", "none", "--moe-flash-mib", "1024",
                          "--moe-flash-direct", "--moe-trace", trace], stdout=subprocess.DEVNULL, stderr=open(f"{a.out}/server.err", "w"))
    meta = []
    try:
        while True:
            if p.poll() is not None:
                sys.exit("the server did not start, see server.err")
            try:
                urllib.request.urlopen(URL + "/health", timeout=2)
                break
            except OSError:
                time.sleep(0.3)
        for c in a.chats:
            name, path = c.split("=", 1)
            toks, writing, turn = tokens_of(json.load(open(path))["messages"])
            t0 = time.time()
            post("/embeddings", {"content": toks, "cache_prompt": False}, parse=False)
            meta.append((name, writing, turn))
            print(f"{name}: {len(toks)} tokens, {writing.sum()} written by the model, {time.time() - t0:.0f} s", flush=True)
    finally:
        p.terminate()
        p.wait(60)
    with open(trace, "rb") as f:
        _, _, L, E, k, size, _ = struct.unpack("<8s6I", f.read(32))
        r = np.fromfile(f, np.dtype([("ub", "<u4"), ("row", "<u4"), ("n", "<u4"), ("pos", "<i4"), ("layer", "<u4"), ("ids", "<i4", (k,)), ("w", "<f4", (k,))]))
    # one batch per chat; the server may add a tiny test batch at start, which has no matching length
    ubs = [u for u in np.unique(r["ub"])]
    by_ub = {u: r[r["ub"] == u] for u in ubs}
    for name, writing, turn in meta:
        T = len(writing)
        u = next(u for u in ubs if by_ub[u]["n"][0] == T)
        ubs.remove(u)
        x = by_ub[u]
        x = x[np.lexsort((x["row"], x["layer"]))]
        assert len(x) == L * T, (name, len(x), L * T)
        ids, w = x["ids"].reshape(L, T, k), x["w"].reshape(L, T, k)
        o = np.argsort(-w, axis=2, kind="stable")
        np.savez_compressed(f"{a.out}/{name}.npz", ids=np.take_along_axis(ids, o, 2).astype(np.uint8), w=np.take_along_axis(w, o, 2).astype(np.float16),
                            writing=writing, turn=turn)
print("ALL DONE")
