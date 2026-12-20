#!/usr/bin/env python3
"""Finished chats -> token ids for long-chat, with a model-written summary of the messages that will be dropped.

  prep.py --url http://127.0.0.1:8132 --out CHATS.txt transcript.json ...

Drops the first 4 exchanges after the opener and scores the last 3 replies. CHATS.txt holds private chat content as ids: keep it in build/.
"""
import argparse, json, os, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("chats", nargs="+")
a = ap.parse_args()
MARKER = "<|channel>thought\n<channel|>"
ASK = ("Pause the roleplay. Write a summary of the story so far in under 120 words, for yourself to continue from. Keep names, facts about both people, "
       "promises, where they are, what each wants and how they feel about each other. Plain sentences, no heading.")


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1200))


def ids(text, special):
    return post("/tokenize", {"content": text, "parse_special": special})["tokens"]


def turn(role, text, wrote=False):
    """Gemma turn format -> (ids, 1 where the model wrote the token)."""
    h, b, e, n = ids(f"<|turn>{role}\n" + (MARKER if wrote else ""), True), ids(text.strip(), False), ids("<turn|>", True), ids("\n", True)
    return h + b + e + n, [0] * len(h) + [int(wrote)] * (len(b) + 1) + [0] * len(n)


with open(a.out, "w") as f:
    for path in a.chats:
        m = json.load(open(path))["messages"]
        t = [turn("model" if x["role"] == "assistant" else x["role"], x["content"], x["role"] == "assistant" and i > 2) for i, x in enumerate(m)]
        cut, tail = 3 + 2 * 4, len(m) - 6
        assert m[3]["role"] == "user" and m[tail]["role"] == "user" and tail > cut
        flat = lambda s, k=0: [v for x in s for v in x[k]]
        head, old, recent = [2] + flat(t[:3]), flat(t[3:cut]), flat(t[cut:tail])
        r = post("/completion", {"prompt": head + old + turn("user", ASK)[0] + ids("<|turn>model\n" + MARKER, True), "n_predict": 220, "temperature": 0, "cache_prompt": True})
        note = turn("system", "Story so far (earlier messages, shortened):\n" + r["content"])[0]
        f.write(os.path.basename(os.path.dirname(path)) + "\n")
        for row in (head, old, recent, note, flat(t[tail:]), flat(t[tail:], 1)):
            f.write(" ".join(map(str, row)) + "\n")
        print(os.path.basename(os.path.dirname(path)), "head", len(head), "old", len(old), "recent", len(recent), "note", len(note), "tail", len(flat(t[tail:])), "stop", r.get("stop_type"), flush=True)
