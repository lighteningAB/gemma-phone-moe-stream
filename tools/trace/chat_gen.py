#!/usr/bin/env python3
"""Play the scripted chats of bench/prompts/roleplay/characters.json against a running llama-server.

  chat_gen.py --url http://127.0.0.1:8132 --out DIR [--prompt-from DIR --prompt-fn NAME] [--only ID ...]

Writes DIR/<id>/transcript.json ({"messages": [...]}), the input of chat_trace.py. The text stays local.
--prompt-from / --prompt-fn: a directory with a chat_bench.py and the name of its function f(scenario) -> system prompt, to use an app's real prompt.
Sampling is the app's: temperature 0.8, top_p 0.95, min_p 0.05, thinking off.
"""
import argparse, json, os, sys, time, urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def system_prompt(s):
    return (f"Perform as {s['char']} in a roleplay with {s['user']}. Never speak or act for {s['user']}. Keep replies to one to three paragraphs.\n"
            f"Persona: {s['persona']}\nScenario: {s['scenario']}\n")


ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--prompt-from")
ap.add_argument("--prompt-fn", default="app_prompt")
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
prompt = system_prompt
if a.prompt_from:
    sys.dont_write_bytecode = True
    os.environ.setdefault("MOE_REPO", ROOT)
    sys.path.insert(0, a.prompt_from)
    import chat_bench
    prompt = getattr(chat_bench, a.prompt_fn)
for s in json.load(open(f"{ROOT}/bench/prompts/roleplay/characters.json")):
    out = f"{a.out}/{s['id']}/transcript.json"
    if (a.only and s["id"] not in a.only) or os.path.exists(out):
        continue
    os.makedirs(os.path.dirname(out), exist_ok=True)
    msgs = [{"role": "system", "content": prompt(s)}, {"role": "user", "content": "."}, {"role": "assistant", "content": s["first"]}]
    t0, n = time.time(), 0
    for t in s["turns"]:
        msgs.append({"role": "user", "content": f"{s['user']}: {t}"})
        body = {"messages": msgs, "temperature": 0.8, "top_p": 0.95, "min_p": 0.05, "seed": 1, "max_tokens": 1000,
                "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": False}}
        r = json.load(urllib.request.urlopen(urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                   {"Content-Type": "application/json"}), timeout=900))
        msgs.append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
        n += r["usage"]["completion_tokens"]
    json.dump({"messages": msgs}, open(out, "w"), ensure_ascii=False)
    print(f"{s['id']}: {n} tokens written in {time.time() - t0:.0f} s", flush=True)
