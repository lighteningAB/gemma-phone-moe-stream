#!/usr/bin/env python3
"""Chat-formatted greedy generation per variant (expert-precision experiment), engine with a 4 GB pool.

  python3 tools/quality/precision_gen.py NAME=GGUF [NAME=GGUF ...]

bench/prompts/prose-turn.txt and code.txt wrapped in the Gemma turn format, 200 tokens, temperature 0, seed 1.
Text goes to results/precision/NAME/gen-{prose,code}.txt.
"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import precision_run as P

for arg in sys.argv[1:]:
    name, model = arg.split("=", 1)
    d = os.path.join(P.ROOT, "results/precision", name)
    os.makedirs(d, exist_ok=True)
    for pn in ("prose-turn", "code"):
        text = open(os.path.join(P.ROOT, "bench/prompts", pn + ".txt")).read()
        if "<|turn>" not in text:
            text = f"<|turn>user\n{text.strip()}<turn|>\n<|turn>model\n"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(text)
        rc, out, err = P.run([f"{P.BIN}/llama-completion", "-m", model, "-f", f.name, "-n", "200", "-c", "2048", "-t", "6",
                              "--temp", "0", "--seed", "1", "-no-cnv", "--no-display-prompt"] + P.POOL, f"{d}/gen-{pn}.log")
        os.unlink(f.name)
        open(f"{d}/gen-{pn}.txt", "wb").write(out)
        print(name, pn, rc, len(out), "bytes", flush=True)
