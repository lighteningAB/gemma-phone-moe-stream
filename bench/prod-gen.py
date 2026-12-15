#!/usr/bin/env python3
"""Writes bench/configs/gpu-moe-session.json: phone validation of the hybrid session (engine/moe-flash/moe-hybrid.h)
through llama-moe-session. Binary dir on the phone: /data/local/tmp/gemma/opencl-prod (build/android-opencl-prod/bin).
The expert file needs an integrity block first (moe-gpupack stamp), see `_about`.
python3 bench/prod-gen.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.prepacked-4x8.gguf"
X = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin"
P = "/data/local/tmp/gemma/bench/prompts"
CPU_ENV = {"MOE_FLASH_HEAD_SCREEN": "1024", "MOE_FLASH_LOOKAHEAD": "4", "MOE_FLASH_HITS_FIRST": "1", "MOE_FLASH_LOOKAHEAD_Q8": "1"}
WRAP = "L=$0; ( while [ -d /proc/$$ ]; do read u _ < /proc/uptime; while read k v _; do [ \"$k\" = MemAvailable: ] && break; done < /proc/meminfo; echo \"$u $v\"; sleep 0.5; done ) > \"$L\" 2>/dev/null & exec \"$@\""

def run(rid, prompt, n, extra=(), binary="llama-moe-session", ctx=4096, env=None, note="", stage=X):
    e = dict(CPU_ENV); e.update(env or {}); e["MOE_LOG_TOPK"] = "64"; e["MOE_HYBRID_TOKEN_MS"] = "1"
    stage = ["--hybrid-stage", stage] if binary == "llama-moe-session" else []
    return {"id": rid, "variant": "opencl-prod", "binary": binary, "parser": "llama-cli", "threads": 6, "prompts": [prompt], "_expect": note,
            "args": ["-m", M, "-f", "{prompt}", "-c", str(ctx), "-b", "2048", "-ub", "512", "-t", "6", "--temp", "0", "--seed", "1", "-no-cnv",
                     "--no-display-prompt", "--moe-flash-mib", "4096", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4",
                     "--override-kv", "gemma4.expert_used_count=int:6", "-ngl", "0", "-n", str(n), *stage, *extra],
            "env": e, "wrap": ["sh", "-c", WRAP, f"/data/local/tmp/gemma/bench/out/mem-{rid}.tsv"]}

L, T = "long-research-q", "prose-turn"
runs = [
    # A. before the expert file is stamped: the default refuses a file without an integrity block
    run("a-unstamped", T, 16, note="hyb_gpu_available=0, one line 'GPU prompt path not available (... no integrity block ...)', c0_route=cpu, rc 0"),
    # B. defaults (auto), stamped file
    run("b-short", T, 64, note="c0_route=cpu why=short; TTFT as llama-completion (about 5 s), not 16.5 s"),
    run("b-short-lc", T, 64, binary="llama-completion", note="reference for b-short: ids and top-5 logits equal"),
    run("b-long", L, 64, note="c0_route=gpu; ubatch 1024 when the GPU zone is <= 43 C at start, else 512; TTFT: model G loads after the decode model here"),
    run("b-long-pre", L, 64, ["--hybrid-preload"], note="model G loaded on a thread from the start: TTFT 34-36 s at 1024 rows (Gate 3: 34.1-34.6 s)"),
    run("b-long-off", L, 64, ["--hybrid-gpu", "off"], note="CPU through the session: 38-40 tok/s prompt, TTFT 71-74 s; ids equal to llama-completion"),
    run("b-long-off-split", L, 64, ["--hybrid-gpu", "off", "--hybrid-same-split"], note="CPU with the GPU route's batch split: token reference for b-long"),
    # C. heat rule by parameter (the value an app would pass)
    run("c-t47", L, 16, ["--hybrid-preload", "--hybrid-temp", "47"], note="c0_first_ubatch=512"),
    run("c-t60", L, 16, ["--hybrid-temp", "60"], note="c0_route=cpu why=hot"),
    # D. fallback on the phone: injected failure in the second GPU batch, and a real one (engine refuses the GPU context)
    run("d-fail3", L, 16, ["--hybrid-preload", "--hybrid-fail", "3"], note="one line 'GPU prompt path failed', c0_route=cpu, n_fallbacks=1, rc 0, tokens equal b-long-off-split"),
    run("d-real", L, 16, ["--hybrid-preload", "--moe-flash-concurrent"], note="engine refusal 'cannot be combined', fallback, rc 0"),
    # E. a later chunk after decode, context 4096: 2,721 tokens, 64 generated, then 601 tokens (threshold forced to 300:
    #    with model G reloaded the cost model's threshold for a later chunk is 867)
    run("e-then", L, 64, ["--hybrid-preload", "--hybrid-then", f"{P}/q-btree.txt", "--hybrid-min-tokens", "300"], note="c0_route=gpu c1_route=gpu n_gpu_loads=2; c1 hand-off times CPU -> GPU -> CPU"),
    run("e-then-off", L, 64, ["--hybrid-gpu", "off", "--hybrid-same-split", "--hybrid-then", f"{P}/q-btree.txt"], note="token reference for e-then"),
    run("e-then-auto", L, 64, ["--hybrid-preload", "--hybrid-then", f"{P}/q-btree.txt"], note="c1_route=cpu why=short (601 < 867)"),
    # F. two long documents in one conversation, context 8192 (new memory regime: KV and state are larger; watch MemAvailable)
    run("f-2doc", L, 64, ["--hybrid-preload", "--hybrid-then", f"{P}/sk3-ferry-q.txt"], ctx=8192, note="c0_route=gpu c1_route=gpu (2,826 >= 867); GPU zone: second GPU pass about 10 s after the first, heat rule decides 1024 / 512 / CPU"),
    run("f-2doc-off", L, 64, ["--hybrid-gpu", "off", "--hybrid-same-split", "--hybrid-then", f"{P}/sk3-ferry-q.txt"], ctx=8192, note="reference for f-2doc"),
    # G. model G kept next to the pool (the memory rule says no on this phone; forced). Run last, only with >= 11 GB at start.
    run("g-keep", L, 64, ["--hybrid-preload", "--hybrid-keep-g", "1", "--hybrid-then", f"{P}/q-btree.txt", "--hybrid-min-tokens", "300"], note="n_gpu_loads=1; MemAvailable minimum expected 1.5-2.7 GB above nothing: the watchdog (2,000,000 kB) may stop it. That is the answer to 'keep or reload'."),
]
cfg = {"name": "gpu-moe-session", "model": M, "repeats": 1, "warmup": 0, "sample_interval_s": 0.5, "current": True, "timeout_s": 600,
       "low_samples": 2, "min_avail_kb": 2000000,
       "cooldown": {"zone": "shell_max", "target_c": 38, "cpu_target_c": 50, "timeout_s": 300, "poll_s": 10, "min_wait_s": 5},
       "_about": "Hybrid session (engine/moe-flash/moe-hybrid.h) through llama-moe-session: policy, fallback, later chunks. Binary dir opencl-prod. "
                 "Order: a-unstamped, then `moe-gpupack stamp --model <gguf> --file <expert file>` on the phone (no model runs; writes 4 KiB of the file's header page; "
                 "not while another job reads the file), then B..F, G last. One id per bench/prod-run.sh call. Written by bench/prod-gen.py.",
       "runs": runs}
# H-K: phone validation of the default path (notes: "Default path on the phone"); one id per bench/prod-run.sh call
runs += [
    run("h-chat", T, 96, ["--hybrid-then", f"{P}/chat-doc.txt", "--hybrid-then", f"{P}/chat-follow.txt"], note="c0 cpu (short turn), c1 gpu (document turn), c2 cpu (follow-up)"),
    run("h-chat-off", T, 96, ["--hybrid-gpu", "off", "--hybrid-same-split", "--hybrid-then", f"{P}/chat-doc.txt", "--hybrid-then", f"{P}/chat-follow.txt"], note="token reference for h-chat (same batch split)"),
    run("d-nofile", L, 16, stage="/data/local/tmp/gemma/models/missing-experts.bin", note="one 'not available' line, c0_route=cpu, rc 0"),
    run("d-badsum", L, 16, stage="/data/local/tmp/gemma/models/experts-damaged-copy.bin", note="stamped copy with one byte of the first sampled page changed: 'not available (... sample hash)', c0_route=cpu, rc 0"),
    run("d-lowmem", L, 16, ["--hybrid-mem", "3000000"], note="simulated MemAvailable 3.0 GB (test parameter): c0_route=cpu why=memory"),
    run("i-ub1024", L, 128, ["--hybrid-ub", "1024"], note="decode after hand-off, per-token times (hyb_tok_ms), 8 runs"),
    run("b-short-nopre", T, 64, ["--hybrid-keep-g", "0"], note="as b-short, model G never loaded ahead (isolates the background load at create)"),
    run("b-short-off", T, 64, ["--hybrid-gpu", "off"], note="as b-short, off switch"),
    run("h-chat-t40", T, 96, ["--hybrid-temp", "40", "--hybrid-then", f"{P}/chat-doc.txt", "--hybrid-then", f"{P}/chat-follow.txt"], note="as h-chat with the GPU zone given as 40 C (the app-passed value): document turn on the GPU"),
    run("h-chat-t40-nopre", T, 96, ["--hybrid-temp", "40", "--hybrid-keep-g", "0", "--hybrid-then", f"{P}/chat-doc.txt", "--hybrid-then", f"{P}/chat-follow.txt"], note="as h-chat-t40, model G not loaded ahead: loaded at the document turn"),
    run("k-heat", L, 64, note="as b-long; 4 back to back, harness cool-down only: GPU zone at start and first ubatch per run"),
    run("b-long-lc", L, 64, binary="llama-completion", note="reference for b-long-off: off switch ids equal to llama-completion on the long prompt"),
    # J (Gate 4c): slow-decode isolation after preload_gpu default 0; alternate j-short / j-short-pre, 4 each
    run("j-short", T, 128, note="default (no model G): no 'model G background load' line; decode as the CPU path (11.5-12.0 tok/s)"),
    run("j-short-pre", T, 128, ["--hybrid-preload"], note="model G forced on a thread at create: compare hyb_tok_ms at= with the log's background load end. "
        "Found on the phone: the first (short) chunk cancels the load when MemAvailable - 6.0 GB < 3.0 GB at the decision (log: 'failed')"),
    run("j-short-prekeep", T, 128, ["--hybrid-preload", "--hybrid-keep-g", "1"], note="as j-short-pre, model G never cancelled or freed: the load runs to its end (during or before decode)"),
]
cfg["runs"] = runs
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-session.json"), "w"), indent=1)
print(len(runs), "runs")
