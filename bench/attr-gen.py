#!/usr/bin/env python3
"""Writes bench/configs/gpu-moe-attr.json: token difference attribution runs (Gate 3). python3 bench/attr-gen.py"""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.prepacked-4x8.gguf"
X = "/data/local/tmp/gemma/models/gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin"
CPU_ENV = {"MOE_FLASH_HEAD_SCREEN": "1024", "MOE_FLASH_LOOKAHEAD": "4", "MOE_FLASH_HITS_FIRST": "1", "MOE_FLASH_LOOKAHEAD_Q8": "1"}
WRAP = "L=$0; ( while [ -d /proc/$$ ]; do read u _ < /proc/uptime; while read k v _; do [ \"$k\" = MemAvailable: ] && break; done < /proc/meminfo; echo \"$u $v\"; sleep 0.5; done ) > \"$L\" 2>/dev/null & exec \"$@\""

def run(rid, prompt, ngl, ub, n, env, topk=3):
    e = dict(env); e["MOE_LOG_TOPK"] = str(topk)
    return {"id": rid, "variant": "opencl-tk", "binary": "llama-completion", "parser": "llama-cli", "threads": 6, "prompts": [prompt],
            "args": ["-m", M, "-f", "{prompt}", "-c", "4096", "-b", "2048", "-ub", str(ub), "-t", "6", "--temp", "0", "--seed", "1", "-no-cnv",
                     "--no-display-prompt", "--moe-flash-mib", "800", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4",
                     "--override-kv", "gemma4.expert_used_count=int:6", "-lv", "4", "-ngl", str(ngl), "-n", str(n)],
            "env": e, "wrap": ["sh", "-c", WRAP, f"/data/local/tmp/gemma/bench/out/mem-{rid}.tsv"]}

GS = {"MOE_FLASH_GPU_STAGE": X}
Q2 = "long-research-q2"
runs = [
    run("r0-cpu", Q2, 0, 512, 4, CPU_ENV),                                        # (0) CPU, flag off
    run("ra-core", Q2, 99, 512, 4, {}),                                           # (a) core on GPU (A8X), experts on CPU
    run("rb-fp16", Q2, 99, 512, 4, {**GS, "GGML_OPENCL_Q4_0_MOE_DP4A": "0"}),     # (b) one set, fp16 expert GEMM
    run("rc-nofa", Q2, 99, 512, 4, {**GS, "GGML_OPENCL_FA_DECOMPOSE": "0"}),      # (c) one set, A8X decomposed attention off
    run("rc2-nop8", Q2, 99, 512, 4, {**GS, "GGML_OPENCL_FA_KQ_P8": "0"}),         # (c2) one set, decomposed attention with float probabilities
    run("rd-ngl0", Q2, 0, 512, 4, GS),                                            # (d) experts on GPU (dp4a), core on CPU
    run("re-gs1", Q2, 99, 512, 4, GS),                                            # (e) the failing case
    run("rf-cpu-ub256", Q2, 0, 256, 4, CPU_ENV),                                  # (f) CPU, other batch split
    run("rg-fp16-ngl0", Q2, 0, 512, 4, {**GS, "GGML_OPENCL_Q4_0_MOE_DP4A": "0"}), # experts on GPU fp16, core on CPU
    run("rh-nofa-fp16", Q2, 99, 512, 4, {**GS, "GGML_OPENCL_FA_DECOMPOSE": "0", "GGML_OPENCL_Q4_0_MOE_DP4A": "0"}),
    run("re-gs1-ub1024", Q2, 99, 1024, 4, GS),
    run("r0-cpu-ub1024", Q2, 0, 1024, 4, CPU_ENV),
    run("rf-cpu-ub256-noenv", Q2, 0, 256, 4, {}),                                  # CPU, -ub 256, no engine environment
]
# speed of a corrected configuration on long-research (-n 1), filled in by FIX_ENV
FIX = json.loads(os.environ.get("FIX_ENV", "{}"))
for ub in (512, 1024):
    runs.append(run(f"fix-ub{ub}", "long-research", 99, ub, 1, {**GS, **FIX}, topk=1))
# three more short question prompts, 48 generated tokens, ids of all tokens logged
for p in ("q-tides", "q-sourdough", "q-btree"):
    runs.append(run(f"s0-cpu-{p}", p, 0, 512, 48, CPU_ENV, topk=48))
    runs.append(run(f"s1-gpu-{p}", p, 99, 512, 48, {**GS, **FIX}, topk=48))
    runs.append(run(f"s2-cpu256-{p}", p, 0, 256, 48, CPU_ENV, topk=48))  # CPU against CPU: the batch split alone
cfg = {"name": "gpu-moe-attr", "model": M, "repeats": 1, "warmup": 0, "sample_interval_s": 0.5, "current": True, "timeout_s": 420,
       "low_samples": 2, "min_avail_kb": 2000000,
       "cooldown": {"zone": "shell_max", "target_c": 38, "cpu_target_c": 50, "timeout_s": 300, "poll_s": 10, "min_wait_s": 5},
       "_about": "Gate 3: attribution of the token-0 difference on long-research-q2. Binary opencl-tk = opencl-gst source + patch 0021 (MOE_LOG_TOPK, backend kernel log lines). Written by bench/attr-gen.py.",
       "runs": runs}
json.dump(cfg, open(os.path.join(ROOT, "bench/configs/gpu-moe-attr.json"), "w"), indent=1)
print(len(runs), "runs")
