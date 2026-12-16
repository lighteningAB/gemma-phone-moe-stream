#!/usr/bin/env python3
"""The scored sets of tools/quality/phone_tasks.py through llama-moe-session (the hybrid session) at its DEFAULTS:
routing by the policy (length, GPU zone, memory), GPU ubatch 512, heat stop 95 C (2 readings in 1 s), no preload,
no forced GPU, no temperature override. One process per item (the session tool has no list mode), each one a
bench/run.py job with its cool-down, so every item meets the routing a fresh request on this phone would meet.

  python3 tools/quality/phone_session.py build                     # prompt files + config, pushed
  python3 tools/quality/phone_session.py run --set long|base [--max N] [--ids FID,..] [--off]
  python3 tools/quality/phone_session.py report

Reference: the gate 4 CPU side of phone_tasks.py (results/quality-phone/raw/cpu/<set>, llama-moe-hybrid
--hybrid-prefill off), same prompt files, same scorers, same token limits. --off runs the given items with
--hybrid-gpu off (check that the session's CPU route reproduces that reference).
Prompt files: the -f option drops one trailing newline, so each file here is the phone_tasks.py prompt + "\\n"
(the tokens are those of the list mode).
Gates per item: battery <= 38.0 C (wait), MemAvailable >= 6 GB, no other llama job on the phone, no 26B process on
the Mac; the run stops for good once two items passed 105 C on the GPU zone (harness max).
Output: results/quality-session/<set>.jsonl (one line per item), runs/<set>/<fid>/ (bench/run.py dirs), report.md.
"""
import argparse, csv, json, os, re, statistics as stt, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import phone_tasks as PT
import tasks as T
import tasks_report as TR

SERIAL = os.environ.get("SERIAL") or os.environ.get("ANDROID_SERIAL") or ""
# QUALITY_K8=1: the service defaults instead (plain GGUF, k 8 = the model's own expert count, no --override-kv);
# own config and output dir (gate 10), same prompt files
K8 = os.environ.get("QUALITY_K8") == "1"
SFX = "-k8" if K8 else ""
OUT = os.path.join(ROOT, "results/quality-session" + SFX)
LOCAL = os.path.join(ROOT, "build/quality-session")
DQS = PT.DQ + "/session"
CONFIG = os.path.join(ROOT, f"bench/configs/gpu-moe-session-quality{SFX}.json")
MODEL = PT.DEV + "/models/gemma-4-26B_q4_0-it.gguf" if K8 else PT.M
KV = [] if K8 else ["--override-kv", "gemma4.expert_used_count=int:6"]
VARIANT = "opencl-prod"
HOT = 105.0


def adb(*a, check=True, timeout=120):
    r = subprocess.run(["adb", "-s", SERIAL, *a], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise SystemExit(f"adb {a}: {r.stderr.strip()}")
    return r.stdout


def build(a):
    items = PT.load_items()
    runs = []
    for s in PT.SETS:
        d = f"{LOCAL}/{s}"
        os.makedirs(d, exist_ok=True)
        for it in items:
            if it["set"] != s:
                continue
            open(f"{d}/{it['fid']}.txt", "w").write(it["prompt"] + "\n")
            for off in (False, True):
                args = ["-m", MODEL, "-f", f"{DQS}/{s}/{it['fid']}.txt", "-c", "4096", "-b", "2048", "-ub", "512", "-t", "6",
                        "--temp", "0", "--seed", "1", "-no-cnv", "--no-display-prompt", "-sp",
                        "--moe-flash-mib", "4096", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4",
                        *KV, "-ngl", "0", "-n", str(it["n"]), "--hybrid-stage", PT.X]
                if it["kind"] == "mc":
                    args += ["--grammar", "root ::= [ABCD]"]
                if off:
                    args += ["--hybrid-gpu", "off"]
                runs.append({"id": ("qoff-" if off else "q-") + it["fid"], "variant": VARIANT, "binary": "llama-moe-session",
                             "parser": "llama-cli", "threads": 6, "args": args, "env": dict(PT.CPU_ENV, MOE_LOG_TOPK="1")})
        adb("shell", f"mkdir -p {DQS}/{s}")
        adb("push", d + "/.", f"{DQS}/{s}/", timeout=600)
    cfg = {"name": "gpu-moe-session-quality" + SFX, "model": MODEL, "repeats": 1, "warmup": 0, "sample_interval_s": 0.5, "current": True,
           "timeout_s": 900, "low_samples": 2, "min_avail_kb": 2000000,
           "cooldown": {"zone": "shell_max", "target_c": 38, "cpu_target_c": 50, "timeout_s": 300, "poll_s": 10, "min_wait_s": 5},
           "_about": "Quality sets through llama-moe-session at its defaults, one item per job. Written by tools/quality/phone_session.py build.",
           "runs": runs}
    json.dump(cfg, open(CONFIG, "w"), indent=1)
    print(len(runs), "run ids")


def metrics(err):
    return dict(re.findall(r"^metric: (\w+)=(\S+)", err, re.M))


def done(s):
    p = f"{OUT}/{s}.jsonl"
    return {d["key"]: d for d in map(json.loads, open(p))} if os.path.exists(p) else {}


def batt():
    return int(re.search(r"temperature: (\d+)", adb("shell", "dumpsys battery")).group(1))


def run(a):
    s = a.set
    items = [it for it in PT.load_items() if it["set"] == s]
    if a.ids:
        want = a.ids.split(",")
        items = [it for it in items if it["fid"] in want]
    pre = "qoff-" if a.off else "q-"
    os.makedirs(f"{OUT}/runs/{s}", exist_ok=True)
    n_run = 0
    for it in items:
        key = pre + it["fid"]
        dn = done(s)
        if key in dn:
            continue
        hot = sum(float(d.get("gpu_zone_max") or 0) > HOT for d in dn.values())
        if hot >= 2:
            raise SystemExit("GPU zone passed 105 C twice: run stopped")
        if a.max and n_run >= a.max:
            break
        while (t := batt()) > 380:
            time.sleep(20)
        mem = int(re.search(r"MemAvailable:\s+(\d+)", adb("shell", "cat /proc/meminfo")).group(1))
        if mem < 6000000:
            raise SystemExit(f"MemAvailable {mem} kB < 6000000, not started")
        if subprocess.run(["pgrep", "-f", "gemma-4-26B|gemma-4-26b"], capture_output=True).returncode == 0:
            raise SystemExit("a 26B process runs on the Mac, not started")
        while adb("shell", "pidof llama-completion llama-cli llama-bench llama-moe-hybrid llama-moe-session moe-gpupack moeflash-core-test",
                  check=False).strip():
            time.sleep(30)
        d = f"{OUT}/runs/{s}/{key}"
        r = subprocess.run([sys.executable, os.path.join(ROOT, "bench/run.py"), "--serial", SERIAL, "--config", CONFIG,
                            "--only", key, "--out", d], capture_output=True, text=True)
        n_run += 1
        row = next(csv.DictReader(open(f"{d}/runs.csv"))) if os.path.exists(f"{d}/runs.csv") else {}
        raw = f"{d}/raw/{key}/rep1"
        err = open(f"{raw}/stderr.txt", errors="replace").read() if os.path.exists(f"{raw}/stderr.txt") else ""
        out = open(f"{raw}/stdout.txt", errors="replace").read() if os.path.exists(f"{raw}/stdout.txt") else ""
        m = metrics(err)
        text = out[:-1] if out.endswith("\n") else out
        ids = [int(x) for x in re.findall(r"^moe_tok: i=\d+ id=(\d+)", err, re.M)]
        n_gen = int(float(m.get("hyb_c0_n_gen", 0)))
        rec = dict(key=key, fid=it["fid"], set=s, kind=it["kind"], off=a.off, rc=row.get("exit_code", "?"), abort=row.get("abort", "?"),
                   route=m.get("hyb_c0_route"), why=m.get("hyb_c0_why"), ubatch=m.get("hyb_c0_first_ubatch"),
                   n_prompt=int(float(m.get("hyb_c0_n_prompt", 0))), n_gpu=int(float(m.get("hyb_c0_n_first", 0))),
                   fell_back=m.get("hyb_c0_fell_back"), heat_stop=m.get("hyb_c0_heat_stop"), heat_max_c=m.get("hyb_c0_heat_max_c"),
                   zone_at_chunk=m.get("hyb_c0_gpu_temp_c"), ttft_ms=float(m.get("hyb_ttft_ms", 0)), first_token_ms=float(m.get("hyb_c0_first_token_ms", 0)),
                   ingest_ms=float(m.get("hyb_c0_ingest_ms", 0)), decode_tps=float(m.get("hyb_c0_decode_tps", 0)), n_gen=n_gen, n_predict=it["n"],
                   eog=int(n_gen < it["n"]), memavail_min_kb=m.get("hyb_memavail_min_kb"), batt_start=t / 10, memavail_start_kb=mem,
                   gpu_zone_max=row.get("t_gpu_max_max"), cpu_zone_max=row.get("t_cpu_max_max"), throttled=row.get("throttled"),
                   cooldown_wait_s=row.get("cooldown_wait_s"), stop_lines=re.findall(r"^.*heat stop.*$|^.*GPU zone.*>=.*$", err, re.M)[:3],
                   ids=ids, text=text)
        with open(f"{OUT}/{s}.jsonl", "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(time.strftime("%H:%M:%S"), key, {k: rec[k] for k in ("rc", "abort", "route", "why", "ubatch", "n_gpu", "heat_stop", "heat_max_c",
              "zone_at_chunk", "ttft_ms", "n_gen", "gpu_zone_max", "batt_start")}, flush=True)
        if r.returncode or rec["rc"] != "0" or rec["abort"] != "none":
            print(r.stdout[-1500:], r.stderr[-1500:])
            raise SystemExit(f"item failed, see {d}")


def report(a):
    md, S = [], {}
    for s in PT.SETS:
        dn = done(s)
        ses = {d["fid"]: d for d in dn.values() if not d["off"]}
        offs = {d["fid"]: d for d in dn.values() if d["off"]}
        if not ses and not offs:
            continue
        cpu = PT.results("cpu", s)   # gate 4 CPU reference (retry replies included)
        old = PT.results("gpu", s)   # gate 4 GPU-prompt side (llama-moe-hybrid, ub 1024), for context
        items = {it["fid"]: it for it in PT.load_items()}
        for d in list(ses.values()) + list(offs.values()):
            d["got"], d["ok"] = T.SCORE[d["kind"]](items[d["fid"]]["item"], d["text"])
        ids = [i for i in ses if i in cpu]
        S[s] = {}
        md.append(f"\n### Set `{s}`: {len(ids)} items through llama-moe-session (defaults) vs gate 4 CPU (`--hybrid-prefill off`)\n")
        md.append("| part | n | CPU right | session right | both | CPU only | session only | both wrong | McNemar p | same reply text |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for name, sub in (("all", ids), ("GPU route", [i for i in ids if ses[i]["route"] == "gpu"]), ("CPU route", [i for i in ids if ses[i]["route"] != "gpu"]),
                          ("multiple choice", [i for i in ids if ses[i]["kind"] == "mc"]), ("GSM8K", [i for i in ids if ses[i]["kind"] == "gsm"]),
                          ("HumanEval", [i for i in ids if ses[i]["kind"] == "code"])):
            if not sub:
                continue
            b = sum(cpu[i]["ok"] and ses[i]["ok"] for i in sub)
            co = sum(cpu[i]["ok"] and not ses[i]["ok"] for i in sub)
            so = sum(ses[i]["ok"] and not cpu[i]["ok"] for i in sub)
            same = sum(cpu[i]["text"] == ses[i]["text"] for i in sub)
            S[s][name] = dict(n=len(sub), cpu=b + co, session=b + so, both=b, cpu_only=co, session_only=so, mcnemar_p=TR.mcnemar(co, so), same_text=same)
            md.append(f"| {name} | {len(sub)} | {b + co} | {b + so} | {b} | {co} | {so} | {len(sub) - b - co - so} | {TR.mcnemar(co, so):.2f} | {same} |")
        flips = [i for i in ids if cpu[i]["ok"] != ses[i]["ok"]]
        md.append("\nFlipped: " + ("; ".join(f"`{i}` ({'CPU' if cpu[i]['ok'] else 'session'} right; CPU `{cpu[i]['got']}`, session `{ses[i]['got']}`, route {ses[i]['route']})" for i in flips) or "none"))
        oi = [i for i in ids if i in old]
        if oi:
            md.append(f"\nGate 4 GPU-prompt side (llama-moe-hybrid, ub 1024) on the same {len(oi)} items: {sum(old[i]['ok'] for i in oi)} right; "
                      f"session reply text equal to it in {sum(old[i]['text'] == ses[i]['text'] for i in oi)}.")
        # routes, stops, TTFT, zones
        R = {}
        for i in ids:
            d = ses[i]
            R.setdefault((d["route"], d["why"], d["ubatch"]), []).append(d)
        md.append("\n| route (why, ubatch) | items | heat stops | fell back | TTFT median s [min, max] | chunk first token median s | zone at chunk C [min, max] | engine heat max C (max) | harness GPU zone max C (max) |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for (rt, why, ub), g in sorted(R.items(), key=lambda x: -len(x[1])):
            tt = [d["ttft_ms"] / 1000 for d in g]
            ft = [d["first_token_ms"] / 1000 for d in g]
            z = [float(d["zone_at_chunk"]) for d in g if d["zone_at_chunk"]]
            hm = [float(d["heat_max_c"]) for d in g if d["heat_max_c"]]
            gz = [float(d["gpu_zone_max"]) for d in g if d["gpu_zone_max"]]
            md.append(f"| {rt} ({why}, {ub}) | {len(g)} | {sum(d['heat_stop'] == '1' for d in g)} | {sum(d['fell_back'] == '1' for d in g)} | "
                      f"{stt.median(tt):.2f} [{min(tt):.2f}, {max(tt):.2f}] | {stt.median(ft):.2f} | {min(z):.1f}, {max(z):.1f} | {max(hm) if hm else '-'} | {max(gz) if gz else '-'} |")
        S[s]["routes"] = {f"{k[0]}/{k[1]}/{k[2]}": len(v) for k, v in R.items()}
        S[s]["stops"] = [dict(fid=i, n_gpu=ses[i]["n_gpu"], heat_max_c=ses[i]["heat_max_c"], lines=ses[i]["stop_lines"]) for i in ids if ses[i]["heat_stop"] == "1"]
        S[s]["gpu_zone_max"] = max((float(ses[i]["gpu_zone_max"]) for i in ids if ses[i]["gpu_zone_max"]), default=None)
        S[s]["cpu_zone_max"] = max((float(ses[i]["cpu_zone_max"]) for i in ids if ses[i]["cpu_zone_max"]), default=None)
        S[s]["truncated"] = [i for i in ids if ses[i]["kind"] != "mc" and not ses[i]["eog"]]
        md.append(f"\nHeat stops: {len(S[s]['stops'])} " + "; ".join(f"`{x['fid']}` ({x['n_gpu']} GPU rows, engine max {x['heat_max_c']})" for x in S[s]["stops"]))
        md.append(f"GPU zone max over all items (harness 0.5 s): {S[s]['gpu_zone_max']} C; CPU zone max: {S[s]['cpu_zone_max']} C; "
                  f"replies at the token limit without EOG: {len(S[s]['truncated'])} {S[s]['truncated']}")
        cr = [i for i in ids if ses[i]["route"] != "gpu"]
        if cr:
            md.append(f"CPU-routed items with reply text equal to gate 4 CPU: {sum(cpu[i]['text'] == ses[i]['text'] for i in cr)} of {len(cr)}")
        if offs:
            oo = [i for i in offs if i in cpu]
            md.append(f"`--hybrid-gpu off` check: {len(oo)} items, reply text equal to gate 4 CPU in {sum(cpu[i]['text'] == offs[i]['text'] for i in oo)}; "
                      f"same ids as the default session run in {sum(i in ses and ses[i]['ids'] == offs[i]['ids'] for i in oo)} of {sum(i in ses for i in oo)}.")
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    open(f"{OUT}/report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "report"])
    ap.add_argument("--set", default="long")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--off", action="store_true")
    a = ap.parse_args()
    {"build": build, "run": run, "report": report}[a.cmd](a)
