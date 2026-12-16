#!/usr/bin/env python3
"""The 290 scored items of tools/quality/tasks.py on the phone: CPU engine against the hybrid (prompt on the GPU,
decode on the CPU engine), same prompts, limits and scorers; plus a long-context variant of 40 items.

  python3 tools/quality/phone_tasks.py build                      # prompt files + manifests + bench config, pushed
  python3 tools/quality/phone_tasks.py run --set base|long [--sides cpu,gpu] [--max-chunks N]
  python3 tools/quality/phone_tasks.py retry --set base|long      # manifest of the replies that hit the token limit
  python3 tools/quality/phone_tasks.py run --set base-retry|long-retry
  python3 tools/quality/phone_tasks.py report                     # scores, paired table, McNemar, flipped items

Sets (item order is a fixed-seed shuffle, so an unfinished run is a random subset):
  base  200 multiple choice (one token, grammar A-D after the prefilled empty thinking channel), 60 GSM8K (400 tokens),
        30 HumanEval (640 tokens); prompts of tasks.py, unchanged.
  long  24 multiple choice + 16 GSM8K items of base (seed 7), the task placed after bench/prompts/long-research.txt
        (2,674 tokens) inside the same user turn.
Sides: both run tools/moe-hybrid (llama-moe-hybrid) in list mode, greedy, k = 6, 4 GB pool, decode switches on.
  cpu   --hybrid-prefill off: one CPU context, the prompt read in the plain way (-b 2048 -ub 512).
  gpu   --hybrid-prefill gpu --hybrid-ub 1024: every prompt but its last token on the GPU (one staging set, A8X, dp4a),
        state hand-off, decode on a fresh CPU context.
Every phone job goes through bench/run.py, one chunk per job; the tool writes one line per
finished prompt on the phone, so a chunk that stops (budget, heat, watchdog) loses at most one prompt. Before a chunk:
battery <= 38.0 C, MemAvailable >= 6 GB, no other llama job. Inside a chunk (about 10 minutes of prompts) the tool
waits between prompts once the battery zone passed 40 C (until it is back at 39 C) or a GPU zone passed 105 C (until
95 C). Raw replies: results/quality-phone/raw/<side>/<set>/.
"""
import argparse, csv, glob, json, os, random, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import tasks as T            # prompts and scorers of the Mac harness
import tasks_report as TR    # wilson, mcnemar

DATA = os.path.join(ROOT, "results/quality/tasks/data")
OUT = os.path.join(ROOT, "results/quality-phone")
LOCAL = os.path.join(ROOT, "build/quality-phone")
SERIAL = os.environ.get("SERIAL") or os.environ.get("ANDROID_SERIAL") or ""  # adb needs one of them; report does not
DEV = "/data/local/tmp/gemma"
DQ = DEV + "/bench/quality"
M = DEV + "/models/gemma-4-26B_q4_0-it.prepacked-4x8.gguf"
X = DEV + "/models/gemma-4-26B_q4_0-it.experts-adreno-trans4ns.bin"
VARIANT = "opencl-hybq"
CONFIG = os.path.join(ROOT, "bench/configs/gpu-moe-quality.json")
CPU_ENV = {"MOE_FLASH_HEAD_SCREEN": "1024", "MOE_FLASH_LOOKAHEAD": "4", "MOE_FLASH_HITS_FIRST": "1", "MOE_FLASH_LOOKAHEAD_Q8": "1"}
NPRED = {"mc": 1, "gsm": 400, "code": 640}
RETRY_N = 1536
CHUNK_S = 600
SETS = ("base", "long")
LONG_SEP = "\n\n---\n\nThe document above is background only. It is not needed for the task below.\n\n"


def adb(*a, check=True, timeout=120):
    r = subprocess.run(["adb", "-s", SERIAL, *a], capture_output=True, text=True, timeout=timeout)
    if check and r.returncode:
        raise SystemExit(f"adb {a}: {r.stderr.strip()}")
    return r.stdout


def fid(i):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", i)


def load_items():
    """All items of both sets: dict(fid, set, kind, id, n, letters, prompt)."""
    data = {k: [json.loads(l) for l in open(f"{DATA}/{k}.jsonl")] for k in ("mc", "gsm", "code")}
    base = [dict(fid=fid(it["id"]), set="base", kind=k, id=it["id"], n=NPRED[k], item=it, prompt=T.prompt_for(k, it))
            for k in ("mc", "gsm", "code") for it in data[k]]
    random.Random(1).shuffle(base)
    doc = open(os.path.join(ROOT, "bench/prompts/long-research.txt")).read().strip()
    rng = random.Random(7)
    pick = rng.sample(data["mc"], 24) + rng.sample(data["gsm"], 16)
    head = "<|turn>user\n"
    long = []
    for it in pick:
        k = "mc" if "choices" in it else "gsm"
        p = T.prompt_for(k, it)
        assert p.startswith(head)
        long.append(dict(fid="L-" + fid(it["id"]), set="long", kind=k, id=it["id"], n=NPRED[k], item=it,
                         prompt=head + doc + LONG_SEP + p[len(head):]))
    rng.shuffle(long)
    return base + long


def zone_paths():
    out = adb("shell", 'for z in /sys/class/thermal/thermal_zone*; do read t < $z/type; echo "$t $z/temp"; done')
    z = dict(l.split() for l in out.splitlines() if len(l.split()) == 2)
    # limit, resume: over the limit during a prompt -> the tool waits before the next prompt until the zone is <= resume
    return [(z["battery"], 40000, 39000)] + [(p, 105000, 95000) for n, p in sorted(z.items()) if n.startswith("gpu-")]


def build(a):
    items = load_items()
    zones = zone_paths()
    for s in SETS:
        d = f"{LOCAL}/{s}/prompts"
        os.makedirs(d, exist_ok=True)
        with open(f"{LOCAL}/{s}/manifest.tsv", "w") as mf:
            for it in items:
                if it["set"] == s:
                    open(f"{d}/{it['fid']}.txt", "w").write(it["prompt"])
                    mf.write(f"{it['fid']}\t{it['n']}\t{int(it['kind'] == 'mc')}\t{DQ}/{s}/prompts/{it['fid']}.txt\n")
        adb("shell", f"mkdir -p {DQ}/{s} {DQ}/out/cpu/{s} {DQ}/out/gpu/{s} {DQ}/out/cpu/{s}-retry {DQ}/out/gpu/{s}-retry")
        adb("push", d, f"{DQ}/{s}/", timeout=600)
        adb("push", f"{LOCAL}/{s}/manifest.tsv", f"{DQ}/{s}/manifest.tsv")
    os.makedirs(OUT, exist_ok=True)
    json.dump([{k: it[k] for k in ("fid", "set", "kind", "id", "n")} for it in items], open(f"{OUT}/items.json", "w"), indent=0)
    runs = []
    for s in SETS + tuple(x + "-retry" for x in SETS):
        for side in ("cpu", "gpu"):
            man = f"{DQ}/{s.replace('-retry', '')}/manifest{'-retry-' + side if s.endswith('-retry') else ''}.tsv"
            extra = ["--hybrid-prefill", "off"] if side == "cpu" else ["--hybrid-prefill", "gpu", "--hybrid-stage", X, "--hybrid-ub", "1024"]
            if side == "gpu" and s.startswith("long"):
                extra += ["--hybrid-state-mib", "260"]  # two long prompts (252 MiB of state each) per load of model G
            for p, lim, res in zones:
                extra += ["--hybrid-zone-stop", f"{p}:{lim}:{res}"]
            runs.append({"id": f"{side}-{s}", "variant": VARIANT, "binary": "llama-moe-hybrid", "parser": "generic", "threads": 6,
                         "args": ["-m", M, "-c", "4096", "-b", "2048", "-ub", "512", "-t", "6", "--temp", "0", "--seed", "1", "-no-cnv",
                                  "--moe-flash-mib", "4096", "--moe-flash-policy", "lfu", "--moe-flash-direct", "--moe-flash-io-threads", "4",
                                  "--override-kv", "gemma4.expert_used_count=int:6", "-ngl", "0",
                                  "--hybrid-list", man, "--hybrid-out", f"{DQ}/out/{side}/{s}", "--hybrid-list-secs", str(CHUNK_S), *extra],
                         "env": CPU_ENV})
    cfg = {"name": "gpu-moe-quality", "model": M, "repeats": 1, "warmup": 0, "sample_interval_s": 0.5, "current": True, "timeout_s": 2400,
           "low_samples": 2, "min_avail_kb": 2000000,
           "cooldown": {"zone": "shell_max", "target_c": 38, "cpu_target_c": 50, "timeout_s": 120, "poll_s": 10, "min_wait_s": 5},
           "_about": "Scored quality set on the phone, CPU engine against the hybrid, list mode of llama-moe-hybrid in chunks. "
                     "Written by tools/quality/phone_tasks.py build.",
           "runs": runs}
    json.dump(cfg, open(CONFIG, "w"), indent=1)
    print({s: sum(it["set"] == s for it in items) for s in SETS}, "items;", len(runs), "run ids;", len(zones), "zone files")


def read_done(side, s):
    """done.tsv of one side and set as {fid: dict}."""
    p = f"{OUT}/raw/{side}/{s}/done.tsv"
    r = {}
    if os.path.exists(p):
        for line in open(p):
            f = line.rstrip("\n").split("\t")
            r[f[0]] = dict(x.split("=", 1) for x in f[1:] if "=" in x)
    return r


def pull(side, s):
    d = f"{OUT}/raw/{side}"
    os.makedirs(d, exist_ok=True)
    adb("pull", f"{DQ}/out/{side}/{s}", d, timeout=600)


def manifest_ids(s):
    name = s.replace("-retry", "")
    if not s.endswith("-retry"):
        return {"cpu": [l.split("\t")[0] for l in open(f"{LOCAL}/{name}/manifest.tsv")]} | \
               {"gpu": [l.split("\t")[0] for l in open(f"{LOCAL}/{name}/manifest.tsv")]}
    return {side: [l.split("\t")[0] for l in open(f"{LOCAL}/{name}/manifest-retry-{side}.tsv")] for side in ("cpu", "gpu")}


def batt():
    return int(re.search(r"temperature: (\d+)", adb("shell", "dumpsys battery")).group(1))


def run(a):
    s = a.set
    want = manifest_ids(s)
    log = f"{OUT}/chunks.tsv"
    os.makedirs(f"{OUT}/chunks", exist_ok=True)
    n_chunks = 0
    for side in a.sides.split(","):
        pull(side, s)
    while True:
        left = {side: len([i for i in want[side] if i not in read_done(side, s)]) for side in a.sides.split(",")}
        left = {k: v for k, v in left.items() if v}
        if not left or (a.max_chunks and n_chunks >= a.max_chunks):
            print("left:", left or "nothing")
            return
        side = max(left, key=lambda k: (left[k], k == "cpu"))  # the side that is behind; cpu first on a tie
        while (t := batt()) > 380:
            time.sleep(30)
        mem = int(re.search(r"MemAvailable:\s+(\d+)", adb("shell", "cat /proc/meminfo")).group(1))
        if mem < 6000000:
            raise SystemExit(f"MemAvailable {mem} kB < 6000000, not started")
        while adb("shell", "pidof llama-completion llama-cli llama-bench llama-moe-hybrid llama-server", check=False).strip():
            time.sleep(30)
        n_chunks += 1
        tag = time.strftime("%Y%m%d-%H%M%S")
        cdir = f"{OUT}/chunks/{tag}-{side}-{s}"
        n0 = len(read_done(side, s))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "bench/run.py"), "--serial", SERIAL, "--config", CONFIG,
                            "--only", f"{side}-{s}", "--out", cdir], capture_output=True, text=True)
        pull(side, s)
        done = read_done(side, s)
        row = next(csv.DictReader(open(f"{cdir}/runs.csv"))) if os.path.exists(f"{cdir}/runs.csv") else {}
        err = glob.glob(f"{cdir}/raw/*/rep1/stderr.txt")
        stop = re.findall(r"hyb_list: stop=(\w+)", open(err[0], errors="replace").read()) if err else []
        paused = re.findall(r"hyb_list_paused_ms=(\d+)", open(err[0], errors="replace").read()) if err else []
        new = [d for i, d in done.items() if i in want[side]][n0:]
        mm = min((int(d["memavail_min_kb"]) for d in new if int(d.get("memavail_min_kb", -1)) > 0), default=-1)
        line = dict(time=time.strftime("%H:%M:%S"), chunk=os.path.basename(cdir), side=side, set=s, batt_start=t / 10, memavail_start_kb=mem,
                    batt_end=batt() / 10, items=len(done) - n0, done=len(done), stop=(stop or ["none"])[-1], rc=row.get("exit_code", "?"),
                    abort=row.get("abort", "?"), throttled=row.get("throttled", "?"), gpu_zone_max=row.get("t_gpu_max_max", "?"),
                    cpu_zone_max=row.get("t_cpu_max_max", "?"), batt_zone_max=row.get("t_battery_max", "?"), memavail_min_kb=mm,
                    wall_s=row.get("wall_s", "?"), paused_s=int(paused[-1]) // 1000 if paused else "?", cooldown_wait_s=row.get("cooldown_wait_s", "?"))
        with open(log, "a") as f:
            f.write("\t".join(f"{k}={v}" for k, v in line.items()) + "\n")
        print(" ".join(f"{k}={v}" for k, v in line.items()), flush=True)
        if r.returncode or line["rc"] != "0" or line["abort"] != "none" or not stop:
            print(r.stdout[-2000:], r.stderr[-2000:])
            raise SystemExit(f"chunk failed, see {cdir}")


def truncated(d):
    return d["eog"] == "0" and int(d["n_gen"]) >= int(d["n_predict"]) and int(d["n_predict"]) > 1


def retry(a):
    s = a.set
    items = {it["fid"]: it for it in load_items()}
    for side in ("cpu", "gpu"):
        ids = [i for i, d in read_done(side, s).items() if truncated(d)]
        with open(f"{LOCAL}/{s}/manifest-retry-{side}.tsv", "w") as f:
            for i in ids:
                f.write(f"{i}\t{RETRY_N}\t0\t{DQ}/{s}/prompts/{i}.txt\n")
        adb("push", f"{LOCAL}/{s}/manifest-retry-{side}.tsv", f"{DQ}/{s}/manifest-retry-{side}.tsv")
        print(side, s, "truncated:", len(ids), ids)


def results(side, s):
    """{fid: dict(ok, got, n, truncated, text, top5, letters, ...)}; a retry reply replaces the truncated one."""
    items = {it["fid"]: it for it in load_items()}
    res = {}
    for name in (s, s + "-retry"):
        for i, d in read_done(side, name).items():
            if i not in items:
                continue
            it = items[i]
            text = open(f"{OUT}/raw/{side}/{name}/{i}.txt", errors="replace").read()
            got, ok = T.SCORE[it["kind"]](it["item"], text)
            lt = [float(x.split(":")[1]) for x in d.get("letters", "").split(",") if ":" in x]
            res[i] = dict(id=it["id"], fid=i, kind=it["kind"], ok=bool(ok), got=got, n=int(d["n_gen"]), n_prompt=int(d["n_prompt"]),
                          truncated=truncated(d), text=text, letters=lt, top5=d.get("top5", ""),
                          prompt_ms=float(d["prompt_ms"]), load_ms=float(d["load_ms"]), hand_ms=float(d["hand_ms"]),
                          dec_ms=float(d["dec_ms"]), item_ms=float(d["item_ms"]))
    return res


def paired(c, g, ids):
    both = sum(c[i]["ok"] and g[i]["ok"] for i in ids)
    co = sum(c[i]["ok"] and not g[i]["ok"] for i in ids)
    go = sum(g[i]["ok"] and not c[i]["ok"] for i in ids)
    n = len(ids)
    diff = (go - co) / n if n else 0.0
    se = (max((co + go) / n - diff * diff, 0) / n) ** 0.5 if n else 0.0
    return dict(n=n, cpu=both + co, gpu=both + go, both_right=both, cpu_only=co, gpu_only=go, both_wrong=n - both - co - go,
                diff_pts=100 * diff, ci_pts=[100 * (diff - 1.96 * se), 100 * (diff + 1.96 * se)], mcnemar_p=TR.mcnemar(co, go))


def report(a):
    S = {}
    md = []
    for s in SETS:
        c, g = results("cpu", s), results("gpu", s)
        if not c or not g:
            continue
        for side, r in (("cpu", c), ("gpu", g)):
            with open(f"{OUT}/{side}-{s}.jsonl", "w") as f:
                for d in r.values():
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
        ids = [i for i in c if i in g]
        md.append(f"\n### Set `{s}`: {len(ids)} paired items (cpu done {len(c)}, gpu done {len(g)})\n")
        md.append("| part | n | CPU right | GPU-prompt right | both right | CPU only | GPU only | both wrong | diff, points [95% CI] | McNemar p | same reply text |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|")
        S[s] = {}
        for name, kinds in (("multiple choice", ("mc",)), ("GSM8K", ("gsm",)), ("HumanEval", ("code",)), ("all", ("mc", "gsm", "code"))):
            sub = [i for i in ids if c[i]["kind"] in kinds]
            if not sub:
                continue
            p = paired(c, g, sub)
            p["same_text"] = sum(c[i]["text"] == g[i]["text"] for i in sub)
            S[s][name] = p
            md.append(f"| {name} | {p['n']} | {p['cpu']} ({100*p['cpu']/p['n']:.1f}%) | {p['gpu']} ({100*p['gpu']/p['n']:.1f}%) | {p['both_right']} | "
                      f"{p['cpu_only']} | {p['gpu_only']} | {p['both_wrong']} | {p['diff_pts']:+.1f} [{p['ci_pts'][0]:+.1f}, {p['ci_pts'][1]:+.1f}] | "
                      f"{p['mcnemar_p']:.2f} | {p['same_text']} |")
        flips = [i for i in ids if c[i]["ok"] != g[i]["ok"]]
        S[s]["flips"] = [dict(fid=i, kind=c[i]["kind"], cpu_ok=c[i]["ok"], gpu_ok=g[i]["ok"], cpu_got=c[i]["got"], gpu_got=g[i]["got"]) for i in flips]
        md.append("\nFlipped items: " + ("; ".join(f"`{i}` ({'CPU' if c[i]['ok'] else 'GPU'} right; CPU `{c[i]['got']}`, GPU `{g[i]['got']}`)" for i in flips) or "none"))
        # multiple choice: the four letter logits of both sides
        mc = [i for i in ids if c[i]["kind"] == "mc" and len(c[i]["letters"]) == 4 and len(g[i]["letters"]) == 4]
        if mc:
            def margin(l):
                t = sorted(l, reverse=True)
                return t[0] - t[1]
            cm = [margin(c[i]["letters"]) for i in mc]
            ch = [i for i in mc if c[i]["got"] != g[i]["got"]]
            sh = sorted(abs((c[i]["letters"][j] - max(c[i]["letters"])) - (g[i]["letters"][j] - max(g[i]["letters"])))
                        for i in mc for j in range(4) if c[i]["letters"][j] != max(c[i]["letters"]))
            dm = [abs(margin(c[i]["letters"]) - margin(g[i]["letters"])) for i in mc]
            S[s]["mc_letters"] = dict(n=len(mc), letter_changed=len(ch), cpu_margin_under_1=sum(m < 1.0 for m in cm), cpu_margin_under_0_5=sum(m < 0.5 for m in cm),
                                      margin_change_mean=sum(dm) / len(dm), margin_change_max=max(dm),
                                      changed=[dict(fid=i, cpu=c[i]["got"], gpu=g[i]["got"], cpu_margin=round(margin(c[i]["letters"]), 3),
                                                    gpu_margin=round(margin(g[i]["letters"]), 3), cpu_ok=c[i]["ok"], gpu_ok=g[i]["ok"]) for i in ch])
            md.append(f"\nMultiple choice, letter logits: answer letter differs in {len(ch)} of {len(mc)}; CPU top-two letter margin under 1.0 in "
                      f"{S[s]['mc_letters']['cpu_margin_under_1']}, under 0.5 in {S[s]['mc_letters']['cpu_margin_under_0_5']}; "
                      f"|margin change| mean {sum(dm)/len(dm):.3f}, max {max(dm):.3f}.")
            for x in S[s]["mc_letters"]["changed"]:
                md.append(f"- `{x['fid']}`: CPU {x['cpu']} (margin {x['cpu_margin']}, {'right' if x['cpu_ok'] else 'wrong'}), GPU {x['gpu']} (margin {x['gpu_margin']}, {'right' if x['gpu_ok'] else 'wrong'})")
        # speed per side
        sp = {}
        for side, r in (("cpu", c), ("gpu", g)):
            sub = [r[i] for i in ids]
            sp[side] = dict(prompt_tokens=sum(d["n_prompt"] for d in sub), prompt_s=sum(d["prompt_ms"] for d in sub) / 1000,
                            load_s=sum(d["load_ms"] for d in sub) / 1000, hand_s=sum(d["hand_ms"] for d in sub) / 1000,
                            gen_tokens=sum(d["n"] for d in sub), dec_s=sum(d["dec_ms"] for d in sub) / 1000,
                            item_s=sum(d["item_ms"] for d in sub) / 1000, truncated=sum(d["truncated"] for d in sub))
        S[s]["speed"] = sp
        md.append("\n| side | prompt tokens | prompt s (tok/s) | model G load s | hand-off s | generated | decode s (tok/s) | sum of item times s | still truncated |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for side, d in sp.items():
            md.append(f"| {side} | {d['prompt_tokens']} | {d['prompt_s']:.0f} ({d['prompt_tokens']/max(d['prompt_s'],1e-9):.1f}) | {d['load_s']:.0f} | {d['hand_s']:.0f} | "
                      f"{d['gen_tokens']} | {d['dec_s']:.0f} ({d['gen_tokens']/max(d['dec_s'],1e-9):.1f}) | {d['item_s']:.0f} | {d['truncated']} |")
        # the Mac k = 6 run of note 02 (other build, plain experts): agreement of the phone CPU side with it
        if s == "base":
            mac = {}
            for k in ("mc", "gsm", "code"):
                p = os.path.join(ROOT, f"results/quality/tasks/k6/{k}.jsonl")
                if os.path.exists(p):
                    mac.update({fid(d["id"]): d for d in map(json.loads, open(p))})
            sub = [i for i in ids if i in mac]
            if sub:
                S[s]["mac_k6"] = dict(n=len(sub), mac_right=sum(mac[i]["ok"] for i in sub), phone_cpu_right=sum(c[i]["ok"] for i in sub),
                                      same_verdict=sum(mac[i]["ok"] == c[i]["ok"] for i in sub))
                md.append(f"\nMac k = 6 run of note 02 on the same {len(sub)} items: {S[s]['mac_k6']['mac_right']} right; phone CPU {S[s]['mac_k6']['phone_cpu_right']}; "
                          f"same verdict on {S[s]['mac_k6']['same_verdict']}.")
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    open(f"{OUT}/report.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "retry", "report"])
    ap.add_argument("--set", default="base")
    ap.add_argument("--sides", default="cpu,gpu")
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    {"build": build, "run": run, "retry": retry, "report": report}[a.cmd](a)
