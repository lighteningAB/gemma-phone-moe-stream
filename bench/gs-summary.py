#!/usr/bin/env python3
"""Table of the gpu-moe-stage runs: python3 bench/gs-summary.py results/gpu-moe-stage-*   (prompt graphs = sched_pp_graph lines with mib > 100)"""
import csv, glob, re, sys, os
starts = {}
for l in open("build/gs-logs/starts.tsv"):
    p = l.rstrip("\n").split("\t")
    if len(p) > 3 and p[2].startswith("batt_start"): starts.setdefault(p[1], []).append((p[0], p[2].split("=")[1], p[3].split("=")[1]))
seen = {}
for d in sorted(sys.argv[1:]):
    for r in csv.DictReader(open(d + "/runs.csv")):
        rid = r["run_id"]; i = seen.get(rid, 0); seen[rid] = i + 1
        st = starts.get(rid, [("", "", "")] * 9)[i] if rid in starts else ("", "", "")
        err = open(glob.glob(f"{d}/raw/{rid}-*/rep1/stderr.txt")[0]).read()
        m = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", err)
        if not m: print(os.path.basename(d), rid, "FAILED", r["exit_code"], r["abort"]); continue
        ms, n = float(m[1]), int(m[2])
        met = dict(re.findall(r"^metric:\s*(\w+)=(\S+)", err, re.M))
        g = [dict(kv.split("=") for kv in l.split()[1:]) for l in err.splitlines() if l.startswith("sched_pp_graph:")]
        g = [x for x in g if float(x["mib"]) > 100]
        s = lambda k: sum(float(x[k]) for x in g)
        out = [os.path.basename(d)[-6:], rid, f"{n/ms*1000:.2f} tok/s", f"{ms/1000:.2f} s", f"n={n}", f"batt {int(st[1])/10 if st[1] else '?'}C", f"mem {int(st[2])/1e6:.2f}GB" if st[2] else "",
               f"thr={r['throttled']}", f"cap {r['cap_p0_khz']}/{r['cap_p2_khz']}/{r['cap_p5_khz']}/{r['cap_p7_khz']}", f"gpuT {r['t_gpu_max_max']}", f"cpuT {r['t_cpu_max_max']}", f"skin {r['t_shell_max_start']}->{r['t_shell_max_max']}",
               f"rss {r['peak_rss_mb']}", f"load {re.search(r'load time =\s*([\d.]+)', err)[1]}", f"join {met.get('join_wait_ms')}", f"iowall {met.get('io_wall_ms')}", f"staged {met.get('staged_experts')}",
               f"gpu sets {met.get('gpu_stage_sets')} fills {met.get('gpu_fills')} ahead {met.get('gpu_fills_ahead')} GB {float(met.get('gpu_stage_bytes', 0))/1e9:.1f} wait {met.get('gpu_fill_wait_ms')} map {met.get('gpu_map_ms')} iowall {met.get('gpu_io_wall_ms')} bounce {float(met.get('gpu_io_bounce_bytes', 0))/1e9:.1f}GB"]
        if g:
            jw = float(met["join_wait_ms"])
            out += [f"| graphs {len(g)} splits {s('splits'):.0f} hops {s('to_cpu'):.0f}+{s('to_dev'):.0f} mib {s('mib'):.0f}",
                    f"wait_to_cpu {s('wait_to_cpu_ms'):.0f} enq {s('dev_enqueue_ms'):.0f} cp_cpu {s('copy_to_cpu_ms'):.0f} cp_dev {s('copy_to_dev_ms'):.0f} cpu {s('cpu_compute_ms'):.0f} (cpu-join {s('cpu_compute_ms')-jw:.0f}) sum {sum(s(k) for k in ('wait_to_cpu_ms','dev_enqueue_ms','copy_to_cpu_ms','copy_to_dev_ms','cpu_compute_ms','wait_to_dev_ms','inputs_ms','idle_sync_ms','sync_first_ms')):.0f}"]
        print("  ".join(out))
