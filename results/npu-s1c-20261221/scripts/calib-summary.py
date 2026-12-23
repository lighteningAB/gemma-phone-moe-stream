#!/usr/bin/env python3
"""Summary of the check's margins: reads calib/<run>/*.err or *.err.gz (moeflash-core-test --check `chk:` lines).
gap = NPU top logit - NPU logit of the CPU's id (0 where the CPU's id is the NPU's top choice); delta = |NPU logit -
CPU logit| of the CPU's id (how far the two backends' numbers are apart); cpu_margin = CPU top-1 minus top-2 logit."""
import glob, gzip, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(here, '..'))
LINE = re.compile(r'chk: i=(\d+) cpu_id=(\d+) npu_rank=(\d+) gap=([\d.]+) npu_top=\[(\d+) ([-\d.]+), .*\] cpu_logit=([-\d.]+) cpu_margin=([-\d.]+)')
print(f"{'run':8} {'prompt':10} {'pos':>4} {'off top':>7} {'rank>=3':>7} {'max gap':>8} {'min gap off':>11} {'max delta':>9} {'min cpu margin':>14}")
for run in sorted(glob.glob('calib/*/')):
    tot = [0, 0, 0, 0.0, None, 0.0]
    for f in sorted(glob.glob(run + '*.err') + glob.glob(run + '*.err.gz')):
        rows = [LINE.search(l) for l in (gzip.open(f, 'rt') if f.endswith('.gz') else open(f))]
        rows = [r for r in rows if r]
        if not rows: continue
        off = [float(r[4]) for r in rows if int(r[3]) > 0]
        r3 = sum(int(r[3]) >= 3 for r in rows)
        mg = max([float(r[4]) for r in rows])
        delta = max(abs(float(r[6]) - float(r[7])) for r in rows if int(r[3]) == 0) if any(int(r[3]) == 0 for r in rows) else float('nan')
        cm = min(float(r[8]) for r in rows)
        print(f"{run.split('/')[1]:8} {os.path.basename(f).split('.')[0]:10} {len(rows):4} {len(off):7} {r3:7} {mg:8.3f} {min(off) if off else float('nan'):11.3f} {delta:9.3f} {cm:14.3f}")
        tot[0] += len(rows); tot[1] += len(off); tot[2] += r3; tot[3] = max(tot[3], mg)
        tot[4] = mg if tot[4] is None else min(tot[4], mg)
        tot[5] = max(tot[5], delta if delta == delta else 0)
    if tot[4] is None: continue
    print(f"{run.split('/')[1]:8} {'ALL':10} {tot[0]:4} {tot[1]:7} {tot[2]:7} {tot[3]:8.3f} {'':11} {tot[5]:9.3f}   (smallest per-prompt max gap {tot[4]:.3f})\n")
