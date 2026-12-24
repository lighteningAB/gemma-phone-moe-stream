#!/usr/bin/env python3
"""Summary of the check's margins with decode steps: reads calib/<run>/*.err.gz (moeflash-core-test --check `chk:` lines,
step=prompt for the row of the prompt batch, step=decode for the one-token decode steps).
gap = NPU top logit - NPU logit of the CPU's id (0 where the CPU's id is the NPU's top choice); ties = other ids with the
same NPU logit; delta = |NPU logit - CPU logit| of the CPU's id; cpu_margin = CPU top-1 minus top-2 logit."""
import glob, gzip, os, re
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
LINE = re.compile(r'chk: i=(\d+) step=(\w+) cpu_id=(\d+) npu_rank=(\d+) npu_ties=(\d+) gap=([\d.]+) npu_top=\[.*\] cpu_logit=([-\d.]+) cpu_margin=([-\d.]+)')
NPU_LOGIT = re.compile(r'gap=([\d.]+) npu_top=\[\d+ ([-\d.]+),')
hdr = f"{'run':8} {'prompt':11} {'pos':>4} {'off top':>7} {'rank>=3':>7} {'ties':>4} {'max gap':>8} {'dec off':>7} {'dec>=3':>6} {'dec max gap':>11} {'max delta':>9} {'min cpu margin':>14}"
print(hdr)
for run in sorted(glob.glob('calib/*/')):
    name = run.split('/')[1]
    if name == 'check-prompt': continue
    T = dict(pos=0, off=0, r3=0, ties=0, mg=0.0, doff=0, d3=0, dmg=0.0, delta=0.0, minmg=None)
    for f in sorted(glob.glob(run + '*.err.gz')):
        rows = []
        for l in gzip.open(f, 'rt'):
            m = LINE.search(l)
            if m:
                top = float(NPU_LOGIT.search(l)[2])
                rows.append(dict(i=int(m[1]), step=m[2], rank=int(m[4]), ties=int(m[5]), gap=float(m[6]),
                                 npu_logit=top - float(m[6]), cpu_logit=float(m[7]), cpu_margin=float(m[8])))
        if not rows: continue
        dec = [r for r in rows if r['step'] == 'decode']
        off = sum(r['rank'] > 0 for r in rows); r3 = sum(r['rank'] >= 3 for r in rows); ties = sum(r['ties'] > 0 for r in rows)
        mg = max(r['gap'] for r in rows); doff = sum(r['rank'] > 0 for r in dec); d3 = sum(r['rank'] >= 3 for r in dec)
        dmg = max([r['gap'] for r in dec] or [0.0])
        same = [abs(r['npu_logit'] - r['cpu_logit']) for r in rows if r['rank'] == 0]
        delta = max(same) if same else float('nan')
        cm = min(r['cpu_margin'] for r in rows)
        print(f"{name:8} {os.path.basename(f).split('.')[0]:11} {len(rows):4} {off:7} {r3:7} {ties:4} {mg:8.3f} {doff:7} {d3:6} {dmg:11.3f} {delta:9.3f} {cm:14.3f}")
        T['pos'] += len(rows); T['off'] += off; T['r3'] += r3; T['ties'] += ties; T['mg'] = max(T['mg'], mg)
        T['doff'] += doff; T['d3'] += d3; T['dmg'] = max(T['dmg'], dmg); T['delta'] = max(T['delta'], delta if delta == delta else 0)
        T['minmg'] = mg if T['minmg'] is None else min(T['minmg'], mg)
    if T['minmg'] is None: continue
    print(f"{name:8} {'ALL':11} {T['pos']:4} {T['off']:7} {T['r3']:7} {T['ties']:4} {T['mg']:8.3f} {T['doff']:7} {T['d3']:6} {T['dmg']:11.3f} {T['delta']:9.3f}   (smallest per-prompt max gap {T['minmg']:.3f})\n")
