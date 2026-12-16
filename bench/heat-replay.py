#!/usr/bin/env python3
"""Offline replay of heat-stop rules on saved GPU zone traces (gate 8).

Fast traces (zt-*.tsv, written by the gate 6/7 wrap): one line per ~0.13 s, `uptime gpu-0 .. gpu-5 (milli C)
stderr_lines`. The zone value is the max of gpu-0..5 (the engine reads the same max). Harness traces
(results/*/raw/*/rep*/samples.tsv, bench/run.py, ~0.55 s) are replayed with time-window rules only.

Rules (a reading = one trace sample):
  single L        one reading >= L (the gate 6/7 engine rule; its sampler ran at 200 ms, see --every)
  kofn k n L      k of the last n readings >= L
  kin W k L       k readings >= L within the last W s (time based; the gate 8 engine rule)
  mean W M        mean of the readings in the last W s >= M
For a run that the engine stopped, the trace after the stop is not a GPU trace; a rule that fires later is
reported as `after-stop` (not evaluable). Overshoot = max reading from the fire time to fire + --lat s (the
stop latency seen on the phone: next CPU node, 0.3-0.7 s) minus the limit.

usage: heat-replay.py [--every N] [--lat S] [--grid] trace...
"""
import argparse
import csv
import glob
import os
import re
import sys


def load_fast(p):
    T, Z, L = [], [], []
    for line in open(p):
        f = line.split()
        if len(f) < 7:
            continue
        T.append(float(f[0]))
        Z.append(max(float(x) for x in f[1:7]) / 1000)
        L.append(int(f[7]) if len(f) > 7 else 0)
    return T, Z, L


def load_harness(p):
    r = list(csv.DictReader(open(p), delimiter='\t'))
    T, Z = [], []
    for x in r:
        v = [float(x[f'gpu-{i}']) for i in range(6) if x.get(f'gpu-{i}')]
        if v:
            T.append(float(x['t_up']))
            Z.append(max(v) / 1000)
    return T, Z


def stop_time(trace_path, T, L):
    """uptime of the engine's heat stop in this trace (stderr line count >= the stop line), or None."""
    m = re.match(r'zt-(.+)-(\d{6})\.tsv$', os.path.basename(trace_path))
    if not m or not any(L):
        return None
    tid, hms = m.group(1), int(m.group(2))
    best = None
    for d in glob.glob('results/gpu-moe-session-g*-2026*'):
        for s in glob.glob(f'{d}/raw/{tid}-*/rep1/stderr.txt'):
            dh = int(d[-6:])
            if dh < hms and (best is None or dh > best[0]):
                best = (dh, s)
    if not best:
        return None
    for i, line in enumerate(open(best[1], errors='replace'), 1):
        if 'moe-hybrid: GPU zone' in line and ('inside GPU ubatch' in line or ' C after ' in line):
            for t, n in zip(T, L):
                if n >= i:
                    return t
    return None


def fire(rule, T, Z):
    kind = rule[0]
    if kind == 'single':
        L = rule[1]
        for t, z in zip(T, Z):
            if z >= L:
                return t
    elif kind == 'kofn':
        k, n, L = rule[1:]
        for i in range(len(Z)):
            if sum(z >= L for z in Z[max(0, i - n + 1):i + 1]) >= k:
                return T[i]
    elif kind == 'kin':
        W, k, L = rule[1:]
        hits = []
        for t, z in zip(T, Z):
            if z >= L:
                hits.append(t)
                if len([h for h in hits if t - h <= W + 1e-9]) >= k:
                    return t
    elif kind == 'mean':
        W, M = rule[1:]
        j = 0
        s = 0.0
        for i in range(len(Z)):
            s += Z[i]
            while T[i] - T[j] > W - 1e-9:
                s -= Z[j]
                j += 1
            if T[i] - T[0] >= W * 0.8 and s / (i - j + 1) >= M:
                return T[i]
    return None


def limit_of(rule):
    return rule[-1]


def name(rule):
    return '_'.join(str(x) for x in rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--every', type=int, default=1, help='use every N-th reading (2 ~ the 200-260 ms engine sampler)')
    ap.add_argument('--lat', type=float, default=0.7)
    ap.add_argument('--rule', action='append', default=[], help='e.g. "kofn 2 8 95", "single 95", "mean 1 88"')
    ap.add_argument('--summary', action='store_true', help='one line per rule: runs stopped by class (trace max >= 97 / <= 94 / between)')
    ap.add_argument('traces', nargs='+')
    a = ap.parse_args()
    rules = [tuple([r.split()[0]] + [float(x) if '.' in x else int(x) for x in r.split()[1:]]) for r in a.rule] or [('single', 95)]
    w = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    if not a.summary:
        w.writerow(['trace', 'rule', 'phase', 'max_c', 'first_ge97_s', 'engine_stop_s', 'fire_s', 'overshoot_c', 'verdict'])
    tally = {name(r): {'hot': [0, 0], 'cool': [0, 0], 'mid': [0, 0], 'ov': []} for r in rules}
    for p in a.traces:
        if p.endswith('samples.tsv'):
            T, Z = load_harness(p)
            L, ts = [0] * len(T), None
            label = '/'.join(p.split('/')[1:4:2])
        else:
            T, Z, L = load_fast(p)
            ts = stop_time(p, T, L)
            label = os.path.basename(p)
        if not T or max(Z) < 60:
            continue
        t0 = T[0]
        mx = max(Z)
        cls = 'hot' if mx >= 97 else 'cool' if mx <= 94 else 'mid'
        g97 = next((t for t, z in zip(T, Z) if z >= 97), None)
        for r in rules:
            for ph in range(a.every):
                TT, ZZ = T[ph::a.every], Z[ph::a.every]
                tf = fire(r, TT, ZZ)
                if tf is not None and ts is not None and tf > ts + 0.01:
                    v, ov = 'after-stop', ''
                elif tf is None:
                    v, ov = ('no-stop' if ts is None else 'no-stop-before-engine-stop'), ''
                else:
                    v = 'stop'
                    ov = '%+.1f' % (max(z for t, z in zip(T, Z) if tf <= t <= tf + a.lat) - limit_of(r))
                c = tally[name(r)]
                c[cls][1] += 1
                c[cls][0] += v == 'stop'
                if ov:
                    c['ov'].append(float(ov))
                f = lambda t: '' if t is None else '%.2f' % (t - t0)
                if not a.summary:
                    w.writerow([label, name(r), ph, '%.1f' % mx, f(g97), f(ts), f(tf), ov, v])
    if a.summary:
        w.writerow(['rule', 'hot>=97_stopped', 'cool<=94_stopped', 'mid_stopped', 'overshoot_min_max'])
        for k, c in tally.items():
            o = c['ov']
            w.writerow([k, '%d/%d' % tuple(c['hot']), '%d/%d' % tuple(c['cool']), '%d/%d' % tuple(c['mid']),
                        ('%+.1f..%+.1f' % (min(o), max(o))) if o else ''])

if __name__ == '__main__':
    main()
