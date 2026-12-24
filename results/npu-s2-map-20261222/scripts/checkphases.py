#!/usr/bin/env python3
# checkphases.py RUN... : the first-load check split at "NPU part starts": lmkd kills and lowest MemAvailable in the CPU part and the NPU part, and the
# engine's private memory just before the NPU load (small = the CPU copy is gone, never both)
import re,csv,sys
for f in sys.argv[1:]:
    L=open(f+'.log',errors='replace').read().split('\n'); ep=lambda l:float(l.split()[0])*1e3; at=lambda s:next((ep(l) for l in L if s in l),None)
    t0,tn=at('begin load-check'),at('pending record written'); te=at('NPU check PASS') or at('end load-check')
    if not tn: print(f, 'no NPU part'); continue
    k=[ep(l) for l in L if 'killinfo' in l]; r=[x for x in csv.DictReader(l for l in open(f+'.csv') if l[0]!='#') if x.get('battery_mc')]
    lo=lambda a,b,key,fn:fn(int(x[key]) for x in r if a<=float(x['epoch_ms'])<=b)/1e6
    print(f"{f.split('/')[-1]}: CPU part {(tn-t0)/1e3:.1f}s, {sum(t0<=x<tn for x in k)} kills, MemAvailable low {lo(t0,tn,'memavail_kb',min):.2f}, engine anon max {lo(t0,tn,'rss_anon_kb',max):.2f} | "
          f"between the copies anon {lo(tn,tn+400,'rss_anon_kb',min):.2f} file {lo(tn,tn+400,'rss_file_kb',min):.2f} | NPU part {(te-tn)/1e3:.1f}s, {sum(tn<=x<=te for x in k)} kills, MemAvailable low {lo(tn,te,'memavail_kb',min):.2f}, engine anon max {lo(tn,te,'rss_anon_kb',max):.2f}")
