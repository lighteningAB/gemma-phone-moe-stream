#!/usr/bin/env python3
# table.py RUN... (logs/NAME without extension): per phase (MAPTEST begin/end marks; a reply is split at its first token) lowest MemAvailable, SwapFree,
# engine memory, major faults; token gaps; kills by lmkd; guard trips; engine process deaths
import csv,re,sys,gzip,os
def op(f): return open(f,errors='replace') if os.path.exists(f) else gzip.open(f+'.gz','rt',errors='replace')
for f in sys.argv[1:]:
    rows=[r for r in csv.DictReader(l for l in op(f+'.csv') if l[0]!='#') if r.get('battery_mc')]
    for r in rows:
        for k in r: r[k]=float(r[k])
    log=[l.rstrip('\n') for l in op(f+'.log')]; ep=lambda l:float(l.split()[0])*1e3
    print(f"== {f}: battery {rows[0]['battery_mc']/1e3:.0f}->{rows[-1]['battery_mc']/1e3:.0f} C, MemAvailable start {rows[0]['memavail_kb']/1e6:.2f} lowest {min(r['memavail_kb'] for r in rows):.0f} kB, engine pids {sorted({int(r['pid']) for r in rows if r['pid']})}")
    ph=[];open_={}
    for l in log:
        m=re.search(r'MAPTEST\s*: (begin|end) (\S+)',l)
        if m and m[1]=='begin': open_[m[2]]=ep(l); cur=m[2]
        elif m: ph.append((m[2],open_[m[2]],ep(l)))
    out=[]
    for n,a,b in ph:
        s=[ep(l) for l in log if a<=ep(l)<=b and re.search(r'job \d+ start ',l)]; t=[ep(l) for l in log if a<=ep(l)<=b and 'first token' in l]; d=[ep(l) for l in log if a<=ep(l)<=b and re.search(r'job \d+ (done|failed)',l)]
        if s and t and d: out+=[(n+':prompt',s[0],t[0]),(n+':reply',t[0],d[0])]
        else: out.append((n,a,b))
    for n,a,b in out:
        x=[r for r in rows if a<=r['epoch_ms']<=b]
        if not x: continue
        y=[r for r in x if r['pid']]; g=lambda k,fn:fn(r[k] for r in y)/1e6 if y else -1
        mf=(y[-1]['majflt']-y[0]['majflt']) if y else -1
        print(f"  {n:22s} {(b-a)/1e3:5.1f}s MemAvail low {min(r['memavail_kb'] for r in x)/1e6:5.2f} end {x[-1]['memavail_kb']/1e6:5.2f} | SwapFree low {min(r['swapfree_kb'] for r in x)/1e6:5.2f} | engine anon max {g('rss_anon_kb',max):.2f} end {y[-1]['rss_anon_kb']/1e6 if y else -1:.2f}, file max {g('rss_file_kb',max):.2f} min {g('rss_file_kb',min):.2f} end {y[-1]['rss_file_kb']/1e6 if y else -1:.2f}, swap {g('vmswap_kb',max):.2f} | majflt +{mf:.0f} | adj {sorted({int(r['oom_adj']) for r in y})}")
    for l in log:
        m=re.search(r'\[(\S+)\] token_ms=(.*)',l)
        if m:
            t=[int(v) for v in m[2].split(',') if v]; gp=[b-a for a,b in zip(t,t[1:])]
            if gp: q=sorted(gp); print(f"  tokens [{m[1]}]: {len(t)} pieces, first {t[0]} ms, gap median {q[len(q)//2]} p99 {q[int(len(q)*.99)]} max {q[-1]} ms (at piece {gp.index(q[-1])+1}); gaps >150 ms: {sum(v>150 for v in gp)}, >500 ms: {sum(v>500 for v in gp)}")
    s='\n'.join(log); nm={p:n for n,p in re.findall(r"Kill '([^']+)' \((\d+)\)",s)}
    for p,n in re.findall(r"am_proc_died\s*: \[\d+,(\d+),([^,]+),",s): nm.setdefault(p,n)
    k=[(m[1],m[2],m[3],m[4],m[5],next((n for n,a,b in ph if a<=ep(l)<=b),'between')) for l in log for m in [re.search(r"killinfo\s*: \[(\d+),(\d+),(-?\d+),(-?\d+),(\d+),",l)] if m]
    print(f"  lmkd kills: {len(k)}, {sum(int(x[4]) for x in k)/1e3:.0f} MB; adj<=200: {sum(int(x[2])<=200 for x in k)}" + ''.join(f"\n     {nm.get(p,'pid '+p)} adj {a} {int(r)/1e3:.0f} MB ({n})" for p,u,a,m,r,n in k))
    print(f"  engine died: {len(re.findall(r'am_proc_died.*dev.moeflash.engine',s))}, chat died: {len(re.findall(r'am_proc_died.*dev.moeflash.demo.chat',s))}, memory guard trips: {len(re.findall(r'E MoeEngine\s*: memory guard: MemAvail',s))}, sampler stops: {sum(l[0]=='#' for l in op(f+'.csv'))}")
