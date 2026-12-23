#!/usr/bin/env python3
# burst-pids.py RUN... : second source for "the engine survived": its process id and memory in the sampler's file, from burst start to 5 s after the release
# (not from the phone log, which can lose lines). Also: runs in which Android killed another process at the engine's own adj or lower.
import csv,gzip,os,re,sys,collections
op=lambda f:open(f,errors='replace') if os.path.exists(f) else gzip.open(f+'.gz','rt',errors='replace')
c=collections.defaultdict(lambda:[0,0,0,0])
for f in sys.argv[1:]:
    t=op(f+'.txt').read(); a=float(re.search(r'(\d+) burst: START',t)[1]); e=float(re.search(r'(\d+) burst: RELEASE',t)[1])+5000; b,k,m=re.search(r'build=(\S+) cond=(\S+) mib=(\d+)',t).groups()
    R=[r for r in csv.DictReader(l for l in op(f+'.csv') if l[0]!='#') if r.get('battery_mc')]; pre=[r for r in R if float(r['epoch_ms'])<=a][-1]; w=[r for r in R if a<=float(r['epoch_ms'])<=e]; adj=int(pre['oom_adj'])
    same=all(r['pid']==pre['pid'] for r in w); x=[int(r['rss_anon_kb'])+int(r['rss_file_kb'])+int(r['vmswap_kb']) for r in w if int(r['rss_anon_kb'])>=0]; unl=b=='base' and same and x[-1]<1.5e6
    ks=[int(q[1]) for l in op(f+'.log') for q in [re.search(r'lowmemorykiller: Kill.*oom_score_adj (-?\d+)',l)] if q and a<=float(l.split()[0])*1e3<=e and 'dev.moeflash.engine' not in l]
    d=c[(b,k,m)]; d[0]+=1; d[1]+=not same; d[2]+=unl; d[3]+=any(q<=adj for q in ks)
    if not same or unl: print(os.path.basename(f),'pid changed' if not same else f'private copy gone: {x[0]/1e6:.2f} -> {x[-1]/1e6:.2f} GB')
print('build cond MiB: runs, engine process changed, base model gone from memory, runs with another process killed at the engine\'s adj or lower')
for k,v in sorted(c.items()): print(' ',*k,v)
