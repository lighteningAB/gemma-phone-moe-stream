# engine-kills.py (run it in logs/): every engine kill and guard trip of the first round: phase, was a job running, available and free memory, amount held
import re,gzip,glob,csv,os
def op(f): return gzip.open(f+'.gz','rt',errors='replace') if os.path.exists(f+'.gz') else open(f,errors='replace')
ep=lambda l:float(l.split()[0])
for d in ('squeeze','burst10g','background','same','ramp','pressure','cold'):
  for f in sorted({x.split('.')[0] for x in glob.glob(d+'/*.log*')}):
    log=[l for l in op(f+'.log') if not 'adbd' in l]; rows=[r for r in csv.DictReader(l for l in op(f+'.csv') if l[0]!='#') if r.get('battery_mc')]
    txt=op(f+'.txt').read()+(op(f+'.ramps').read() if os.path.exists(f+'.ramps') or os.path.exists(f+'.ramps.gz') else '')
    held=[(float(a)/1e3,int(h)) for a,h in re.findall(r'(\d{13}) ramp: .*? held (\d+) MiB',txt)]
    phase='-'; run=0; last=None
    print('==',f)
    for l in log:
        m=re.search(r'MAPTEST\s*: (begin|end) (\S+)',l)
        if m: phase=m[2] if m[1]=='begin' else 'after '+m[2]; last=ep(l)
        if m and m[1]=='begin' and re.match('burst|slow|take|ramp|idle',m[2]): print(f"   {m[2]}: job running at start: {'YES' if run else 'no'}")
        if re.search(r'MoeEngine: job \d+ start',l): run+=1
        if re.search(r'MoeEngine: job \d+ (done|failed)',l): run=max(0,run-1)
        m=re.search(r"Kill 'dev.moeflash.engine' \((\d+)\).*oom_score_adj (\d+) to free (\d+)kB rss.*reason: (.*)",l); g=re.search(r'E MoeEngine\s*: memory guard: MemAvail',l)
        if m or g:
            t=ep(l); r=[x for x in rows if float(x['epoch_ms'])/1e3<=t]; p=r[-1]; k=max(0,len(r)-15); mx=max(int(x['memavail_kb']) for x in r[k:])/1e6; h=[b for a,b in held if a<=t]
            print(f"   >>> {'KILL adj '+m[2]+' rss %.2f'%(int(m[3])/1e6)+' '+m[4] if m else 'GUARD'} | in {phase} +{t-last:.1f}s, job running {run} | avail {int(p['memavail_kb'])/1e6:.2f} (3 s max {mx:.2f}) free {int(p['memfree_kb'])/1e6:.2f} GB held {h[-1] if h and phase[:5]!='after' else '?'} MiB; anon {int(p['rss_anon_kb'])/1e6:.2f} file {int(p['rss_file_kb'])/1e6:.2f}")
            if m: run=0
