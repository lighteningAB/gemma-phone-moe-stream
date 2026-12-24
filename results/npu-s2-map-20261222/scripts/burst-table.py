#!/usr/bin/env python3
# burst-table.py --check RUN | burst-table.py RUN... : validity and outcome of the fixed-amount bursts; rules in burst-plan.md; runs named F... follow burst-fast-plan.md
import csv,gzip,math,os,re,sys
def op(f): return open(f,errors='replace') if os.path.exists(f) else gzip.open(f+'.gz','rt',errors='replace')
def analyse(f):
    n=os.path.basename(f); t=op(f+'.txt').read(); log=[l.rstrip('\n') for l in op(f+'.log')]; ep=lambda l:float(l.split()[0])*1e3
    d=dict(run=n); m=re.search(r'build=(\S+) cond=(\S+) mib=(\d+) apk=(\S+)',t); d['build'],d['cond'],d['mib'],d['apk']=m[1],m[2],int(m[3]),m[4]; bad=[]
    m=re.search(r'before_load memavail_kb=(\d+) battery_mc=(\d+)',t); d['pre_avail'],d['temp']=int(m[1])/1e6,int(m[2])/1e3
    if d['pre_avail']<10 or d['temp']>38: bad.append('start state')
    st=[(float(a),float(s),int(h),int(av),int(fr)) for a,s,h,av,fr in re.findall(r'(\d+) burst: \+([\d.]+) s held (\d+) MiB avail (\d+) kB free (\d+) kB',t)]
    raw=list(op(f+'.csv')); rows=[r for r in csv.DictReader(l for l in raw if l[0]!='#') if r.get('battery_mc')]; stop=[l.strip() for l in raw if l[0]=='#']; d['stop']='; '.join(stop)
    if not st: d['bad']=['no burst']; return d
    a=st[0][0]; rel=re.search(r'(\d+) burst: RELEASE',t); full=re.search(r'burst: FULL \d+ MiB after (\d+) ms',t); b=(float(rel[1]) if rel else st[-1][0])+5000
    d['fill_ms']=int(full[1]) if full else -1; d['taken']=max(s[2] for s in st)
    if not rel and not stop: bad.append('burst did not finish')
    if not any(ep(l)<a and 'model loaded in' in l and 'dense on NPU' in l and (('mapped from the file' in l)==(d['build']=='new')) for l in log): bad.append('model not on the NPU, or wrong build')
    pre=[r for r in rows if float(r['epoch_ms'])<=a and r['oom_adj']!='-9999']; d['adj']=int(pre[-1]['oom_adj']) if pre else None
    d['avail0'],d['free0']=st[0][3]/1e6,st[0][4]/1e6; d['others0']=(re.search(r'adj>200: (\d*)',t) or [0,'?'])[1]
    js=[l for l in log if ep(l)<a and re.search(r'MoeEngine: job \d+ start',l)]; jd=[l for l in log if ep(l)<a and re.search(r'MoeEngine: job \d+ (done|failed|cancelled)',l)]; d['running']=len(js)-len(jd); foc=(re.search(r'mCurrentFocus=.*',t) or [''])[0]
    tag='[r'+n+']'; x=[l for l in log if tag+' token_ms=' in l]; sj=[l for l in log if tag+' job ' in l and l.endswith(' started')]; s0=[ep(l) for l in sj]; job=re.search(r'job (\d+) started',sj[0])[1] if sj else '-'; tk=[s0[0]+int(v) for v in x[0].split('token_ms=')[1].split(',') if v] if x and s0 else []
    d['tok0']=sum(v<=a for v in tk); gp=[(q-p) for p,q in zip(tk,tk[1:]) if q>=a]; d['gap']=max(gp) if gp else None
    if d['cond']=='idle':
        if js: bad.append('a job had run')
        if d['adj']!=200: bad.append(f"adj {d['adj']} not 200")
        if 'nothing.launcher' not in foc: bad.append('home screen not in front')
    else:
        if n[0]=='F' and d['adj']!=100: bad.append(f"adj {d['adj']} not 100")
        if d['running']!=1: bad.append('no single running job')
        if not 30<=d['tok0']<=80: bad.append(f"{d['tok0']} tokens at the start")
        if 'demo.chat' not in foc: bad.append('chat not in front')
        dn=[l for l in log if re.search(r'MoeEngine: job '+job+' (done|failed)',l)]; d['reply']='none'
        if dn: g=re.search(r'decode=(\d+) tok.*?([\d.]+) t/s',dn[0]); d['reply']=('complete ' if 'reason=length' in dn[0] or 'reason=end' in dn[0] else 'cut ')+(g[1] if g else str(len(tk)))
        else: d['reply']=f'cut {len(tk)}'
        an=[l.split('answer_b64=')[1] for l in log if tag+' answer_b64=' in l]; d['answer']=an[0] if an else ''
    win=lambda l:a<=ep(l)<=b
    k=[]; fp=None
    for l in log:
        m=re.search(r'nr_free_pages: (\d+) nr_inactive_file: (\d+) nr_active_file: (\d+)',l)
        if m: fp=(int(m[1])*4096/1e9,(int(m[2])+int(m[3]))*4096/1e9)
        m=re.search(r"lowmemorykiller: Kill '([^']+)' \((\d+)\), uid \d+, oom_score_adj (-?\d+) to free (\d+)kB rss, (\d+)kB swap; reason: (.*)",l)
        if m and win(l): k.append((ep(l),m[1],int(m[3]),int(m[4])/1e6,int(m[5])/1e6,m[6],fp))
    e=[q for q in k if q[1]=='dev.moeflash.engine']; o=[q for q in k if q[1]!='dev.moeflash.engine']; d['k_lo'],d['k_hi']=sum(q[2]<=200 for q in o),sum(q[2]>200 for q in o); d['k_adj']=sorted({q[2] for q in o if q[2]<=200}); d['reasons']=[q[5] for q in k]
    died=[ep(l) for l in log if win(l) and re.search(r'am_proc_died.*dev\.moeflash\.engine',l)]; tr=[ep(l) for l in log if win(l) and re.search(r'E MoeEngine\s*: memory guard: MemAvail',l)]
    d['kill']=bool(e or died); d['guard']=bool(tr); d['lost']=d['kill'] or d['guard']
    if e or died:
        tm=e[0][0] if e else died[0]; near=[s for s in st if s[0]<=tm][-1]; c=[r for r in rows if float(r['epoch_ms'])<=tm][-1]; late=tm>near[0]+500
        d.update(k_t=(tm-a)/1e3,k_adj_e=e[0][2] if e else None,k_av=(int(c['memavail_kb']) if late else near[3])/1e6,k_fr=(int(c['memfree_kb']) if late else near[4])/1e6,k_taken=near[2],k_why=e[0][5] if e else 'died without an lmkd line',k_rss=e[0][3] if e else None)
    if tr: d['g_t']=(tr[0]-a)/1e3
    w=[r for r in rows if a<=float(r['epoch_ms'])<=b]; d['low']=min([s[3] for s in st]+[int(r['memavail_kb']) for r in w])/1e6; d['low_free']=min([s[4] for s in st]+[int(r['memfree_kb']) for r in w])/1e6; d['bad']=bad; return d
def line(d):
    if 'lost' not in d: return f"{d['run']}: {d['bad']}"
    o='KILLED +%.2f s adj %s avail %.2f free %.2f GB taken %d MiB (%s)'%(d['k_t'],d['k_adj_e'],d['k_av'],d['k_fr'],d['k_taken'],d['k_why']) if d['kill'] else 'model kept'
    if d['guard']: o+=' GUARD +%.2f s'%d['g_t']
    return f"{d['run']}: {o}; start {d['temp']:.0f} C, adj {d['adj']}, avail {d['avail0']:.2f} free {d['free0']:.2f}, {d['others0']} apps adj>200; low avail {d['low']:.2f} free {d['low_free']:.2f}; fill {d['fill_ms']} ms {d['taken']} MiB; others killed <=200: {d['k_lo']} {d['k_adj']} >200: {d['k_hi']}" + (f"; {d['tok0']} tokens at start, reply {d['reply']}, longest gap {d['gap'] and round(d['gap'])} ms" if d['cond']=='reply' else '') + (f"; {d['stop']}" if d['stop'] else '')
C=math.comb
def fisher(a,n,b,m): # two-sided
    p=lambda x:C(n,x)*C(m,a+b-x)/C(n+m,a+b); q=p(a); return min(1,sum(p(x) for x in range(max(0,a+b-m),min(n,a+b)+1) if p(x)<=q*(1+1e-9)))
def cp(x,n): # Clopper-Pearson 95%
    cdf=lambda k,p:sum(C(n,i)*p**i*(1-p)**(n-i) for i in range(k+1))
    def bis(f):
        lo,hi=0,1
        for _ in range(60): mid=(lo+hi)/2; lo,hi=(mid,hi) if f(mid) else (lo,mid)
        return lo
    return (0 if x==0 else bis(lambda p:1-cdf(x-1,p)<.025)),(1 if x==n else bis(lambda p:cdf(x,p)>.025))
def newcombe(a,n,b,m): # 95% for a/n - b/m
    def w(x,n): z=1.96; p=x/n; c=(p+z*z/2/n)/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n); return c-h,c+h
    p,q=a/n,b/m; (l1,u1),(l2,u2)=w(a,n),w(b,m); return p-q-math.sqrt((p-l1)**2+(u2-q)**2),p-q+math.sqrt((u1-p)**2+(q-l2)**2)
if sys.argv[1]=='--check': d=analyse(sys.argv[2]); print(('INVALID ('+', '.join(d['bad'])+') ' if d['bad'] else 'VALID ')+line(d)); sys.exit()
ds=[analyse(f) for f in sys.argv[1:]]; ok=[d for d in ds if not d['bad']]
for d in ds: print(('INVALID ('+', '.join(d['bad'])+') ' if d['bad'] else '')+line(d))
print(); cells=[('idle',2560),('idle',4096),('reply',2560),('reply',4096)]; g=lambda b,cs,k:(sum(bool(d[k]) for d in ok if d['build']==b and (d['cond'],d['mib']) in cs),sum(1 for d in ok if d['build']==b and (d['cond'],d['mib']) in cs))
for name,k in [('LOST THE MODEL (kill or guard)','lost'),('killed by Android','kill'),('memory guard','guard')]:
    print(name)
    for lab,cs in [(f'{c} {m} MiB',[(c,m)]) for c,m in cells]+[('idle, pooled',cells[:2]),('reply, pooled',cells[2:]),('ALL POOLED',cells)]:
        (a,n),(b,m)=g('new',cs,k),g('base',cs,k)
        if n and m: x,y,z=cp(b,m),cp(a,n),newcombe(a,n,b,m); print(f"  {lab:18s} base {b}/{m} ({x[0]:.0%}..{x[1]:.0%})  new {a}/{n} ({y[0]:.0%}..{y[1]:.0%})  Fisher p={fisher(a,n,b,m):.3g}  difference new-base {a/n-b/m:+.0%} ({z[0]:+.0%}..{z[1]:+.0%})")
print('other apps killed, start state and lows (means per run)')
for c,m in cells:
    for b in ('base','new'):
        x=[d for d in ok if (d['build'],d['cond'],d['mib'])==(b,c,m)]; av=lambda k:sum(d[k] for d in x)/len(x)
        if x: print(f"  {c} {m} {b:4s}: n={len(x)} killed adj<=200 {sum(d['k_lo'] for d in x)}, >200 {sum(d['k_hi'] for d in x)}; start {av('temp'):.1f} C, avail {av('avail0'):.2f} free {av('free0'):.2f} GB; low avail {min(d['low'] for d in x):.2f}, low free {min(d['low_free'] for d in x):.2f}; fill {max(d['fill_ms'] for d in x)} ms max"+(f"; replies complete {sum(d['reply'].startswith('complete') for d in x)}, longest gap {max(d['gap'] or 0 for d in x):.0f} ms" if c=='reply' else '')+f"; stops {sum(bool(d['stop']) for d in x)}")
an={b:{d['answer'] for d in ok if d.get('reply','').startswith('complete') and d['build']==b} for b in ('base','new')}; print('different complete reply texts: base',len(an['base']),'new',len(an['new']),'both builds together',len(an['base']|an['new']))
