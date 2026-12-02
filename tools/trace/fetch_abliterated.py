#!/usr/bin/env python3
"""Parallel ranged download of the abliterated Q4_K GGUF (the single-stream hf/curl runs were ~1 MB/s).

  fetch_abliterated.py PART_FILE RESUME_OFFSET

PART_FILE is written sparsely at offsets; RESUME_OFFSET is the size of the contiguous prefix already
present (0 for a fresh file, which must exist, e.g. `touch`). Progress is only held in memory, so after an
interruption restart from the last known contiguous prefix (or 0). When it prints DONE, rename PART_FILE
to the .gguf name that tools/trace/abliterated.sh expects.
"""
import os, sys, threading, urllib.request, time, json
U="https://huggingface.co/huihui-ai/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-GGUF/resolve/main/Huihui-gemma-4-26B-A4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf"
P=sys.argv[1]; SIZE=16796015648; CH=8<<20; NT=12
have=int(sys.argv[2])
fd=os.open(P,os.O_WRONLY)
os.ftruncate(fd,SIZE)
start=have//CH*CH   # redo partial chunk
chunks=list(range(start,SIZE,CH)); lock=threading.Lock(); done=[0]; tot=[start]
def work():
    while True:
        with lock:
            if not chunks: return
            off=chunks.pop(0)
        end=min(off+CH,SIZE)-1
        for attempt in range(30):
            try:
                req=urllib.request.Request(U,headers={"Range":f"bytes={off}-{end}"})
                with urllib.request.urlopen(req,timeout=30) as r:
                    pos=off
                    while True:
                        b=r.read(1<<20)
                        if not b: break
                        os.pwrite(fd,b,pos); pos+=len(b)
                if pos==end+1: break
            except Exception as e:
                print("err",off,repr(e)[:80],flush=True)
                time.sleep(2)
        else:
            print("chunk failed",off,flush=True); os._exit(1)
        with lock: tot[0]+=end+1-off
ts=[threading.Thread(target=work) for _ in range(NT)]
[t.start() for t in ts]
t0=time.time()
while any(t.is_alive() for t in ts):
    time.sleep(10); print(f"{tot[0]/1e9:.2f} GB", flush=True)
print("DONE",flush=True)
