#!/usr/bin/env python3
"""Make a small random-weight qwen35moe GGUF (F16) for engine tests.

Takes the metadata and tensor shapes from the first ~25 MB of a real Qwen3.5/3.6 35B A3B GGUF, keeps the tokenizer and
every shape except the layer count and the expert count. The text it writes is noise; it exists so that streamed output
can be compared byte for byte with stock llama.cpp without the 20 GB model.

  curl -sL -r 0-25000000 -o head.bin <URL of a Qwen3.6-35B-A3B GGUF>
  python3 make_toy.py head.bin toy-f16.gguf [--layers 8] [--experts 32]      (needs numpy)
  llama-quantize toy-f16.gguf toy-q4_k_s.gguf Q4_K_S
"""
import argparse
import re
import struct

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("head"); ap.add_argument("out")
ap.add_argument("--layers", type=int, default=8)
ap.add_argument("--experts", type=int, default=32)
a = ap.parse_args()
b = open(a.head, "rb").read()
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
p = 4


def u(f):
    global p
    v = struct.unpack_from("<" + f, b, p)[0]
    p += struct.calcsize("<" + f)
    return v


def string():
    global p
    n = u("Q")
    v = b[p:p + n]
    p += n
    return v.decode("utf-8", "replace")


def skip(t):
    if t == 8:
        string()
    elif t == 9:
        e = u("I")
        for _ in range(u("Q")):
            skip(e)
    else:
        u(FMT[t])


assert b[:4] == b"GGUF"
version, n_tensors, n_kv = u("I"), u("Q"), u("Q")
kvs = []
for _ in range(n_kv):
    s = p
    key = string()
    t = u("I")
    v0 = p
    skip(t)
    raw = b[s:p]
    new = {"qwen35moe.block_count": a.layers, "qwen35moe.expert_count": a.experts, "general.file_type": 1}.get(key)
    if new is not None:
        assert t == 4, key
        raw = b[s:v0] + struct.pack("<I", new)
    kvs.append(raw)
tensors = []
for _ in range(n_tensors):
    name = string()
    dims = [u("Q") for _ in range(u("I"))]
    u("I"); u("Q")
    m = re.match(r"blk\.(\d+)\.", name)
    if m and int(m[1]) >= a.layers:
        continue
    if "_exps." in name or "ffn_gate_inp.weight" in name:
        dims[-1] = a.experts
    tensors.append((name, dims, 1 if len(dims) > 1 and "ffn_gate_inp" not in name and "conv1d" not in name else 0))

rng = np.random.default_rng(1)


def data(name, dims, ty):
    n = int(np.prod(dims))
    if "norm" in name:
        x = np.ones(n, np.float32)
    elif name.endswith("ssm_a"):
        x = np.log(rng.uniform(1, 16, n)).astype(np.float32)
    elif name.endswith("ssm_dt.bias"):
        x = rng.uniform(-4, -2, n).astype(np.float32)
    else:
        std = 0.25 if "conv1d" in name else 0.02
        x = rng.standard_normal(n, np.float32) * np.float32(std)
    return x.astype(np.float16 if ty == 1 else np.float32).tobytes()


def s8(s):
    return struct.pack("<Q", len(s)) + s.encode()


with open(a.out, "wb") as f:
    f.write(b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs)) + b"".join(kvs))
    off = 0
    for name, dims, ty in tensors:
        f.write(s8(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, ty, off))
        off += (int(np.prod(dims)) * (2 if ty == 1 else 4) + 31) // 32 * 32
    f.write(b"\0" * (-f.tell() % 32))
    for name, dims, ty in tensors:
        f.write(data(name, dims, ty))
        f.write(b"\0" * (-f.tell() % 32))
