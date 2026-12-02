"""Fast numpy loader for --moe-trace files (format: engine/moe-flash/moe-trace.h; see read_trace.py).

load(path) -> Trace with
  .gen_ids    int16 [L, T, k]   generated tokens (single-row ubatches after the prompt), in order
  .gen_w      float32 [L, T, k]
  .prompt     list over layers of (pos, ids, w) sorted by position (the last layer only has the
              rows whose outputs are needed, so it is much shorter)
The warmup ubatch 0 is dropped the same way read_trace.py does.
"""
import gzip
import struct
from dataclasses import dataclass

import numpy as np

HEADER = struct.Struct("<8s6I")


@dataclass
class Trace:
    n_layer: int
    n_expert: int
    k: int
    gen_ids: np.ndarray
    gen_w: np.ndarray
    prompt: list
    n_prompt_tokens: int


def _open(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def load(path):
    with _open(path) as f:
        data = f.read()
    magic, version, L, E, k, rec_size, _ = HEADER.unpack_from(data, 0)
    assert magic == b"MOETRACE" and version == 1
    dt = np.dtype([("ubatch", "<u4"), ("row", "<u4"), ("n_rows", "<u4"), ("pos", "<i4"), ("layer", "<u4"),
                   ("ids", "<i4", (k,)), ("w", "<f4", (k,))])
    assert dt.itemsize == rec_size
    n = (len(data) - HEADER.size) // rec_size
    r = np.frombuffer(data, dtype=dt, count=n, offset=HEADER.size)
    if n and r["ubatch"][0] == 0 and np.any((r["ubatch"] > 0) & (r["pos"] == 0)):
        r = r[r["ubatch"] != 0]
    multi = r["n_rows"] > 1
    last_prompt_ub = r["ubatch"][multi].max() if multi.any() else -1
    gen = (~multi) & (r["ubatch"] > last_prompt_ub)
    prompt = []
    for l in range(L):
        p = r[(r["layer"] == l) & ~gen]
        p = p[np.argsort(p["pos"], kind="stable")]
        prompt.append((p["pos"].copy(), p["ids"].astype(np.int16), p["w"].copy()))
    g = r[gen]
    T = int((g["layer"] == 0).sum())
    gi = np.zeros((L, T, k), np.int16)
    gw = np.zeros((L, T, k), np.float32)
    for l in range(L):
        x = g[g["layer"] == l]
        x = x[np.argsort(x["ubatch"], kind="stable")]
        gi[l] = x["ids"]
        gw[l] = x["w"]
    return Trace(L, E, k, gi, gw, prompt, len(prompt[0][0]))
