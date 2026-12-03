#!/usr/bin/env python3
"""Pure-python GGUF header reader for the expert-precision experiment (no numpy).

  python3 tools/quality/precision_gguf.py FILE.gguf [--json OUT]

Prints, per (core | expert, ggml type), tensor count, bytes and bits per weight, and the bytes one routed expert
occupies summed over its FFN tensors in one layer (what the engine reads for one pool slot). Expert tensors are the
ones the engine streams: names containing "ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps" or "ffn_down_exps"
with a ".weight" suffix (engine/moe-flash/moe-flash-model.cpp).
"""
import collections, json, os, struct, sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
         29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0"}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def is_expert(name):
    return name.endswith(".weight") and any(s in name for s in ("ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"))


def read(path):
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    def s():
        return f.read(rd("Q")[0]).decode("utf-8", "replace")
    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et, n = rd("IQ")
            if et in SCALAR:
                sz = struct.calcsize(SCALAR[et])
                if n > 64:
                    f.seek(n * sz, 1)
                    return f"<{n} items>"
                return list(rd(f"{n}{SCALAR[et]}"))
            v = [val(et) for _ in range(n)]
            return v if n <= 64 else f"<{n} items>"
        return rd(SCALAR[t])[0]
    magic, ver, nt, nkv = rd("4sIQQ")
    assert magic == b"GGUF", magic
    kv = {}
    for _ in range(nkv):
        k = s()
        kv[k] = val(rd("I")[0])
    tens = []
    for _ in range(nt):
        name = s()
        nd = rd("I")[0]
        dims = list(rd(f"{nd}Q"))
        typ, off = rd("IQ")
        tens.append(dict(name=name, dims=dims, type=TYPES.get(typ, str(typ)), offset=off))
    align = kv.get("general.alignment", 32)
    data0 = (f.tell() + align - 1) // align * align
    size = os.path.getsize(path)
    order = sorted(tens, key=lambda t: t["offset"])
    for a, b in zip(order, order[1:] + [dict(offset=size - data0)]):
        a["bytes"] = b["offset"] - a["offset"]  # includes alignment padding (< 32 bytes)
        n = 1
        for d in a["dims"]:
            n *= d
        a["elems"] = n
    return kv, tens, size


def summary(path):
    kv, tens, size = read(path)
    by = collections.OrderedDict()
    per_layer = collections.defaultdict(int)
    n_exp = None
    for t in tens:
        e = is_expert(t["name"])
        k = ("expert " if e else "core ") + t["type"]
        c = by.setdefault(k, [0, 0, 0])
        c[0] += 1; c[1] += t["bytes"]; c[2] += t["elems"]
        if e:
            per_layer[t["name"].split(".")[1]] += t["bytes"]
            n_exp = t["dims"][-1]
    eb = sum(v[1] for k, v in by.items() if k.startswith("expert"))
    ee = sum(v[2] for k, v in by.items() if k.startswith("expert"))
    n_layers = len(per_layer)
    out = dict(file=path, file_bytes=size, groups={k: dict(n=v[0], bytes=v[1], elems=v[2], bpw=8 * v[1] / v[2]) for k, v in by.items()},
               expert_bytes=eb, core_bytes=size - eb, expert_bpw=8 * eb / ee if ee else None, n_expert=n_exp,
               expert_layers=n_layers, bytes_per_expert=eb / n_layers / n_exp if n_layers else None,
               expert_tensors_blk0=[t for t in tens if is_expert(t["name"]) and t["name"].startswith("blk.0.")],
               kv={k: v for k, v in kv.items() if any(s in k for s in ("expert", "file_type", "block_count", "general.name", "quantiz"))})
    if out["bytes_per_expert"]:
        out["experts_per_gib"] = 2 ** 30 / out["bytes_per_expert"]
    return out


if __name__ == "__main__":
    o = summary(sys.argv[1])
    if "--json" in sys.argv:
        json.dump(o, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
    for k, v in o["groups"].items():
        print(f"{k:16s} n={v['n']:4d} {v['bytes']/1e9:8.3f} GB  {v['bpw']:.3f} bpw")
    for t in o["expert_tensors_blk0"]:
        print("  ", t["name"], t["type"], t["dims"], t["bytes"])
    print(f"file {o['file_bytes']/1e9:.3f} GB, core {o['core_bytes']/1e9:.3f} GB, experts {o['expert_bytes']/1e9:.3f} GB "
          f"({o['expert_bpw']:.3f} bpw), {o['expert_layers']} layers x {o['n_expert']} experts, "
          f"{o['bytes_per_expert']/2**20:.3f} MiB per expert, {o['experts_per_gib']:.1f} experts per GiB")
    print(o["kv"])
