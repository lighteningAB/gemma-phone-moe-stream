"""Per-layer expert slot-cache simulators.

Every simulator takes seq: int array [T, k] (the experts one layer selects per generated token) and
n: slots for that layer, and returns misses per token (int array [T]). Semantics shared by all:
  1. experts of token t that are resident are hits (and are touched),
  2. the others are loaded (misses) into slots,
  3. if more than n are resident, the policy evicts down to n (it may evict something loaded for the
     current token; that expert has by then been used, so it is only a lost reuse opportunity).
Experts are demand-fetched; there is no prefetch in these numbers.
"""
from collections import OrderedDict

import numpy as np


def lru(seq, n):
    cache = OrderedDict()
    out = np.zeros(len(seq), np.int32)
    for t, row in enumerate(seq.tolist()):
        m = 0
        for e in row:
            if e in cache:
                cache.move_to_end(e)
            else:
                m += 1
                cache[e] = None
        while len(cache) > n:
            cache.popitem(last=False)
        out[t] = m
    return out


def lfu(seq, n, aging_every=0):
    """Evict the resident expert with the lowest request count (history includes evicted periods).
    aging_every>0: all counts are halved every that many tokens. Ties broken by least recent use."""
    cache = {}  # expert -> last-use time
    cnt = {}
    out = np.zeros(len(seq), np.int32)
    for t, row in enumerate(seq.tolist()):
        if aging_every and t and t % aging_every == 0:
            for e in cnt:
                cnt[e] *= 0.5
        m = 0
        for e in row:
            cnt[e] = cnt.get(e, 0.0) + 1.0
            if e not in cache:
                m += 1
            cache[e] = t
        if len(cache) > n:
            victims = sorted(cache, key=lambda e: (cnt[e], cache[e]))[: len(cache) - n]
            for e in victims:
                del cache[e]
        out[t] = m
    return out


def pinned(seq, n, hot):
    """Static: the first n experts of the ranked list `hot` stay resident; nothing else is cached."""
    s = set(int(e) for e in hot[:n])
    return np.array([sum(1 for e in row if e not in s) for row in seq.tolist()], np.int32)


def pinned_lru(seq, n, hot, frac=0.5):
    """Hybrid: floor(frac*n) slots pinned to `hot`, the rest an LRU over everything else."""
    npin = int(frac * n)
    s = set(int(e) for e in hot[:npin])
    cache = OrderedDict()
    out = np.zeros(len(seq), np.int32)
    for t, row in enumerate(seq.tolist()):
        m = 0
        for e in row:
            if e in s:
                continue
            if e in cache:
                cache.move_to_end(e)
            else:
                m += 1
                cache[e] = None
        while len(cache) > n - npin:
            cache.popitem(last=False)
        out[t] = m
    return out


def belady(seq, n):
    """Optimal offline (evict the resident expert whose next use is furthest away; bypass allowed)."""
    T = len(seq)
    rows = seq.tolist()
    INF = 1 << 30
    nxt = [None] * T
    last = {}
    for t in range(T - 1, -1, -1):
        nxt[t] = [last.get(e, INF) for e in rows[t]]
        for e in rows[t]:
            last[e] = t
    cache = {}  # expert -> next use time
    out = np.zeros(T, np.int32)
    for t in range(T):
        m = 0
        for e, nu in zip(rows[t], nxt[t]):
            if e not in cache:
                m += 1
            cache[e] = nu
        if len(cache) > n:
            order = sorted(cache, key=cache.get, reverse=True)[: len(cache) - n]
            for e in order:
                del cache[e]
        out[t] = m
    return out


def global_lru(seqs, n_per_layer):
    """One pool of L*n slots shared by all layers. seqs: [L, T, k]. Returns misses [L, T]."""
    L, T, _ = seqs.shape
    cap = L * n_per_layer
    cache = OrderedDict()
    out = np.zeros((L, T), np.int32)
    rows = seqs.tolist()
    for t in range(T):
        for l in range(L):
            m = 0
            for e in rows[l][t]:
                key = (l, e)
                if key in cache:
                    cache.move_to_end(key)
                else:
                    m += 1
                    cache[key] = None
            while len(cache) > cap:
                cache.popitem(last=False)
            out[l, t] = m
    return out


def lru_state_iter(seq, n):
    """Yield (t, resident_set_before_token_t) while running LRU; caller consumes in lockstep."""
    cache = OrderedDict()
    for t, row in enumerate(seq.tolist()):
        yield t, cache
        for e in row:
            if e in cache:
                cache.move_to_end(e)
            else:
                cache[e] = None
        while len(cache) > n:
            cache.popitem(last=False)
