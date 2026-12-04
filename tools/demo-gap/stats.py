"""Paired statistics shared by the demo-gap scripts (standard library only)."""
import math, random


def wilson(x, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(b, c):
    """Exact two-sided McNemar (binomial) p on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b, c) + 1)) / 2 ** n)


def boot_ci(d, reps=10000, seed=7):
    """Percentile 95 % interval of the mean paired difference, resampling items."""
    n = len(d)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return (means[int(0.025 * reps)], means[int(0.975 * reps) - 1])


def sign_flip_p(d, reps=20000, seed=7):
    """Two-sided paired permutation (sign-flip) p for mean difference = 0."""
    n = len(d)
    obs = abs(sum(d))
    if n == 0 or obs == 0:
        return 1.0
    rng = random.Random(seed)
    hit = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(reps))
    return (hit + 1) / (reps + 1)


def paired_report(small, big, binary=False):
    """small, big: per-item scores in the same order (0/1 if binary, else any real score).
    diff = big - small. CI: paired bootstrap over items. p: exact McNemar if binary, sign-flip permutation otherwise."""
    n = len(small)
    d = [b - s for s, b in zip(small, big)]
    r = dict(n=n, small=sum(small) / n, big=sum(big) / n, diff=sum(d) / n, ci=list(boot_ci(d)),
             big_only=sum(1 for x in d if x > 0), small_only=sum(1 for x in d if x < 0))
    r["p"] = mcnemar(r["big_only"], r["small_only"]) if binary else sign_flip_p(d)
    r["test"] = "mcnemar-exact" if binary else "sign-flip-permutation"
    return r
