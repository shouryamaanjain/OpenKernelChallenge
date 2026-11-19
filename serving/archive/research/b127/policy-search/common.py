"""policy-search common: load features, spans, sequential replay, baseline rules, bootstrap."""
import pickle
import numpy as np

FEAT = "/home/ubuntu/okc-work/serving/research/b127/policy-search/feat.pkl"
START, ASSIST, MSG, EOT, EOM = 200022, 140680, 200023, 200008, 200007
CAPSPAN = 220
import os
SPAN_MODE = os.environ.get("SPAN_MODE", "S0")


def load():
    with open(FEAT, "rb") as fh:
        R = pickle.load(fh)
    P = [r for r in R if r["kind"] == "prompt"]
    F = [r for r in R if r["kind"] == "fresh"]
    for i, r in enumerate(P):
        r["half"] = i % 2
        r["rid"] = i
    return P, F


def spans_of(r, end_incl=True):
    """assistant spans fully covered by dumped valid anchors: list of (k0, n) where k0 = row index of the anchor
    just before the span's first token and n = span length in tokens (capped at 220)."""
    seq, pos = r["seq"], r["pos"]
    lo, hi = int(pos[0]), int(pos[-1])
    out = []
    t = np.nonzero((seq[:-1] == START) & (seq[1:] == ASSIST))[0]
    for ts in t:
        u = int(ts) + 2
        while u < len(seq) and seq[u] not in (MSG, EOT, EOM, START):
            u += 1
        if u >= len(seq) or seq[u] != MSG:
            continue
        s = int(ts)  # span = <start> assistant [header] <msg> ... end token (reproduces 76 spans / 5,903 tokens / 1,347 walk steps)
        e = u + 1
        while e < len(seq) and seq[e] not in (EOT, EOM):
            e += 1
        if e >= len(seq):
            continue
        n = (e - s + 1) if end_incl else (e - s)
        n = min(n, CAPSPAN)
        a0, a1 = s - 1, s - 1 + n - 1  # anchors needed
        if a0 < lo or a1 > hi:
            continue
        k0 = a0 - lo
        if not r["valid"][k0:k0 + n].all():
            continue
        if SPAN_MODE == "S2":  # serving-faithful: <start> assistant are prompt tokens; first anchor = `assistant`
            k0, n = k0 + 2, n - 2
        elif SPAN_MODE == "S3":  # content only: first anchor = <msg>
            k0, n = k0 + (u + 1 - s), n - (u + 1 - s)
        out.append((k0, n))
    return out


def seq_span(acc, k0, n):
    """start at anchor row k0; advance 1 + acc until n tokens are committed; returns steps, visited rows."""
    p, steps, vis = 0, 0, []
    while p < n:
        vis.append(k0 + p)
        steps += 1
        p += 1 + int(acc[k0 + p])
    return steps, vis


def seq_prompt(acc, valid):
    p, steps, toks, vis = 0, 0, 0, []
    n = len(acc)
    while p < n and valid[p]:
        vis.append(p); steps += 1; toks += 1 + int(acc[p]); p += 1 + int(acc[p])
    return steps, toks, vis


def seq_fresh(acc, n_out):
    p, steps, vis = 0, 0, []
    while p < n_out - 1:
        vis.append(p); steps += 1; p += 1 + int(acc[p])
    return steps, n_out, vis


def clip_len(r):
    seq, L = r["seq"], r["prompt_len"]
    out = seq[L:]
    e = np.nonzero((out == EOT) | (out == EOM))[0]
    return int(e[0]) + 1 if len(e) else len(out)


# ---------------- rules ----------------
def window1(pw, a):
    N = len(a)
    return np.where(a < 7, pw[np.arange(N), np.minimum(a, 6)], 1.0)


def gate(r, N=12, tau=0.7):
    return (r["m"] >= N) & (np.prod(r["pw"][:, :3], axis=1) < tau)


def fork(r, N=5, tau=0.95):
    a = r["agree"]
    return (a < 7) & (r["m"] >= 3) & (r["m"] + a >= N) & (window1(r["pw"], a) < tau)


def union(r):
    return gate(r) | fork(r)


def cons_tau(r, ta=0.999, td=0.5, tu=0.95):
    a, g = r["agree"], r["g2"]
    return np.where(g > a, ta, np.where(g == -1, tu, td))


def union_cons(r):
    a = r["agree"]
    pf = window1(r["pw"], a)
    fk = (a < 7) & (r["m"] >= 3) & (r["m"] + a >= 5) & (pf < cons_tau(r))
    return gate(r) | fk


def walk_only(r):
    return np.zeros(len(r["m"]), dtype=bool)


def hind(r):
    return r["chain"] > r["walk"]


# ---------------- evaluation ----------------
class Units:
    """evaluation units for one set: list of (record, kind, args). steps(rule) -> array of steps per unit, tokens per unit."""

    def __init__(self, recs, mode, first50=None):
        self.units = []
        for r in recs:
            if mode == "span":
                for k0, n in spans_of(r):
                    if first50 == "first":
                        self.units.append((r, "spanf", (k0, n, 50)))
                    elif first50 == "later":
                        self.units.append((r, "spanl", (k0, n, 50)))
                    else:
                        self.units.append((r, "span", (k0, n)))
            elif mode == "pooled":
                self.units.append((r, "pooled", None))
            elif mode == "fresh":
                self.units.append((r, "fresh", r["n_out"]))
            elif mode == "clip":
                self.units.append((r, "clip", clip_len(r)))
        self.rid = np.array([u[0]["rid"] if "rid" in u[0] else -1 for u in self.units])

    def run(self, accf):
        """accf(r) -> acc array per anchor. returns (steps, tokens, visited list) per unit."""
        cache = {}
        S, T, V = [], [], []
        for r, kind, arg in self.units:
            key = id(r)
            if key not in cache:
                cache[key] = accf(r)
            acc = cache[key]
            if kind == "span":
                s, v = seq_span(acc, *arg); t = arg[1]
            elif kind in ("spanf", "spanl"):
                k0, n, cut = arg
                s_all, v_all = seq_span(acc, k0, n)
                # charge each verify where it starts (row offset < cut -> first part)
                if kind == "spanf":
                    v = [x for x in v_all if x - k0 < cut]; t = min(n, cut)
                else:
                    v = [x for x in v_all if x - k0 >= cut]; t = max(0, n - cut)
                s = len(v)
            elif kind == "pooled":
                s, t, v = seq_prompt(acc, r["valid"])
            else:
                s, t, v = seq_fresh(acc, arg)
            S.append(s); T.append(t); V.append(v)
        return np.array(S, dtype=np.float64), np.array(T, dtype=np.float64), V


def acc_of(rule):
    def f(r):
        return np.where(rule(r), r["chain"], r["walk"])
    return f


def tps(S, T):
    return T.sum() / S.sum()


def gain_v(Sa, Sb):
    """tokens per step gain of a over b (same tokens) in %"""
    return 100 * (Sb.sum() / Sa.sum() - 1)


_rng = np.random.default_rng(12345)


def boot(Sa, Sb, groups=None, n=4000):
    """paired bootstrap of the gain of a over b; resample units (or groups of units)."""
    if groups is None:
        idx = _rng.integers(0, len(Sa), size=(n, len(Sa)))
        v = 100 * (Sb[idx].sum(1) / Sa[idx].sum(1) - 1)
    else:
        ug = np.unique(groups)
        ga = np.array([Sa[groups == g].sum() for g in ug]); gb = np.array([Sb[groups == g].sum() for g in ug])
        idx = _rng.integers(0, len(ug), size=(n, len(ug)))
        v = 100 * (gb[idx].sum(1) / ga[idx].sum(1) - 1)
    return np.percentile(v, [2.5, 97.5])
