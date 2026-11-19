#!/usr/bin/env python3
"""literature points for the consensus gate's class cutoffs, judged on assistant spans / fresh / clip (sequential)."""
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/sources")
import common_copy as C  # noqa
import online_fb as O  # noqa
P, F = C.load()
sets = {"spans": [(r, "span", a) for r in P for a in C.spans_of(r)],
        "fresh": [(r, "fresh", r["n_out"]) for r in F], "clip": [(r, "clip", C.clip_len(r)) for r in F]}
static = lambda rule: (lambda r: (lambda i, st, b=rule(r): bool(b[i])))
def per_unit(U, rule):
    return np.array([O.traverse(k, a, r, static(rule)(r))[0] for r, k, a in U], dtype=float)
base = {nm: per_unit(U, C.union_cons) for nm, U in sets.items()}
uni = {nm: per_unit(U, C.union) for nm, U in sets.items()}
def mkrule(ta, td, tu, ta7=None, pos=None):
    def f(r):
        a, g, m = r["agree"], r["g2"], r["m"]
        pf = C.window1(r["pw"], a)
        t = np.where(g > a, ta, np.where(g == -1, tu, td))
        if ta7 is not None:
            t = np.where(g >= 7, ta7, t)
        if pos is not None:  # extra cutoff for a fork at slot 0
            t = np.where((a == 0) & (g <= a), np.minimum(t, pos), t)
        fk = (a < 7) & (m >= 3) & (m + a >= 5) & (pf < t)
        return C.gate(r) | fk
    return f
rng = np.random.default_rng(3)
rows = []
for ta in (0.99, 0.999, 2.0):
    for ta7 in (None, 2.0):
        for td in (0.3, 0.5, 0.7):
            for tu in (0.9, 0.95, 0.98):
                for pos in (None, 0.8, 0.9):
                    rule = mkrule(ta, td, tu, ta7, pos)
                    out = []
                    for nm, U in sets.items():
                        S = per_unit(U, rule)
                        out.append((100 * (base[nm].sum() / S.sum() - 1), 100 * (uni[nm].sum() / S.sum() - 1), S))
                    rows.append((out[0][0], f"ta {ta:<5} ta7 {str(ta7):<4} td {td} tu {tu} pos0 {str(pos):<4}", out))
rows.sort(key=lambda x: -x[0])
print("v union_cons(0.999/0.5/0.95) [v union q26] : spans / fresh / clip")
for _, tag, out in rows[:25]:
    print(f"  {tag} | " + " / ".join(f"{u:+5.2f} [{n:+5.2f}]" for u, n, _ in out))
print("literature points:")
for tag, rule in (("Arctic: agree-all-7 unconditional", mkrule(0.999, 0.5, 0.95, 2.0)),
                  ("agree-past-fork unconditional", mkrule(2.0, 0.5, 0.95)),
                  ("SuffixDecoding counts: agree 2.0 / split 0.5 / unique 0.9", mkrule(2.0, 0.5, 0.9))):
    out = []
    for nm, U in sets.items():
        S = per_unit(U, rule); Sb = base[nm]
        idx = rng.integers(0, len(U), size=(4000, len(U)))
        ci = np.percentile(100 * (Sb[idx].sum(1) / S[idx].sum(1) - 1), [2.5, 97.5])
        out.append(f"{nm} {100*(Sb.sum()/S.sum()-1):+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] (v q26 {100*(uni[nm].sum()/S.sum()-1):+.2f})")
    print(f"  {tag}: " + " | ".join(out))
