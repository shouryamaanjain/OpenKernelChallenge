#!/usr/bin/env python3
"""bootstrap + half split for the best online-veto policies of online_fb.py (spans: per span; fresh/clip: per reply)."""
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/sources")
import common_copy as C  # noqa
import online_fb as O  # noqa

P, F = C.load()
sets = {"spans": [(r, "span", a) for r in P for a in C.spans_of(r)],
        "fresh": [(r, "fresh", r["n_out"]) for r in F], "clip": [(r, "clip", C.clip_len(r)) for r in F]}
rng = np.random.default_rng(7)
def per_unit(U, mk):
    return np.array([O.traverse(k, a, r, mk(r))[0] for r, k, a in U], dtype=float)
static = lambda rule: (lambda r: (lambda i, st, b=rule(r): bool(b[i])))
for lam, lo, vc in ((0.7, 0.5, "noagree"), (0.85, 0.5, "noagree"), (0.5, 0.4, "noagree"), (0.7, 0.5, "all")):
    O.LAM = lam
    mk = lambda r: O.policy(r, "veto", lo, 1.1, 1, "ewma", vc)
    out = []
    for nm, U in sets.items():
        Sb = per_unit(U, static(C.union_cons)); Sa = per_unit(U, mk)
        g = 100 * (Sb.sum() / Sa.sum() - 1)
        idx = rng.integers(0, len(U), size=(4000, len(U)))
        ci = np.percentile(100 * (Sb[idx].sum(1) / Sa[idx].sum(1) - 1), [2.5, 97.5])
        extra = ""
        if nm == "spans":
            h = np.array([u[0]["rid"] % 2 for u in U])
            extra = " halves " + "/".join(f"{100*(Sb[h==k].sum()/Sa[h==k].sum()-1):+.2f}" for k in (0, 1))
            extra += f" better {int((Sa<Sb).sum())} worse {int((Sa>Sb).sum())}"
        out.append(f"{nm} {g:+.2f}% [{ci[0]:+.2f},{ci[1]:+.2f}]{extra}")
    print(f"ewma{lam} veto lo {lo} {vc}: " + " | ".join(out))
