#!/usr/bin/env python3
"""b127 predictions: per-unit verify steps (walk / armed / union = PL9q26 / consensus = PL9q27) on the replay sets,
with paired bootstrap of the tokens-per-step gain g = steps_walk / steps_rule - 1. CPU only, read-only inputs
(features.pkl of research/b127/consensus-ref). Writes evidence.json + prints a table.
    cd /home/ubuntu/okc-work/serving && python3 research/b127/predictions/evidence.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/consensus-ref")
import consensus as C  # noqa: E402
import spans as SP  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261119)
P, F = C.load_cached()
byname = {r["name"]: r for r in P}
fresh = {r["name"]: r for r in F}
RULES = {
    "walk": lambda r: np.zeros(len(r["m"]), bool),
    "armed": lambda r: C.rule_use(r, fork_on=False),
    "union": lambda r: C.rule_use(r),
    "cons": lambda r: C.rule_use(r, 0.999, 0.5),
}
acc = {}
for nm, fn in RULES.items():
    for r in P + F:
        u = fn(r)
        acc[(nm, id(r))] = (u, np.where(u, r["chain"], r["walk"]))

sets = {}
sp0 = SP.prompt_spans()
sets["S0 spans (team def)"] = [(byname[s["name"]], ("span", s["k0"], s["L"]), s["rec"]) for s in sp0]
sets["S2 spans (serving start)"] = [(byname[s["name"]], ("span", s["k0"] + 2, s["L"] - 2), s["rec"]) for s in sp0]
spc = SP.prompt_spans(mode="content")
sets["S3 spans (content only)"] = [(byname[s["name"]], ("span", s["k0"], s["L"]), s["rec"]) for s in spc]
cl = SP.fresh_clip_lengths()
sets["fresh clipped"] = [(fresh[n], ("clip", L), n) for n, L in cl.items()]
sets["fresh unclipped"] = [(r, ("fresh", r["n_out"]), r["name"]) for r in F]


def run(units, nm):
    out = []
    for r, sc, _ in units:
        u, a = acc[(nm, id(r))]
        if sc[0] == "span":
            s, t, vis = SP.seq_span(a, sc[1], sc[2])
        elif sc[0] == "clip":
            s, t, vis = SP.seq_clip(a, sc[1])
        else:
            s, t, vis = C.seq_fresh(a, sc[1])
        out.append((s, t, int(u[np.array(vis, dtype=np.int64)].sum()) if vis else 0))
    return np.array(out, float)


res = {}
B = 20000
for sname, units in sets.items():
    tab = {nm: run(units, nm) for nm in RULES}
    clus = [u[2] for u in units]
    cls = sorted(set(clus))
    ci = np.array([cls.index(c) for c in clus])
    w = tab["walk"]
    line = f"{sname}: units {len(units)} clusters {len(cls)} tokens {int(w[:, 1].sum())} walk {int(w[:, 0].sum())} ({w[:, 1].sum() / w[:, 0].sum():.3f} tok/step)"
    print(line)
    res[sname] = {"units": len(units), "clusters": len(cls), "tokens": int(w[:, 1].sum()), "walk": int(w[:, 0].sum())}
    idx = RNG.integers(0, len(cls), size=(B, len(cls)))
    Wc = np.array([w[ci == k, 0].sum() for k in range(len(cls))])
    for nm in ("armed", "union", "cons"):
        x = tab[nm]
        Xc = np.array([x[ci == k, 0].sum() for k in range(len(cls))])
        g = Wc.sum() / Xc.sum() - 1
        gb = Wc[idx].sum(1) / Xc[idx].sum(1) - 1
        sub = x[:, 2].sum() / x[:, 0].sum()
        q = np.percentile(100 * gb, [10, 50, 90, 2.5, 97.5])
        print(f"   {nm:5s} steps {int(x[:, 0].sum()):5d} g {100 * g:+.2f}%  80% [{q[0]:+.2f}, {q[2]:+.2f}]  95% [{q[3]:+.2f}, {q[4]:+.2f}]  "
              f"sub/step {100 * sub:.1f}%  units better/worse v walk {(x[:, 0] < w[:, 0]).sum()}/{(x[:, 0] > w[:, 0]).sum()}")
        res[sname][nm] = {"steps": int(x[:, 0].sum()), "g": g, "q10": q[0] / 100, "q90": q[2] / 100, "sub": sub,
                          "boot": (gb[::20]).tolist()}
    # per-unit for fresh: print steps
    if sname.startswith("fresh"):
        print("     per reply walk/union/cons:", [(int(a), int(b), int(c)) for a, b, c in zip(w[:, 0], tab["union"][:, 0], tab["cons"][:, 0])])
json.dump(res, open(os.path.join(HERE, "evidence.json"), "w"))
