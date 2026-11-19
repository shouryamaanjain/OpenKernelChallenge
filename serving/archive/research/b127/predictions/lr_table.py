#!/usr/bin/env python3
"""b127 predictions: compact likelihood table for ONE check (classes of the printed acceptance, 1-user p50 split),
P(obs | H) and the posterior from the priors, for q26 and q27 (same Monte Carlo as predict.py)."""
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/predictions")
import predict as P  # noqa: E402
gu, gc, inert = P.draw_g(P.N)
for cand, g in (("q26", gu), ("q27", gc)):
    cut = 0.025 if cand == "q26" else 0.03
    c = P.checks(g, inert, P.step_cost(cand, P.N))
    H = {"PRED": (~inert) & (g >= cut), "WEAK": (~inert) & (g >= 0) & (g < cut), "INERT": inert, "HARM": (~inert) & (g < 0)}
    print(f"\n{cand}: priors " + " ".join(f"{k} {m.mean():.2f}" for k, m in H.items()) + f" (PRED = alive and g >= {100 * cut:.1f}%)")
    a1, p1 = c[1]["acc"], c[1]["p50"]
    cls = {1: [("acc <= 4.0", a1 < 4.05), ("4.1, p50 < 383", np.isclose(a1, 4.1) & (p1 < 383)), ("4.1, p50 >= 383", np.isclose(a1, 4.1) & (p1 >= 383)),
               ("4.2", np.isclose(a1, 4.2)), ("4.3", np.isclose(a1, 4.3)), (">= 4.4", a1 > 4.35)]}
    a4, a32 = c[4]["acc"], c[32]["acc"]
    cls[4] = [("acc <= 3.9", a4 < 3.95), ("4.0", np.isclose(a4, 4.0)), ("4.1", np.isclose(a4, 4.1)), ("4.2", np.isclose(a4, 4.2)), (">= 4.3", a4 > 4.25)]
    cls[32] = [("acc <= 4.0", a32 < 4.05), ("4.1", np.isclose(a32, 4.1)), ("4.2", np.isclose(a32, 4.2)), ("4.3", np.isclose(a32, 4.3)), (">= 4.4", a32 > 4.35)]
    for u in (1, 4, 32):
        print(f"  {u} users: obs | P(obs|PRED) P(obs|WEAK) P(obs|INERT) P(obs|HARM) | LR PRED:WEAK  LR INERT:WEAK | posterior PRED/WEAK/INERT/HARM % | P(obs) | median true g")
        for nm, sel in cls[u]:
            pr = [np.mean(sel[m]) for m in H.values()]
            post = [np.mean(m[sel]) for m in H.values()] if sel.sum() else [0] * 4
            lr1 = pr[0] / pr[1] if pr[1] > 0 else float('inf')
            lr2 = pr[2] / pr[1] if pr[1] > 0 else float('inf')
            print(f"     {nm:16s} | {pr[0]:.2f} {pr[1]:.2f} {pr[2]:.2f} {pr[3]:.2f} | {lr1:6.2f} {lr2:6.2f} | "
                  + "/".join(f"{100 * x:.0f}" for x in post) + f" | {sel.mean():.2f} | {100 * np.median(g[sel]):+.1f}%")
