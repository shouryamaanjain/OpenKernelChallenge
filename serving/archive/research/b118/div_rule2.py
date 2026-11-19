#!/usr/bin/env python3
"""b118 div_rule2 (main thread, Nov 19 16:40 UTC): which decision rule maximises POOLED tokens per step?
Paired comparison against the armed gate (m >= 12, p0*p1*p2 < 0.7) with a bootstrap over records / turns, per
group, for a short list of D(N, k, tau, mode) rules and the union armed-OR-D. CPU only.
    python3 research/b118/div_rule2.py
"""
import sys
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
import div_rule as D
from chooser_grid import seq_fresh, seq_prompt

P, F, _ = D.build()
rng = np.random.default_rng(11)


def per_record(R, rule):
    out = []
    for r in R:
        use = rule(r)
        acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s, t, vis = seq_prompt(acc, r["valid"])
        else:
            s, t, vis = seq_fresh(acc, r["n_out"])
        out.append((s, t, int(use[np.array(vis, dtype=np.int64)].sum())))
    return np.array(out, dtype=np.float64)


def gain(a, b, idx=None):
    """pooled tokens/step of a relative to b (percent), rows = records."""
    if idx is not None:
        a, b = a[idx], b[idx]
    return 100 * ((a[:, 1].sum() / a[:, 0].sum()) / (b[:, 1].sum() / b[:, 0].sum()) - 1)


def boot(a, b, n=2000):
    k = len(a)
    g = [gain(a, b, rng.integers(0, k, k)) for _ in range(n)]
    return np.percentile(g, [2.5, 50, 97.5])


walk = lambda r: np.zeros(len(r["m"]), dtype=bool)
armed = D.rule_gate()
rules = {
    "armed gate (N12, p0p1p2<0.7)": armed,
    "D N5  k1 tau0.95 eff": D.rule_div(5, 1, 0.95, "eff"),
    "D N5  k1 tau0.90 eff": D.rule_div(5, 1, 0.90, "eff"),
    "D N8  k1 tau0.95 eff": D.rule_div(8, 1, 0.95, "eff"),
    "D N12 k1 tau0.95 eff": D.rule_div(12, 1, 0.95, "eff"),
    "D N12 k2 tau0.95 eff": D.rule_div(12, 2, 0.95, "eff"),
    "D N16 k1 tau0.95 eff": D.rule_div(16, 1, 0.95, "eff"),
    "D N5  k1 tau0.95 m": D.rule_div(5, 1, 0.95, "m"),
    "D N5  k1 tau0.80 eff": D.rule_div(5, 1, 0.80, "eff"),
    "union armed | D N5 k1 0.95 eff": (lambda r: armed(r) | D.rule_div(5, 1, 0.95, "eff")(r)),
    "union armed | D N12 k1 0.95 eff": (lambda r: armed(r) | D.rule_div(12, 1, 0.95, "eff")(r)),
    "hindsight": D.rule_hind(),
}
groups = {"prompt all (41)": P, "prompt agentic": [r for r in P if r["group"] == "agentic"],
          "prompt general": [r for r in P if r["group"] != "agentic"], "fresh1 (9)": F}
base = {g: per_record(R, walk) for g, R in groups.items()}
arm = {g: per_record(R, armed) for g, R in groups.items()}
print("rule | per group: gain v walk [sub% of steps] ; PAIRED gain v armed gate, bootstrap 95% over records ; records worse than armed / than walk")
for name, rule in rules.items():
    line = f"{name:<32}"
    for g, R in groups.items():
        x = per_record(R, rule)
        lo, med, hi = boot(x, arm[g])
        w_arm = int(((x[:, 1] / x[:, 0]) < (arm[g][:, 1] / arm[g][:, 0]) - 1e-12).sum())
        w_walk = int(((x[:, 1] / x[:, 0]) < (base[g][:, 1] / base[g][:, 0]) - 1e-12).sum())
        line += (f" | {g}: {gain(x, base[g]):+5.2f}% [{100 * x[:, 2].sum() / x[:, 0].sum():4.1f}%] ; v armed {gain(x, arm[g]):+5.2f} "
                 f"[{lo:+.2f},{hi:+.2f}] ; worse {w_arm}/{w_walk} of {len(R)}")
    print(line)
# where the D rule and the armed gate disagree, who is right (accepted drafts)
for g, R in (("prompt all", P), ("fresh1", F)):
    a = np.concatenate([armed(r) for r in R]); d = np.concatenate([D.rule_div(5, 1, 0.95, "eff")(r) for r in R])
    c = np.concatenate([r["chain"] for r in R]); w = np.concatenate([r["walk"] for r in R])
    for nm, s in (("D only", d & ~a), ("armed only", a & ~d), ("both", a & d)):
        if s.any():
            print(f"{g}: {nm}: {int(s.sum())} anchors, chain wins {100 * (c[s] > w[s]).mean():.1f}%, walk wins "
                  f"{100 * (w[s] > c[s]).mean():.1f}%, mean chain - walk {np.mean(c[s] - w[s]):+.2f}")
