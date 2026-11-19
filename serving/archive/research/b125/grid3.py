#!/usr/bin/env python3
"""b125 grid3 (main thread, Nov 19 17:50 UTC): extend the fork-gate grid beyond its corner (N=5, tau=0.95). CPU only.
Union rule = armed gate OR D(N, 1, tau, "eff"); also the armed gate's own constants. Paired v the q26 union."""
import itertools, sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from div_rule import build, rule_gate, rule_div, rule_hind  # noqa
from chooser_grid import seq_fresh, seq_prompt  # noqa

t0 = time.time()
P, F, mism = build()
AG = [r for r in P if r["group"] == "agentic"]
GE = [r for r in P if r["group"] != "agentic"]


def per_record(R, rule):
    out = []
    for r in R:
        use = rule(r)
        acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s0, t0_, _ = seq_prompt(r["walk"], r["valid"]); s1, t1, vis = seq_prompt(acc, r["valid"])
        else:
            s0, t0_, _ = seq_fresh(r["walk"], r["n_out"]); s1, t1, vis = seq_fresh(acc, r["n_out"])
        out.append((s0, t0_, s1, t1, int(use[np.array(vis, dtype=np.int64)].sum())))
    return np.array(out, dtype=np.float64)


def gain(a):
    return 100 * ((a[:, 3].sum() / a[:, 2].sum()) / (a[:, 1].sum() / a[:, 0].sum()) - 1)


def steps_ratio(a, b):   # steps of rule a / steps of rule b - 1, pooled (same tokens)
    return 100 * (a[:, 2].sum() / b[:, 2].sum() - 1)


def union(N, tau, gN=12, gtau=0.7, gk=3):
    g, d = rule_gate(gN, gtau, gk), rule_div(N, 1, tau, "eff")
    return lambda r: g(r) | d(r)


rng = np.random.default_rng(0)


def boot(a, b, n=2000):
    idx = rng.integers(0, len(a), size=(n, len(a)))
    v = [100 * (a[i, 2].sum() / b[i, 2].sum() - 1) for i in idx]
    return np.percentile(v, [2.5, 97.5])


base = {k: per_record(R, union(5, 0.95)) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
print(f"built in {time.time()-t0:.0f}s; base = union(armed | fork N5 tau0.95): prompt {gain(base['P']):+.2f}% agentic {gain(base['AG']):+.2f}% general {gain(base['GE']):+.2f}% fresh {gain(base['F']):+.2f}%")
print("rule | gain v walk: prompt / agentic / general / fresh | STEPS v base union (neg = fewer): agentic [95%] ; fresh [95%] | sub% agentic / fresh | worse-than-walk records agentic / fresh")
rows = []
for N, tau in itertools.product([3, 4, 5, 6, 8], [0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999, 2.0]):
    ru = union(N, tau)
    r = {k: per_record(R, ru) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
    wa = int(((r["AG"][:, 3] / r["AG"][:, 2]) < (r["AG"][:, 1] / r["AG"][:, 0]) - 1e-12).sum())
    wf = int(((r["F"][:, 3] / r["F"][:, 2]) < (r["F"][:, 1] / r["F"][:, 0]) - 1e-12).sum())
    ba, bf = boot(r["AG"], base["AG"]), boot(r["F"], base["F"])
    rows.append((N, tau, gain(r["P"]), gain(r["AG"]), gain(r["GE"]), gain(r["F"]), steps_ratio(r["AG"], base["AG"]), ba, steps_ratio(r["F"], base["F"]), bf,
                 100 * r["AG"][:, 4].sum() / r["AG"][:, 2].sum(), 100 * r["F"][:, 4].sum() / r["F"][:, 2].sum(), wa, wf))
for (N, tau, gp, ga, gg, gf, sa, ba, sf, bf, ua, uf, wa, wf) in rows:
    print(f"fork N{N} tau{tau:<5} | {gp:+6.2f} / {ga:+6.2f} / {gg:+6.2f} / {gf:+6.2f} | {sa:+5.2f} [{ba[0]:+5.2f},{ba[1]:+5.2f}] ; {sf:+5.2f} [{bf[0]:+5.2f},{bf[1]:+5.2f}] | {ua:4.1f} / {uf:4.1f} | {wa}/{len(AG)} {wf}/{len(F)}")
print("-- armed-gate constants inside the union with fork (5, 0.95):")
for gN, gtau, gk in itertools.product([8, 12, 16], [0.7, 0.9, 2.0], [3]):
    ru = union(5, 0.95, gN, gtau, gk)
    r = {k: per_record(R, ru) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
    print(f"armed N{gN} tau{gtau} k{gk} | {gain(r['P']):+6.2f} / {gain(r['AG']):+6.2f} / {gain(r['GE']):+6.2f} / {gain(r['F']):+6.2f} | steps v base agentic {steps_ratio(r['AG'], base['AG']):+5.2f} fresh {steps_ratio(r['F'], base['F']):+5.2f}")
h = {k: per_record(R, rule_hind()) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
print(f"hindsight | {gain(h['P']):+6.2f} / {gain(h['AG']):+6.2f} / {gain(h['GE']):+6.2f} / {gain(h['F']):+6.2f}")
w = {k: per_record(R, lambda r: np.zeros(len(r['m']), dtype=bool)) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
for k in ("P", "AG", "GE", "F"):
    print(f"walk tokens/step {k}: {w[k][:,1].sum()/w[k][:,0].sum():.3f} over {int(w[k][:,0].sum())} steps; base union {base[k][:,3].sum()/base[k][:,2].sum():.3f}")
print(f"(total {time.time()-t0:.0f}s)")
