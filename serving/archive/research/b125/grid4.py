#!/usr/bin/env python3
"""b125 grid4: does a match-length-dependent fork cutoff add to the q26 union? CPU only.
fork2: substitute iff a<7, m>=3, M=m+a>=5 and p_fork < (tau_hi if M >= M_hi else 0.95)."""
import itertools, sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from div_rule import build, rule_gate, rule_div, window_conf  # noqa
from chooser_grid import seq_fresh, seq_prompt  # noqa
P, F, _ = build()
AG = [r for r in P if r["group"] == "agentic"]
GE = [r for r in P if r["group"] != "agentic"]

def per_record(R, rule):
    out = []
    for r in R:
        use = rule(r); acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s0, t0_, _ = seq_prompt(r["walk"], r["valid"]); s1, t1, vis = seq_prompt(acc, r["valid"])
        else:
            s0, t0_, _ = seq_fresh(r["walk"], r["n_out"]); s1, t1, vis = seq_fresh(acc, r["n_out"])
        out.append((s0, t0_, s1, t1))
    return np.array(out, dtype=np.float64)
gain = lambda a: 100 * ((a[:, 3].sum() / a[:, 2].sum()) / (a[:, 1].sum() / a[:, 0].sum()) - 1)
g = rule_gate()
def fork2(M_hi, tau_hi, tau_lo=0.95, N=5):
    def f(r):
        a = r["agree"]; M = r["m"] + a
        tau = np.where(M >= M_hi, tau_hi, tau_lo)
        return g(r) | ((a < 7) & (r["m"] >= 3) & (M >= N) & (window_conf(r["pw"], a, 1) < tau))
    return f
print("rule | prompt / agentic / general / fresh")
for M_hi, tau_hi in itertools.product([10, 12, 16, 19, 23], [0.97, 0.99, 0.999, 2.0]):
    ru = fork2(M_hi, tau_hi)
    print(f"M>={M_hi:<2} tau_hi {tau_hi:<5} | " + " / ".join(f"{gain(per_record(R, ru)):+6.2f}" for R in (P, AG, GE, F)))
print("-- lower cutoff for short effective matches (tau_lo for M < M_hi, 0.95 above)")
for M_hi, tau_lo in itertools.product([8, 10, 12], [0.6, 0.8, 0.9]):
    ru = fork2(M_hi, 0.95, tau_lo)
    print(f"M<{M_hi:<2} tau_lo {tau_lo:<5} | " + " / ".join(f"{gain(per_record(R, ru)):+6.2f}" for R in (P, AG, GE, F)))
# where is the hindsight gap? split agentic anchors visited under the union by (m+a) and outcome
ru = fork2(99, 0.95)
tot = {}
for r in AG:
    use = ru(r); a = r["agree"]; M = np.minimum(r["m"] + a, 23)
    d = r["chain"].astype(int) - r["walk"].astype(int)
    for key, sel in (("sub, chain better", use & (d > 0)), ("sub, walk better", use & (d < 0)), ("not sub, chain better", ~use & (d > 0) & (r["m"] >= 3)), ("not sub, no match, any", ~use & (r["m"] < 3))):
        tot.setdefault(key, [0, 0]); tot[key][0] += int(sel.sum()); tot[key][1] += int(np.abs(d[sel]).sum())
print("agentic anchors (all, not only visited):", {k: (v[0], v[1]) for k, v in tot.items()})
for r_name, R in (("agentic", AG), ("fresh", F)):
    miss = np.concatenate([(~ru(r)) & (r["chain"] > r["walk"]) for r in R])
    a = np.concatenate([r["agree"] for r in R]); m = np.concatenate([r["m"] for r in R])
    pw = np.concatenate([window_conf(r["pw"], r["agree"], 1) for r in R])
    d = np.concatenate([r["chain"].astype(int) - r["walk"].astype(int) for r in R])
    print(f"{r_name}: missed chain wins {int(miss.sum())}, lost tokens {int(d[miss].sum())}; of them p_fork>=0.95: {int((miss & (pw >= 0.95)).sum())} (tokens {int(d[miss & (pw>=0.95)].sum())}), m+a<5: {int((miss & (m + a < 5)).sum())} (tokens {int(d[miss & (m+a<5)].sum())})")
    hi = miss & (pw >= 0.95)
    for lo_, hi_ in ((0.95, 0.99), (0.99, 0.999), (0.999, 1.01)):
        s = (pw >= lo_) & (pw < hi_) & (m + a >= 5) & (a < 7) & (m >= 3)
        print(f"   p_fork in [{lo_},{hi_}): anchors {int(s.sum())}, chain better {int((s & (d > 0)).sum())} (+{int(d[s & (d > 0)].sum())}), walk better {int((s & (d < 0)).sum())} ({int(d[s & (d < 0)].sum())})")
