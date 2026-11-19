#!/usr/bin/env python3
"""b125 grid5 (main thread, Nov 19): does CONSENSUS of the two latest occurrences of the matched suffix separate
chain-right from walk-right beyond the q26 union rule? CPU only. g = leading agreement (0..7) of the continuation
after the second-latest occurrence (same match length m) with the chain; -1 = no second occurrence (unique)."""
import glob, itertools, os, sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from analyze import load as load_prompt_dumps  # noqa
from chooser_grid import chains, lead, seq_fresh, seq_prompt, prev_occurrence, CAP  # noqa
from fresh_report import read_ids  # noqa
from lookup_analyze import read_prompt_ids  # noqa
from div_rule import feats, rule_gate, rule_div, window_conf, PROMPT, FRESH, RECORDS  # noqa


def second(seq, anchors, m):
    """g [A]: agreement of the second-latest occurrence's continuation with the latest one's chain, -1 if unique."""
    prev = prev_occurrence(seq)
    A = len(anchors)
    g = np.full(A, -1, dtype=np.int64)
    n2 = np.zeros(A, dtype=np.int64)
    for k in range(A):
        mk, a = int(m[k]), int(anchors[k])
        if mk < 1:
            continue
        i1 = int(prev[mk][a])
        if i1 < 0:
            continue
        i2 = int(prev[mk][i1])
        if i2 < 0 or not np.array_equal(seq[i2 - mk + 1: i2 + 1], seq[a - mk + 1: a + 1]):
            continue
        q1, q2 = a - i1, a - i2
        c1 = [int(seq[i1 + 1 + j]) if j < q1 else None for j in range(7)]
        for j in range(7):
            if c1[j] is None:
                c1[j] = c1[j - q1]
        c2 = [int(seq[i2 + 1 + j]) if j < q2 else None for j in range(7)]
        for j in range(7):
            if c2[j] is None:
                c2[j] = c2[j - q2]
        gg = 0
        while gg < 7 and c1[gg] == c2[gg]:
            gg += 1
        g[k] = gg
    return g


def build():
    P, F = [], []
    for r in load_prompt_dumps(PROMPT):
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        m, ch, _ = chains(ids, r["pos"])
        pw, pcd, agree, _ = feats(r["cand"].astype(np.int64), r["scores"], r["drafts"], ch)
        P.append(dict(name=r["name"], group=r["group"], kind="prompt", valid=r["valid"], walk=lead(r["drafts"], r["true7"]),
                      chain=lead(ch, r["true7"]), m=m, pw=pw, agree=agree, g=second(ids, r["pos"], m)))
    for f in sorted(glob.glob(os.path.join(FRESH, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rec = read_ids(os.path.join(RECORDS, conv, turn, "record.safetensors"))
        z = np.load(f)
        seq = np.concatenate([rec["prompt_ids"], rec["output_ids"]])
        o = np.argsort(z["pos"])
        pos, t7 = z["pos"][o], z["true7"][o]
        m, ch, _ = chains(seq, pos)
        pw, pcd, agree, _ = feats(z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o], ch)
        F.append(dict(name=f"{conv}/{turn}", group="fresh", kind="fresh", n_out=len(rec["output_ids"]),
                      walk=lead(z["drafts"][o], t7), chain=lead(ch, t7), m=m, pw=pw, agree=agree, g=second(seq, pos, m)))
    return P, F


def per_record(R, rule):
    out = []
    for r in R:
        use = rule(r); acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s0, t0_, _ = seq_prompt(r["walk"], r["valid"]); s1, t1, vis = seq_prompt(acc, r["valid"])
        else:
            s0, t0_, _ = seq_fresh(r["walk"], r["n_out"]); s1, t1, vis = seq_fresh(acc, r["n_out"])
        out.append((s0, t0_, s1, t1, int(use[np.array(vis, dtype=np.int64)].sum())))
    return np.array(out, dtype=np.float64)


gain = lambda a: 100 * ((a[:, 3].sum() / a[:, 2].sum()) / (a[:, 1].sum() / a[:, 0].sum()) - 1)
t0 = time.time()
P, F = build()
AG = [r for r in P if r["group"] == "agentic"]
GE = [r for r in P if r["group"] != "agentic"]
print(f"built in {time.time()-t0:.0f}s")
G, D = rule_gate(), rule_div(5, 1, 0.95, "eff")
U = lambda r: G(r) | D(r)
base = {k: per_record(R, U) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
print("base union: prompt %+.2f agentic %+.2f general %+.2f fresh %+.2f" % tuple(gain(base[k]) for k in ("P", "AG", "GE", "F")))
# class tables: anchors with m>=3 and a<7 (chain differs from walk)
for nm, R in (("agentic", AG), ("general", GE), ("fresh", F)):
    m = np.concatenate([r["m"] for r in R]); a = np.concatenate([r["agree"] for r in R]); g = np.concatenate([r["g"] for r in R])
    d = np.concatenate([r["chain"].astype(int) - r["walk"].astype(int) for r in R]); u = np.concatenate([U(r) for r in R])
    pf = np.concatenate([window_conf(r["pw"], r["agree"], 1) for r in R])
    live = (m >= 3) & (a < 7)
    print(f"-- {nm}: anchors {len(m)}, with a match and a fork {int(live.sum())}")
    print("   class (second occurrence v chain) | union substitutes: n, chain better (+tok), walk better (-tok) | union keeps the walk: n, chain better (+tok), walk better (-tok)")
    for cname, sel in (("unique", g == -1), ("disagree before the fork (g<a)", (g >= 0) & (g < a)), ("disagree AT the fork (g==a)", (g >= 0) & (g == a)),
                       ("agree past the fork, not all 7 (a<g<7)", (g > a) & (g < 7)), ("agree all 7", g == 7)):
        row = []
        for sub in (True, False):
            s = live & sel & (u == sub)
            row.append(f"{int(s.sum()):>6}, {int((s & (d > 0)).sum()):>5} (+{int(d[s & (d > 0)].sum()):>5}), {int((s & (d < 0)).sum()):>5} ({int(d[s & (d < 0)].sum()):>6})")
        print(f"   {cname:<40} | {row[0]} | {row[1]}")
    # within "union keeps the walk": by p_fork band for agree-past-fork classes
    for cname, sel in (("agree past the fork (g>a)", g > a), ("disagree at or before the fork (0<=g<=a)", (g >= 0) & (g <= a)), ("unique", g == -1)):
        for lo_, hi_ in ((0.95, 0.99), (0.99, 0.999), (0.999, 1.01)):
            s = live & sel & ~u & (pf >= lo_) & (pf < hi_) & (m + a >= 5)
            print(f"      keeps walk, {cname}, p_fork [{lo_},{hi_}): n {int(s.sum())}, chain better {int((s & (d > 0)).sum())} (+{int(d[s & (d > 0)].sum())}), walk better {int((s & (d < 0)).sum())} ({int(d[s & (d < 0)].sum())})")
# policies
def pol(tau_agree, tau_dis, tau_uni, N=5, veto_dis_armed=False):
    def f(r):
        a, g, m = r["agree"], r["g"], r["m"]
        pf = window_conf(r["pw"], a, 1)
        tau = np.where(g > a, tau_agree, np.where(g == -1, tau_uni, tau_dis))
        fork = (a < 7) & (m >= 3) & (m + a >= N) & (pf < tau)
        armed = G(r) & (~((g >= 0) & (g <= a)) if veto_dis_armed else True)
        return armed | fork
    return f
print("policy: fork cutoff by class (agree past fork / disagree at-or-before fork / unique) | prompt / agentic / general / fresh  (steps v base union: agentic, fresh)")
steps = lambda a, b: 100 * (a[:, 2].sum() / b[:, 2].sum() - 1)
for ta, td, tu, vd in itertools.product([0.95, 0.99, 0.999, 2.0], [0.5, 0.8, 0.95], [0.9, 0.95, 0.99], [False, True]):
    ru = pol(ta, td, tu, veto_dis_armed=vd)
    r = {k: per_record(R, ru) for k, R in (("P", P), ("AG", AG), ("GE", GE), ("F", F))}
    print(f"agree {ta:<5} dis {td:<4} uni {tu:<4} vetoArmedOnDis {int(vd)} | {gain(r['P']):+6.2f} / {gain(r['AG']):+6.2f} / {gain(r['GE']):+6.2f} / {gain(r['F']):+6.2f} | {steps(r['AG'], base['AG']):+5.2f} {steps(r['F'], base['F']):+5.2f}")
print(f"(total {time.time()-t0:.0f}s)")
