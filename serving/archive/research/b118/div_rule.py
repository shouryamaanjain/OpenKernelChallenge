#!/usr/bin/env python3
"""b118 div_rule (main thread, Nov 19): decide walk v chain AT THE FIRST SLOT WHERE THEY DIFFER. CPU only.

    python3 research/b118/div_rule.py

Observation: the chain and the walk share their first j* tokens (j* = leading agreement, 0..7). Substituting the
whole chain is then the same as keeping the walk's first j* picks and taking the chain from slot j* on, so the only
question is who is right at slot j*. The armed gate (conf_3 = p0*p1*p2 < 0.7, m >= 12) measures the walk's doubt at
slots 0-2 wherever the two differ. Family tested here:
    D(N, k, tau, mode): substitute iff j* < 7 and  M >= N  and  prod_{j=j*}^{min(j*+k-1, 6)} p_walk[j] < tau
    with M = m (mode "m") or m + j* (mode "eff": a match that the walk itself extends by j* tokens).
Also sized (needs the lattice's candidate ids in the kernel, which the armed kernel does not have):
    L(N, beta): substitute iff M >= N and p_lattice(chain token at j* | walk path) * exp(beta) > p_walk[j*].
Protocol = job H: sequential pooled tokens/step; parameters fitted on one half of the 41 prompt records and tested
on the other, and the reverse; fresh1 (9 turns) never fitted on.
"""
import glob
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from analyze import load as load_prompt_dumps  # noqa: E402
from chooser_grid import chains, lead, seq_fresh, seq_prompt  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402

PROMPT = "/opt/dlami/nvme/okc/b115/main/dense__none__r0"
FRESH = "/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0"
RECORDS = "/opt/dlami/nvme/okc/records/fresh1"


def feats(cand, scores, drafts, ch):
    N = len(drafts)
    ar = np.arange(N)
    pw = np.zeros((N, 7))
    pcd = np.zeros((N, 7))
    prev = np.zeros(N, dtype=np.int64)
    mism = 0
    for j in range(7):
        z = scores[ar, j, prev, :].astype(np.float64)
        z -= z.max(-1, keepdims=True)
        e = np.exp(z)
        pr = e / e.sum(-1, keepdims=True)
        c = pr.argmax(-1)
        pw[:, j] = pr[ar, c]
        mism += int((cand[ar, j, c] != drafts[:, j]).sum())
        hit = cand[:, j, :] == ch[:, j:j + 1]
        has = hit.any(-1) & (ch[:, j] >= 0)
        ci = hit.argmax(-1)
        pcd[:, j] = np.where(has, pr[ar, ci], 0.0)
        prev = c
    agree = np.cumprod((ch == drafts).astype(np.int64), axis=1).sum(1)
    return pw, pcd, agree, mism


def build():
    P, F, mism = [], [], 0
    for r in load_prompt_dumps(PROMPT):
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        m, ch, _ = chains(ids, r["pos"])
        t7 = r["true7"]
        pw, pcd, agree, mm = feats(r["cand"].astype(np.int64), r["scores"], r["drafts"], ch)
        mism += mm
        P.append(dict(name=r["name"], group=r["group"], kind="prompt", valid=r["valid"], walk=lead(r["drafts"], t7),
                      chain=lead(ch, t7), m=m, pw=pw, pcd=pcd, agree=agree))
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
        pw, pcd, agree, mm = feats(z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o], ch)
        mism += mm
        F.append(dict(name=f"{conv}/{turn}", group="fresh", kind="fresh", n_out=len(rec["output_ids"]),
                      walk=lead(z["drafts"][o], t7), chain=lead(ch, t7), m=m, pw=pw, pcd=pcd, agree=agree))
    return P, F, mism


def evaluate(R, rule):
    sw = tw = sc = tc = 0
    worse = subs = 0
    for r in R:
        use = rule(r)
        acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s0, t0, _ = seq_prompt(r["walk"], r["valid"])
            s1, t1, vis = seq_prompt(acc, r["valid"])
        else:
            s0, t0, _ = seq_fresh(r["walk"], r["n_out"])
            s1, t1, vis = seq_fresh(acc, r["n_out"])
        sw, tw, sc, tc = sw + s0, tw + t0, sc + s1, tc + t1
        worse += (t1 / s1) < (t0 / s0) - 1e-12
        subs += int(use[np.array(vis, dtype=np.int64)].sum())
    return 100 * ((tc / sc) / (tw / sw) - 1), int(worse), 100 * subs / sc


def window_conf(pw, start, k):
    """prod of pw[start .. min(start+k-1, 6)] per row (start may be 7: returns 1)."""
    N = len(pw)
    out = np.ones(N)
    for d in range(k):
        j = start + d
        ok = j < 7
        out = out * np.where(ok, pw[np.arange(N), np.minimum(j, 6)], 1.0)
    return out


def rule_gate(N=12, tau=0.7, k=3):
    return lambda r: (r["m"] >= N) & (np.prod(r["pw"][:, :k], axis=1) < tau)


def rule_div(N, k, tau, mode):
    def f(r):
        a = r["agree"]
        M = r["m"] + a if mode == "eff" else r["m"]
        return (a < 7) & (r["m"] >= 3) & (M >= N) & (window_conf(r["pw"], a, k) < tau)
    return f


def rule_lr(N, beta, mode):
    def f(r):
        a = r["agree"]
        ar = np.arange(len(a))
        j = np.minimum(a, 6)
        M = r["m"] + a if mode == "eff" else r["m"]
        return (a < 7) & (r["m"] >= 3) & (M >= N) & (r["pcd"][ar, j] * np.exp(beta) > r["pw"][ar, j])
    return f


def rule_hind():
    return lambda r: r["chain"] > r["walk"]


def main():
    t0 = time.time()
    P, F, mism = build()
    halves = [[r for i, r in enumerate(P) if i % 2 == 0], [r for i, r in enumerate(P) if i % 2 == 1]]
    ag = [r for r in P if r["group"] == "agentic"]
    print(f"div_rule: {len(P)} prompt records, {len(F)} fresh1 turns, groups {sorted(set(r['group'] for r in P))}, "
          f"walk-pick mismatches against the dumped drafts {mism} (built in {time.time() - t0:.0f}s)")

    def line(name, rule):
        gp, wp, sp = evaluate(P, rule)
        ga, wa, _ = evaluate(ag, rule) if ag else (float("nan"), 0, 0)
        gf, wf, sf = evaluate(F, rule)
        return f"{name:<46} prompt {gp:+6.2f}% (worse {wp:>2}/{len(P)}, sub {sp:4.1f}%) | agentic {ga:+6.2f}% | fresh1 {gf:+6.2f}% (worse {wf}/{len(F)}, sub {sf:4.1f}%)"

    print(line("armed gate: m>=12, p0*p1*p2 < 0.7", rule_gate()))
    print(line("hindsight max(walk, chain)", rule_hind()))

    # where do walk and chain part, and who wins there (anchors with m >= 12, both regimes)
    for nm, R in (("prompt", P), ("fresh1", F)):
        a = np.concatenate([r["agree"] for r in R])
        m = np.concatenate([r["m"] for r in R])
        w = np.concatenate([r["walk"] for r in R])
        c = np.concatenate([r["chain"] for r in R])
        pw = np.concatenate([r["pw"] for r in R])
        print(f"-- {nm}: anchors with m >= 12: {int((m >= 12).sum())} of {len(m)}; by first differing slot j*:")
        print("   j* | share | chain wins | walk wins | mean chain-walk | walk p at j* when chain wins / walk wins")
        for j in range(8):
            s = (m >= 12) & (a == j)
            if not s.any():
                continue
            cw, ww = s & (c > w), s & (w > c)
            pj = pw[:, min(j, 6)]
            print(f"   {j}  | {100 * s.sum() / (m >= 12).sum():5.1f}% | {100 * cw.sum() / s.sum():5.1f}% | "
                  f"{100 * ww.sum() / s.sum():5.1f}% | {(c[s] - w[s]).mean():+.2f} | "
                  f"{pj[cw].mean() if cw.any() else float('nan'):.2f} / {pj[ww].mean() if ww.any() else float('nan'):.2f}")

    # grids
    grid_div = list(itertools.product([5, 8, 12, 16], [1, 2, 3, 7], [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], ["m", "eff"]))
    grid_lr = list(itertools.product([5, 8, 12, 16], [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0], ["m", "eff"]))

    def fit(R, grid, mk):
        best, bg = None, -1e9
        for g in grid:
            gg = evaluate(R, mk(*g))[0]
            if gg > bg:
                best, bg = g, gg
        return best, bg

    for fam, grid, mk in (("D (divergence window)", grid_div, rule_div), ("L (lattice ratio at j*)", grid_lr, rule_lr)):
        fa, _ = fit(halves[0], grid, mk)
        fb, _ = fit(halves[1], grid, mk)
        fall, _ = fit(P, grid, mk)
        # held-out: each half scored with the other half's fit, pooled sequentially
        sw = tw = sc = tc = worse = 0
        for h, g in ((0, fb), (1, fa)):
            rule = mk(*g)
            for r in halves[h]:
                use = rule(r)
                acc = np.where(use, r["chain"], r["walk"])
                s0, t0_, _ = seq_prompt(r["walk"], r["valid"])
                s1, t1, _ = seq_prompt(acc, r["valid"])
                sw, tw, sc, tc = sw + s0, tw + t0_, sc + s1, tc + t1
                worse += (t1 / s1) < (t0_ / s0) - 1e-12
        print(f"== {fam}: fit A {fa}, fit B {fb}, fit all {fall}; HELD-OUT prompt {100 * ((tc / sc) / (tw / sw) - 1):+.2f}% (worse {worse}/41)")
        print("   " + line(f"fit-all {fall}", mk(*fall)))
        print("   " + line(f"fit-A   {fa}", mk(*fa)))
        print("   " + line(f"fit-B   {fb}", mk(*fb)))

    print("== D grid, all 41 records and fresh1 (rows with fresh1 worse <= 1 and prompt worse <= 3, sorted by min gain)")
    rows = []
    for g in grid_div:
        gp, wp, sp = evaluate(P, rule_div(*g))
        gf, wf, sf = evaluate(F, rule_div(*g))
        ga = evaluate(ag, rule_div(*g))[0] if ag else float("nan")
        rows.append((min(gp, gf), g, gp, wp, sp, ga, gf, wf, sf))
    rows.sort(key=lambda x: -x[0])
    shown = 0
    for mn, g, gp, wp, sp, ga, gf, wf, sf in rows:
        if wf <= 1 and wp <= 3:
            print(f"   N{g[0]:>2} k{g[1]} tau{g[2]} {g[3]:<3}: prompt {gp:+.2f}% ({wp}/41, sub {sp:.1f}%) agentic {ga:+.2f}% | fresh1 {gf:+.2f}% ({wf}/9, sub {sf:.1f}%)")
            shown += 1
            if shown >= 24:
                break
    print("== D grid, top 12 by prompt + fresh1 gain regardless of worse counts")
    for mn, g, gp, wp, sp, ga, gf, wf, sf in sorted(rows, key=lambda x: -(x[2] + x[6]))[:12]:
        print(f"   N{g[0]:>2} k{g[1]} tau{g[2]} {g[3]:<3}: prompt {gp:+.2f}% ({wp}/41, sub {sp:.1f}%) agentic {ga:+.2f}% | fresh1 {gf:+.2f}% ({wf}/9, sub {sf:.1f}%)")
    print(f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
