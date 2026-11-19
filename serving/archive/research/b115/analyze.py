#!/usr/bin/env python3
"""b115 offline analysis: greedy vs expected-accepted-drafts DP walk over dumped DFlash2 selector lattices.

    python3 research/b115/analyze.py /opt/dlami/nvme/okc/b115/<run>/dense__none__r0 [--boot 5000] [--json out.json]

Input: one .npz per stretch (research/b115/replay.py, policy dense): pos [N], anchor [N], drafts [N,7] (the
worker's own greedy walk), cand [N,7,16], scores [N,7,16,16] (f32, exactly the walk's inputs), true7 [N,7]
(actual next tokens; -1 past the record). Everything here is numpy on the CPU.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np


def softmax(x, T):
    z = x.astype(np.float64) / T
    z -= z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def greedy_idx(scores):
    N, S, K, _ = scores.shape
    idx = np.zeros((N, S), dtype=np.int64)
    p = np.zeros(N, dtype=np.int64)
    ar = np.arange(N)
    for j in range(S):
        p = scores[ar, j, p, :].argmax(-1)
        idx[:, j] = p
    return idx


def dp_idx(scores, T):
    N, S, K, _ = scores.shape
    P = softmax(scores, T)
    V = np.zeros((N, K))
    choice = np.zeros((N, S, K), dtype=np.int64)
    for j in range(S - 1, -1, -1):
        Q = P[:, j] * (1.0 + V[:, None, :])
        choice[:, j] = Q.argmax(-1)
        V = Q.max(-1)
    idx = np.zeros((N, S), dtype=np.int64)
    p = np.zeros(N, dtype=np.int64)
    ar = np.arange(N)
    for j in range(S):
        p = choice[ar, j, p]
        idx[:, j] = p
    return idx, V[:, 0]


def expected_acc(scores, idx, T):
    """Model-expected accepted drafts of a fixed path: sum_k prod_{j<=k} P_j(c_j | c_{j-1})."""
    N, S = idx.shape
    P = softmax(scores, T)
    ar = np.arange(N)
    prev = np.zeros(N, dtype=np.int64)
    run = np.ones(N)
    tot = np.zeros(N)
    for j in range(S):
        run = run * P[ar, j, prev, idx[:, j]]
        tot += run
        prev = idx[:, j]
    return tot


def tokens_of(cand, idx):
    N, S = idx.shape
    return np.take_along_axis(cand, idx[:, :, None], axis=2)[:, :, 0]


def lead(tok, true7):
    m = (tok == true7).astype(np.int64)
    return np.cumprod(m, axis=1).sum(1)


def oracle(cand, true7):
    inl = (cand == true7[:, :, None]).any(-1).astype(np.int64)
    return np.cumprod(inl, axis=1).sum(1)


def loglik(scores, cand, true7, T):
    """Sum of log P_j(true_j | true_{j-1}) over (n, j) where true_{j-1} (anchor for j=0) and true_j are both in
    the lattice; and the event count."""
    N, S, K, _ = scores.shape
    hit = cand == true7[:, :, None]  # [N,S,K]
    has = hit.any(-1)
    cidx = hit.argmax(-1)
    tot, cnt = 0.0, 0
    for j in range(S):
        if j == 0:
            ok = has[:, 0]
            p = np.zeros(N, dtype=np.int64)
        else:
            ok = has[:, j] & has[:, j - 1]
            p = cidx[:, j - 1]
        if not ok.any():
            continue
        rows = scores[np.nonzero(ok)[0], j, p[ok], :].astype(np.float64) / T
        rows -= rows.max(-1, keepdims=True)
        lse = np.log(np.exp(rows).sum(-1))
        tot += float((rows[np.arange(rows.shape[0]), cidx[ok, j]] - lse).sum())
        cnt += int(ok.sum())
    return tot, cnt


def fit_T(recs):
    lo, hi = np.log(0.05), np.log(20.0)
    f = lambda lt: -sum(loglik(r["scores"], r["cand"], r["true7"], np.exp(lt))[0] for r in recs)
    g = (np.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return float(np.exp((a + b) / 2))


def seq_sim(pos, acc, valid):
    """Sequential: start a block at the first position, advance by accepted + 1. Returns (steps, tokens)."""
    first = int(pos[0])
    a_by = {int(p): int(a) for p, a, v in zip(pos, acc, valid) if v}
    s, steps, toks = first, 0, 0
    while s in a_by:
        a = a_by[s]
        steps += 1
        toks += a + 1
        s += a + 1
    return steps, toks


def load(d):
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        name = os.path.basename(f)[:-4]
        valid = (z["true7"] >= 0).all(1)
        order = np.argsort(z["pos"])
        r = {k: z[k][order] for k in ("pos", "anchor", "drafts", "cand", "scores", "true7")}
        r["valid"] = valid[order]
        r["name"] = name
        r["group"] = "agentic" if name.startswith("place1") else "general"
        recs.append(r)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    recs = load(args.dir)
    if not recs:
        sys.exit("no npz files")
    out = {}
    # ---- calibrated temperature, 2-fold over records (alternating in sorted order) ----
    foldA = [r for i, r in enumerate(recs) if i % 2 == 0]
    foldB = [r for i, r in enumerate(recs) if i % 2 == 1]
    T_A = fit_T(foldA) if foldA else 1.0
    T_B = fit_T(foldB) if foldB else 1.0
    T_all = fit_T(recs)
    out["T_fit"] = dict(foldA=T_A, foldB=T_B, all=T_all)
    for i, r in enumerate(recs):
        r["T_cal"] = T_B if i % 2 == 0 else T_A  # fitted on the OTHER half
    # ---- per position ----
    temps = {"T1": 1.0, "T0.5": 0.5, "T2": 2.0}
    for r in recs:
        sc, cd, t7 = r["scores"], r["cand"], r["true7"]
        gi = greedy_idx(sc)
        gt = tokens_of(cd, gi)
        r["walk_match"] = (gt == r["drafts"]).all(1)
        r["acc_g"] = lead(gt, t7)
        r["acc_or"] = oracle(cd, t7)
        r["p0"] = softmax(sc[:, 0, 0, :], 1.0)[np.arange(len(gi)), gi[:, 0]]
        r["E_g"] = expected_acc(sc, gi, 1.0)
        for k, T in list(temps.items()) + [("cal", r["T_cal"])]:
            di, V = dp_idx(sc, T)
            dt = tokens_of(cd, di)
            r[f"acc_{k}"] = lead(dt, t7)
            r[f"diff_{k}"] = (dt != gt).any(1)
            r[f"firstdiff_{k}"] = np.where(r[f"diff_{k}"], (dt != gt).argmax(1), -1)
            if k == "T1":
                r["E_dp"] = V
    V = lambda r: r["valid"]
    tot = lambda key, rs=recs: float(sum(r[key][V(r)].sum() for r in rs))
    npos = lambda rs=recs: int(sum(V(r).sum() for r in rs))
    out["positions"] = npos()
    out["records"] = len(recs)
    out["walk_match_rate"] = float(sum(r["walk_match"][V(r)].sum() for r in recs)) / npos()
    out["walk_match_all_rows"] = float(sum(r["walk_match"].sum() for r in recs)) / sum(len(r["pos"]) for r in recs)

    def block_stats(rs, key):
        n = npos(rs)
        g, d = tot("acc_g", rs), tot(f"acc_{key}", rs)
        diff = np.concatenate([r[f"diff_{key}"][V(r)] for r in rs])
        ag = np.concatenate([r["acc_g"][V(r)] for r in rs])
        ad = np.concatenate([r[f"acc_{key}"][V(r)] for r in rs])
        w = int(((ad > ag) & diff).sum())
        l = int(((ad < ag) & diff).sum())
        t = int(((ad == ag) & diff).sum())
        return dict(n=n, greedy=g / n, dp=d / n, gain_pct=100 * (d / g - 1), differ_pct=100 * diff.mean(),
                    win=w, loss=l, tie=t)

    def seq_stats(rs, key):
        sg = [seq_sim(r["pos"], r["acc_g"], r["valid"]) for r in rs]
        sd = [seq_sim(r["pos"], r[f"acc_{key}"], r["valid"]) for r in rs]
        G = sum(t for _, t in sg) / sum(s for s, _ in sg)
        D = sum(t for _, t in sd) / sum(s for s, _ in sd)
        return dict(greedy_tps=G, dp_tps=D, gain_pct=100 * (D / G - 1), steps_g=sum(s for s, _ in sg),
                    steps_dp=sum(s for s, _ in sd))

    groups = {"all": recs, "agentic(place1)": [r for r in recs if r["group"] == "agentic"],
              "general(gen1)": [r for r in recs if r["group"] == "general"]}
    out["blocks"] = {}
    out["seq"] = {}
    for gname, rs in groups.items():
        if not rs:
            continue
        out["blocks"][gname] = {k: block_stats(rs, k) for k in ["T1", "T0.5", "T2", "cal"]}
        out["blocks"][gname]["oracle"] = tot("acc_or", rs) / npos(rs)
        out["seq"][gname] = {k: seq_stats(rs, k) for k in ["T1", "T0.5", "T2", "cal"]}
        sor = [seq_sim(r["pos"], r["acc_or"], r["valid"]) for r in rs]
        out["seq"][gname]["oracle_tps"] = sum(t for _, t in sor) / sum(s for s, _ in sor)
    # ---- bootstrap over records ----
    rng = np.random.default_rng(1234)
    per = {k: (np.array([r["acc_g"][V(r)].sum() for r in recs], float),
               np.array([r[f"acc_{k}"][V(r)].sum() for r in recs], float)) for k in ["T1", "cal"]}
    seqper = {}
    for k in ["T1", "cal"]:
        sg = np.array([seq_sim(r["pos"], r["acc_g"], r["valid"]) for r in recs], float)
        sd = np.array([seq_sim(r["pos"], r[f"acc_{k}"], r["valid"]) for r in recs], float)
        seqper[k] = (sg, sd)
    out["boot"] = {}
    n = len(recs)
    for k in ["T1", "cal"]:
        g, d = per[k]
        sg, sd = seqper[k]
        bs, bq = [], []
        for _ in range(args.boot):
            ix = rng.integers(0, n, n)
            bs.append(d[ix].sum() / g[ix].sum() - 1)
            bq.append((sd[ix, 1].sum() / sd[ix, 0].sum()) / (sg[ix, 1].sum() / sg[ix, 0].sum()) - 1)
        out["boot"][k] = dict(block_gain_ci95=[100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
                              seq_gain_ci95=[100 * float(np.percentile(bq, 2.5)), 100 * float(np.percentile(bq, 97.5))])
    # ---- split by the greedy walk's first-slot probability ----
    p0 = np.concatenate([r["p0"][V(r)] for r in recs])
    ag = np.concatenate([r["acc_g"][V(r)] for r in recs])
    ad = np.concatenate([r["acc_T1"][V(r)] for r in recs])
    df = np.concatenate([r["diff_T1"][V(r)] for r in recs])
    eg = np.concatenate([r["E_g"][V(r)] for r in recs])
    ed = np.concatenate([r["E_dp"][V(r)] for r in recs])
    bins = [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001]
    out["by_p0"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p0 >= lo) & (p0 < hi)
        if not m.any():
            continue
        out["by_p0"].append(dict(bin=f"[{lo},{min(hi,1.0)})", n=int(m.sum()), share_pct=100 * float(m.mean()),
                                 differ_pct=100 * float(df[m].mean()), acc_g=float(ag[m].mean()),
                                 acc_dp=float(ad[m].mean()), delta=float(ad[m].mean() - ag[m].mean()),
                                 contrib_pct_of_total_gain=100 * float((ad[m] - ag[m]).sum() / max(1e-9, (ad - ag).sum()))))
    # split by the drafter's own expected acceptance of the greedy path (E_g, T=1): a truth-free confidence
    # measure, so the gain can be reweighted to another regime's E_g distribution
    out["by_Eg"] = []
    for lo, hi in zip([0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7.0001]):
        m = (eg >= lo) & (eg < hi)
        if not m.any():
            continue
        out["by_Eg"].append(dict(bin=f"[{lo},{min(hi, 7)})", n=int(m.sum()), share_pct=100 * float(m.mean()),
                                 differ_pct=100 * float(df[m].mean()), acc_g=float(ag[m].mean()),
                                 acc_dp=float(ad[m].mean()), delta=float(ad[m].mean() - ag[m].mean()),
                                 E_g=float(eg[m].mean()), E_dp=float(ed[m].mean())))
    # model-expected vs realised (T=1)
    out["expected_T1"] = dict(E_greedy=float(eg.mean()), E_dp=float(ed.mean()), realised_greedy=float(ag.mean()),
                              realised_dp=float(ad.mean()))
    fd = np.concatenate([r["firstdiff_T1"][V(r)] for r in recs])
    out["first_diff_slot_T1"] = {str(j): int((fd == j).sum()) for j in range(7)}
    # per-record table
    out["per_record"] = []
    for r in recs:
        v = V(r)
        sg = seq_sim(r["pos"], r["acc_g"], r["valid"])
        sd = seq_sim(r["pos"], r["acc_T1"], r["valid"])
        out["per_record"].append(dict(rec=r["name"], S=int(r["pos"][0]), n=int(v.sum()), acc_g=float(r["acc_g"][v].mean()),
                                      acc_dp=float(r["acc_T1"][v].mean()), acc_cal=float(r["acc_cal"][v].mean()),
                                      oracle=float(r["acc_or"][v].mean()), differ_pct=100 * float(r["diff_T1"][v].mean()),
                                      tps_g=sg[1] / max(1, sg[0]), tps_dp=sd[1] / max(1, sd[0]),
                                      walk_match=float(r["walk_match"].mean())))
    txt = json.dumps(out, indent=1)
    if args.json:
        open(args.json, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
