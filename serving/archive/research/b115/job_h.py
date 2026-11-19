#!/usr/bin/env python3
"""b115 job H: can a richer walk-vs-chain rule beat the job-G gate (conf_3 < 0.7, m >= 12)? CPU only.

    python3 research/b115/job_h.py [--json out.json]

Features per anchor (all available to the apply kernel): m (match length, cap 16), conf_k (product of the T=1
softmax probabilities of the walk's first k picks), pc_k (the lattice's T=1 probability of the CHAIN's first k
tokens followed through the lattice rows; 0 as soon as a chain token is not among its slot's 16 candidates),
agree0 / agree count (leading tokens on which chain and walk agree).
Rule families: (a) the job-G gate; (b) likelihood ratio m >= N and pc_k * exp(beta(m)) > conf_k, beta a step
function of m on bins [N,8) [8,16) [16]; (c) m >= N and (conf_3 < tau or pc_1 >= rho); (d) weighted logistic
regression (label chain beats walk, weight |chain - walk|, anchors with m >= 3) on [m-bin one-hots, log conf_3,
log(pc_3 + 1e-6), agree count], substitute iff p >= 0.5.
Fitting: sequential pooled tokens/step on half A of the 41 prompt records, tested on half B, and the reverse
(alternating records in sorted order, the split of analyze.py / chooser_grid.py); fresh1 is never fitted on and is
scored with the rule fitted on all 41 records (and with each half's fit).
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load as load_prompt_dumps  # noqa: E402
from chooser_grid import chains, lead, seq_fresh, seq_prompt  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402

EPS = 1e-6


def softmax_last(x):
    z = x.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def features(cand, scores, drafts, ch, t7):
    N = len(drafts)
    ar = np.arange(N)
    # walk confidences
    conf = np.zeros((N, 3))
    prev = np.zeros(N, dtype=np.int64)
    run = np.ones(N)
    for j in range(3):
        pr = softmax_last(scores[ar, j, prev, :])
        c = pr.argmax(-1)
        run = run * pr[ar, c]
        conf[:, j] = run
        prev = c
    # chain lattice probabilities
    pc = np.zeros((N, 3))
    prev = np.zeros(N, dtype=np.int64)
    run = np.ones(N)
    alive = np.ones(N, dtype=bool)
    for j in range(3):
        hit = cand[:, j, :] == ch[:, j:j + 1]
        has = hit.any(-1) & (ch[:, j] >= 0)
        ci = hit.argmax(-1)
        pr = softmax_last(scores[ar, j, prev, :])
        alive = alive & has
        run = np.where(alive, run * pr[ar, ci], 0.0)
        pc[:, j] = run
        prev = np.where(has, ci, 0)
    agree = np.cumprod((ch == drafts).astype(np.int64), axis=1).sum(1)
    return conf, pc, agree


def build(prompt_dir, fresh_dir, fresh_records):
    P = []
    for r in load_prompt_dumps(prompt_dir):
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        m, ch, _ = chains(ids, r["pos"])
        t7 = r["true7"]
        conf, pc, agree = features(r["cand"].astype(np.int64), r["scores"], r["drafts"], ch, t7)
        P.append(dict(name=r["name"], group=r["group"], kind="prompt", valid=r["valid"], walk=lead(r["drafts"], t7),
                      chain=lead(ch, t7), m=m, conf=conf, pc=pc, agree=agree, wtok=r["drafts"], ctok=ch, t7=t7))
    F = []
    for f in sorted(glob.glob(os.path.join(fresh_dir, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rec = read_ids(os.path.join(fresh_records, conv, turn, "record.safetensors"))
        z = np.load(f)
        P0 = len(rec["prompt_ids"])
        seq = np.concatenate([rec["prompt_ids"], rec["output_ids"]])
        o = np.argsort(z["pos"])
        pos = z["pos"][o]
        t7 = z["true7"][o]
        m, ch, _ = chains(seq, pos)
        conf, pc, agree = features(z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o], ch, t7)
        F.append(dict(name=f"{conv}/{turn}", group="fresh", kind="fresh", n_out=len(rec["output_ids"]),
                      walk=lead(z["drafts"][o], t7), chain=lead(ch, t7), m=m, conf=conf, pc=pc, agree=agree,
                      wtok=z["drafts"][o], ctok=ch, t7=t7))
    return P, F


def evaluate(R, rule):
    sw = tw = sc = tc = 0
    worse, subs = 0, 0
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
    return dict(gain=100 * ((tc / sc) / (tw / sw) - 1), worse=int(worse), sub_share=100 * subs / sc, n=len(R))


def gain_only(R, rule):
    return evaluate(R, rule)["gain"]


# ---------------- rule families ----------------
def rule_gate(N=12, tau=0.7, k=3):
    return lambda r: (r["m"] >= N) & (r["conf"][:, k - 1] < tau)


def rule_lr(N, k, betas):
    """betas = (b_lo, b_mid, b_16) for m in [N, 8), [8, 16), 16 (bins below N unused)."""
    def f(r):
        m = r["m"]
        b = np.where(m >= 16, betas[2], np.where(m >= 8, betas[1], betas[0]))
        return (m >= N) & (r["pc"][:, k - 1] * np.exp(b) > r["conf"][:, k - 1])
    return f


def fit_lr(R):
    grid = np.arange(-2.0, 8.01, 0.5)
    best = None
    for N in (3, 5, 8, 12):
        for k in (1, 2, 3):
            betas = [2.0, 2.0, 2.0]
            cur = gain_only(R, rule_lr(N, k, betas))
            for _ in range(2):
                for bi in range(3):
                    if bi == 0 and N >= 8:
                        continue
                    if bi == 1 and N >= 16:
                        continue
                    for v in grid:
                        trial = list(betas)
                        trial[bi] = float(v)
                        g = gain_only(R, rule_lr(N, k, trial))
                        if g > cur + 1e-9:
                            cur, betas = g, trial
            if best is None or cur > best[0]:
                best = (cur, N, k, tuple(betas))
    return dict(N=best[1], k=best[2], betas=best[3], train_gain=best[0])


def rule_or(N, tau, rho):
    return lambda r: (r["m"] >= N) & ((r["conf"][:, 2] < tau) | (r["pc"][:, 0] >= rho))


def fit_or(R):
    best = None
    for N in (3, 5, 8, 12, 16):
        for tau in (0.3, 0.5, 0.7, 0.9):
            for rho in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.01):
                g = gain_only(R, rule_or(N, tau, rho))
                if best is None or g > best[0]:
                    best = (g, N, tau, rho)
    return dict(N=best[1], tau=best[2], rho=best[3], train_gain=best[0])


MBINS = [(3, 4), (5, 7), (8, 11), (12, 15), (16, 16)]


def design(r):
    m = r["m"]
    cols = [((m >= lo) & (m <= hi)).astype(float) for lo, hi in MBINS]
    cols += [np.log(r["conf"][:, 2] + EPS), np.log(r["pc"][:, 2] + EPS), r["agree"].astype(float)]
    return np.stack(cols, 1)


def fit_logit(R):
    X, y, w = [], [], []
    for r in R:
        sel = (r["m"] >= 3) & (r["chain"] != r["walk"])
        if r["kind"] == "prompt":
            sel &= r["valid"]
        X.append(design(r)[sel])
        y.append((r["chain"] > r["walk"])[sel].astype(float))
        w.append(np.abs(r["chain"] - r["walk"])[sel].astype(float))
    X, y, w = np.concatenate(X), np.concatenate(y), np.concatenate(w)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    mu[:len(MBINS)] = 0.0
    sd[:len(MBINS)] = 1.0
    Z = (X - mu) / sd
    th = np.zeros(Z.shape[1])  # bin one-hots act as per-bin intercepts
    for _ in range(50):  # Newton with a small ridge
        p = 1 / (1 + np.exp(-(Z @ th)))
        g = Z.T @ (w * (p - y)) + 1e-3 * th
        H = (Z * (w * p * (1 - p))[:, None]).T @ Z + 1e-3 * np.eye(len(th))
        th -= np.linalg.solve(H, g)
    return dict(theta=th.tolist(), mu=mu.tolist(), sd=sd.tolist())


def rule_logit(fit, thr=0.5):
    th, mu, sd = np.array(fit["theta"]), np.array(fit["mu"]), np.array(fit["sd"])

    def f(r):
        z = (design(r) - mu) / sd
        p = 1 / (1 + np.exp(-(z @ th)))
        return (r["m"] >= 3) & (p >= thr)
    return f


def adaptive_run(r, N, tau, delta, delta2, decay):
    """Sequential run with per-request state. Returns steps, tokens, substituted steps, first step index where the
    decision differs from the plain gate (m >= N and conf_3 < tau), or None."""
    n = len(r["walk"])
    s = 0.0
    p, steps, toks, subs, first_diff = 0, 0, 0, 0, None
    fresh = r["kind"] == "fresh"
    while (p < r["n_out"] - 1) if fresh else (p < n and r["valid"][p]):
        has = r["m"][p] >= N
        gate = has and r["conf"][p, 2] < tau
        use = has and (r["conf"][p, 2] < tau or s > delta) and not (s < -delta2)
        if use != gate and first_diff is None:
            first_diff = steps
        a = int(r["chain"][p] if use else r["walk"][p])
        subs += use
        # evidence: first slot d where chain and walk differ, revealed iff d <= a (accepted drafts + bonus)
        if has:
            diff = np.nonzero(r["ctok"][p] != r["wtok"][p])[0]
            if len(diff):
                d = int(diff[0])
                if d <= a and r["t7"][p, d] >= 0:
                    x = 1.0 if r["ctok"][p, d] == r["t7"][p, d] else (-1.0 if r["wtok"][p, d] == r["t7"][p, d] else 0.0)
                    s = decay * s + x
        steps += 1
        toks += 1 + a
        p += 1 + a
    if fresh:
        toks = r["n_out"]
    return steps, toks, subs, first_diff


def eval_adaptive(R, cfg):
    sw = tw = sc = tc = 0
    worse = subs = 0
    fd = []
    for r in R:
        if r["kind"] == "prompt":
            s0, t0, _ = seq_prompt(r["walk"], r["valid"])
        else:
            s0, t0, _ = seq_fresh(r["walk"], r["n_out"])
        s1, t1, su, f = adaptive_run(r, *cfg)
        sw, tw, sc, tc = sw + s0, tw + t0, sc + s1, tc + t1
        worse += (t1 / s1) < (t0 / s0) - 1e-12
        subs += su
        fd.append(f)
    got = [x for x in fd if x is not None]
    return dict(gain=100 * ((tc / sc) / (tw / sw) - 1), worse=int(worse), sub_share=100 * subs / sc, n=len(R),
                first_diff_median=float(np.median(got)) if got else None, differs_in=len(got))


ADAPT_GRID = [(N, 0.7, dl, d2, dc) for N in (5, 8, 12) for dl in (0.5, 1.0, 2.0) for d2 in (1.0, 2.0, np.inf) for dc in (0.8, 0.9)]


def fit_adaptive(R):
    return max(ADAPT_GRID, key=lambda c: eval_adaptive(R, c)["gain"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="/opt/dlami/nvme/okc/b115/main/dense__none__r0")
    ap.add_argument("--fresh", default="/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0")
    ap.add_argument("--records", default="/opt/dlami/nvme/okc/records/fresh1")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    t0 = time.time()
    P, F = build(args.prompt, args.fresh, args.records)
    halves = [[r for i, r in enumerate(P) if i % 2 == 0], [r for i, r in enumerate(P) if i % 2 == 1]]
    lines = []
    pr = lines.append
    pr(f"b115-H: {len(P)} prompt records, {len(F)} fresh1 turns (built in {time.time() - t0:.0f}s)")
    fams = {"(b) likelihood ratio": (fit_lr, lambda p: rule_lr(p["N"], p["k"], p["betas"])),
            "(c) gate OR pc_1>=rho": (fit_or, lambda p: rule_or(p["N"], p["tau"], p["rho"])),
            "(d) logistic p>=0.5": (fit_logit, lambda p: rule_logit(p))}
    out = {"families": {}}

    def report(name, rules_by_half, rule_all, params):
        # held-out prompt: each half scored with the other half's fit
        heldR = [(halves[h], rules_by_half[1 - h]) for h in (0, 1)]
        tot = {}
        for sub, flt in (("pooled", lambda r: True), ("agentic", lambda r: r["group"] == "agentic"),
                         ("gen1", lambda r: r["group"] == "general")):
            sw = tw = sc = tc = 0
            worse = subs = 0
            for Rh, rule in heldR:
                for r in Rh:
                    if not flt(r):
                        continue
                    use = rule(r)
                    acc = np.where(use, r["chain"], r["walk"])
                    s0, t0_, _ = seq_prompt(r["walk"], r["valid"])
                    s1, t1, vis = seq_prompt(acc, r["valid"])
                    sw, tw, sc, tc = sw + s0, tw + t0_, sc + s1, tc + t1
                    worse += (t1 / s1) < (t0_ / s0) - 1e-12
                    subs += int(use[np.array(vis, dtype=np.int64)].sum())
            tot[sub] = dict(gain=100 * ((tc / sc) / (tw / sw) - 1), worse=int(worse), sub_share=100 * subs / sc)
        fr = evaluate(F, rule_all)
        frA, frB = evaluate(F, rules_by_half[0]), evaluate(F, rules_by_half[1])
        out["families"][name] = dict(params=params, heldout=tot, fresh=fr, fresh_fitA=frA, fresh_fitB=frB)
        pr(f"  {name:<24} | held-out prompt {tot['pooled']['gain']:+6.2f}% (worse {tot['pooled']['worse']}/41, sub {tot['pooled']['sub_share']:.1f}%) | "
           f"agentic {tot['agentic']['gain']:+6.2f}% | gen1 {tot['gen1']['gain']:+6.2f}% | fresh1 {fr['gain']:+6.2f}% "
           f"(worse {fr['worse']}/{len(F)}, sub {fr['sub_share']:.1f}%; with half fits {frA['gain']:+.2f} / {frB['gain']:+.2f}, "
           f"worse {frA['worse']} / {frB['worse']})")
        pr(f"      params: {params}")

    pr("")
    pr("rule | held-out sequential tokens/step gain vs walk on prompt text (pooled, records worse, steps substituted) | agentic | gen1 | fresh1")
    g = rule_gate()
    report("(a) job-G gate", [g, g], g, "conf_3 < 0.7, m >= 12 (fixed)")
    hind = lambda r: r["chain"] > r["walk"]
    report("hindsight max(walk,chain)", [hind, hind], hind, "oracle, not implementable")
    for name, (fit, mk) in fams.items():
        pA, pB, pAll = fit(halves[0]), fit(halves[1]), fit(P)
        report(name, [mk(pA), mk(pB)], mk(pAll), dict(fitA=pA, fitB=pB, fitAll=pAll))
    # (e) adaptive per-request rule
    cA, cB, cAll = fit_adaptive(halves[0]), fit_adaptive(halves[1]), fit_adaptive(P)
    held = {}
    for sub, flt in (("pooled", lambda r: True), ("agentic", lambda r: r["group"] == "agentic"),
                     ("gen1", lambda r: r["group"] == "general")):
        parts = [eval_adaptive([r for r in halves[h] if flt(r)], [cB, cA][h]) for h in (0, 1)]
        # pool the two held-out halves exactly: recompute on the union with per-half configs
        sw = tw = sc = tc = 0
        worse = subs = 0
        fds = []
        for h in (0, 1):
            cfg = [cB, cA][h]
            for r in halves[h]:
                if not flt(r):
                    continue
                s0, t0_, _ = seq_prompt(r["walk"], r["valid"])
                s1, t1, su, f = adaptive_run(r, *cfg)
                sw, tw, sc, tc = sw + s0, tw + t0_, sc + s1, tc + t1
                worse += (t1 / s1) < (t0_ / s0) - 1e-12
                subs += su
                fds.append(f)
        got = [x for x in fds if x is not None]
        held[sub] = dict(gain=100 * ((tc / sc) / (tw / sw) - 1), worse=int(worse), sub_share=100 * subs / sc,
                         first_diff_median=float(np.median(got)) if got else None, differs_in=len(got), of=len(fds))
    fr = eval_adaptive(F, cAll)
    frA, frB = eval_adaptive(F, cA), eval_adaptive(F, cB)
    out["families"]["(e) adaptive"] = dict(params=dict(fitA=cA, fitB=cB, fitAll=cAll), heldout=held, fresh=fr)
    h0 = held["pooled"]
    pr(f"  {'(e) adaptive':<24} | held-out prompt {h0['gain']:+6.2f}% (worse {h0['worse']}/41, sub {h0['sub_share']:.1f}%) | "
       f"agentic {held['agentic']['gain']:+6.2f}% | gen1 {held['gen1']['gain']:+6.2f}% | fresh1 {fr['gain']:+6.2f}% "
       f"(worse {fr['worse']}/{len(F)}, sub {fr['sub_share']:.1f}%; with half fits {frA['gain']:+.2f} / {frB['gain']:+.2f}, "
       f"worse {frA['worse']} / {frB['worse']})")
    pr(f"      params (N, tau, delta, delta2, decay): fitA {cA} fitB {cB} fitAll {cAll}")
    pr(f"      steps into a reply before the decision first differs from the plain gate (same N, tau): median "
       f"{h0['first_diff_median']} on prompt text ({h0['differs_in']} of {h0['of']} records ever differ), "
       f"{fr['first_diff_median']} on fresh1 ({fr['differs_in']} of {len(F)} turns)")
    pr("      full adaptive grid on all 41 records / fresh1 (gain, worse):")
    for c in ADAPT_GRID:
        a, f = eval_adaptive(P, c), eval_adaptive(F, c)
        pr(f"        N{c[0]} tau{c[1]} delta{c[2]} delta2{c[3]} decay{c[4]}: prompt {a['gain']:+.2f}% ({a['worse']}/41) | "
           f"fresh {f['gain']:+.2f}% ({f['worse']}/9) | sub {a['sub_share']:.1f}% / {f['sub_share']:.1f}%")
    pr(f"(total {time.time() - t0:.0f}s)")
    txt = "\n".join(lines)
    print(txt)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1, default=str)
        open(args.json[:-5] + ".txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
