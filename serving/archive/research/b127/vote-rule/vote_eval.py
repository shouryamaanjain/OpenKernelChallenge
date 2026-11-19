#!/usr/bin/env python3
"""b127 vote-rule: evaluate occurrence-VOTE lookup rules against the two-occurrence consensus rule. CPU only.

    cd /home/ubuntu/okc-work/serving && python3 -B research/b127/vote-rule/vote_eval.py [--boot 4000] [--splits 200]

Inputs: research/b127/consensus-ref/features.pkl (walk / latest-chain features) + occ.pkl (vote_build.py summaries).
Families of candidate occurrences per anchor (kernel: each occurrence = one bounded search pass over the ring):
  same  : the K latest occurrences with the SAME capped match length m as the latest-longest one (K passes);
  mixed : the K best kernel keys (m * W + pos) whatever their length; effective length = the K-th key's length;
  astra : longest length L2 in 3..16 with >= 2 occurrences, all occurrences with match >= L2 (latest first).
Modes:
  cut   : propose the LATEST chain (as tonight); class = share of the other K-1 occurrences whose chain agrees with it
          past its fork with the walk (lead(C_k, C_0) > agree) >= theta -> FORK_AGREE else FORK_SPLIT;
  chain : propose the PLURALITY 7-token chain of the K (ties to the latest / best key); class = share of the K
          occurrences that agree with it through its first disagreement with the walk >= theta.
Without two candidates: the q26 union rule (latest chain, cutoff 0.95). Armed gate (m >= 12, p0p1p2 < 0.7)
unchanged and proposes the same chain as the fork. Effective match = length + agreement of the proposal >= 5.
Baselines: union (= every cutoff 0.95) and consensus (same, K = 2, cut, FORK_AGREE 0.999, FORK_SPLIT 0.5).
"""
import argparse
import itertools
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = "/home/ubuntu/okc-work/serving/research/b127/consensus-ref"
sys.path.insert(0, REF)
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
import consensus as CR  # noqa: E402
import spans as SP  # noqa: E402

THETAS = [0.01, 0.34, 0.5, 0.67, 0.75, 1.0]
FAS = [0.95, 0.99, 0.999, 2.0]
FSS = [0.0, 0.3, 0.5, 0.8, 0.95]
CONFIGS = ([("same", K, "cut") for K in (2, 3, 4, 5, 8, 512)] + [("same", K, "chain") for K in (3, 4, 5, 8, 512)]
           + [("mixed", K, "cut") for K in (2, 3, 4, 5, 8)] + [("mixed", K, "chain") for K in (2, 3, 4, 5, 8)]
           + [("astra", K, "chain") for K in (2, 3, 5, 512)])


def load():
    with open(os.path.join(REF, "features.pkl"), "rb") as f:
        P, F = pickle.load(f)
    with open(os.path.join(HERE, "occ.pkl"), "rb") as f:
        O = pickle.load(f)
    for r in P + F:
        r.update(O[r["name"]])
        r["armed"] = (r["m"] >= 12) & (np.prod(r["pw"][:, :3], axis=1) < 0.7)
    return P, F


def rule_acc(r, fam, K, mode, theta, fa, fs):
    """Accepted drafts per anchor under the vote rule (and the use mask)."""
    m, pw = r["m"], r["pw"]
    S = r["S"][(fam, K)]
    n, n_agree, accP, aP, supP = S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4]
    has = n >= 2
    if fam == "astra":
        Lm = r["l2"]
    elif fam == "mixed":
        Lm = r["mixed_len"][K]
    else:
        Lm = m
    if mode == "cut":
        share = np.where(has, n_agree / np.maximum(n - 1, 1), 0.0)
        a_p, acc_p = r["agree"], r["chain"]
    else:
        share = np.where(has, supP / np.maximum(n, 1), 0.0)
        a_p = np.where(has, aP, r["agree"])
        acc_p = np.where(has, accP, r["chain"])
    cutoff = np.where(has, np.where(share >= theta, fa, fs), 0.95)
    L = np.where(has, Lm, m)
    pf = CR.window_conf(pw, a_p, 1)
    fork = (L + a_p >= 5) & (pf < cutoff)
    use = (a_p < 7) & (m >= 3) & (L >= 3) & (r["armed"] | fork)
    return np.where(use, acc_p, r["walk"]), use


def union_acc(r):
    use = CR.rule_use(r)
    return np.where(use, r["chain"], r["walk"]), use


def cons_acc(r):
    use = CR.rule_use(r, 0.999, 0.5)
    return np.where(use, r["chain"], r["walk"]), use


def score_units(units, accf, spans=None):
    """[U, 4]: steps, tokens, substitutions, steps whose anchor is in the first 50 tokens (spans only)."""
    cache = {}
    out = []
    for idx, (r, sc, _) in enumerate(units):
        if id(r) not in cache:
            cache[id(r)] = accf(r)
        acc, use = cache[id(r)]
        s, t, vis = sc(acc)
        f50 = 0
        if spans is not None:
            f50 = int(((np.array(vis) - spans[idx]["k0"]) < 50).sum())
        out.append((s, t, int(use[np.array(vis, dtype=np.int64)].sum()) if vis else 0, f50))
    return np.array(out, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--aligned", action="store_true", help="set 4 = the spans aligned to a real reply (role prefilled, "
                    "first output token free; vote_fixed.seq_aligned); thresholds fitted on these")
    args = ap.parse_args()
    t0 = time.time()
    P, F = load()
    S, sp = CR.make_sets(P, F)
    keys = {k.split(" ")[0]: k for k in S}
    s1, s2, s3, s4, s5 = keys["1"], keys["2"], keys["3"], keys["4"], keys["5"]
    if args.aligned:
        from vote_fixed import seq_aligned
        S[s4] = [(u[0], (lambda acc, s=s_: seq_aligned(acc, s["k0"] + 3, s["L"] - 2)), u[2]) for u, s_ in zip(S[s4], sp)]
        sp = [dict(s_, k0=s_["k0"] + 3) for s_ in sp]
    SETS = [s4, s5, s3, s1, s2]
    rng = np.random.default_rng(1127)

    def run(accf):
        return {s: score_units(S[s], accf, sp if s == s4 else None) for s in SETS}

    base = dict(walk=run(lambda r: (r["walk"], np.zeros(len(r["m"]), bool))), union=run(union_acc), cons=run(cons_acc))
    print(f"baselines (steps): " + "; ".join(f"{nm}: " + ", ".join(f"{s.split(' (')[0]} {int(v[s][:, 0].sum())}" for s in SETS)
                                         + f", spans first50 {int(v[s4][:, 3].sum())}" for nm, v in base.items()))
    # identity checks: same/2/cut and same/2/chain(theta=1) reproduce consensus; any family at 0.95/0.95 = union
    for cfg in (("same", 2, "cut", 0.5, 0.999, 0.5), ("same", 2, "cut", 1.0, 0.999, 0.5)):
        x = run(lambda r, c=cfg: rule_acc(r, *c))
        for s in SETS:
            assert (x[s][:, 0] == base["cons"][s][:, 0]).all(), (cfg, s)
    print("identity: same/K=2/cut reproduces consensus on every unit of every set: OK")

    cells = list(itertools.product(THETAS, FAS, FSS))
    configs = CONFIGS if not args.quick else CONFIGS[:3]
    R = {}
    for cfg in configs:
        for th, fa, fs in cells:
            if cfg[2] == "cut" and cfg[1] == 2 and th not in (0.01,):
                continue  # K = 2 cut: share is 0 or 1, every theta in (0, 1] is the same rule
            R[(cfg, th, fa, fs)] = run(lambda r, c=cfg, th=th, fa=fa, fs=fs: rule_acc(r, *c, th, fa, fs))
        print(f"  {cfg} done ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(HERE, "grid_aligned.pkl" if args.aligned else "grid.pkl"), "wb") as f:
        pickle.dump(dict(R=R, base=base), f, protocol=4)

    cons = base["cons"]
    tps = lambda x: x[:, 1].sum() / x[:, 0].sum()  # noqa: E731

    def gain(x, b):
        return 100 * (b[:, 0].sum() / x[:, 0].sum() - 1)  # tokens per step gain (same tokens)

    # ---------------------------------------------------------------- record-level folds over the prompt records
    names = sorted({r["name"] for r in P})
    unit_rec = {s: np.array([u[0]["name"] for u in S[s]]) for s in (s4, s1, s2)}

    def fit(cands, recs):
        """argmin steps on set-4 spans of records recs, tie-break set 1 then set 2 (same records)."""
        best = None
        for key in cands:
            v = R[key]
            sc = tuple(v[s][np.isin(unit_rec[s], recs), 0].sum() for s in (s4, s1, s2))
            if best is None or sc < best[0]:
                best = (sc, key)
        return best[1]

    print("\n== per configuration: in-sample best cell (fitted on ALL prompt records' spans) and cross-fitted held-out")
    print("   gains are tokens/step v the consensus rule (+ = better), steps in brackets; first50 = set-4 steps whose "
          "anchor is in the first 50 tokens of the span")
    summary = []
    half_splits = []
    for _ in range(args.splits):
        perm = rng.permutation(len(names))
        half_splits.append((set(np.array(names)[perm[: len(names) // 2]]), set(np.array(names)[perm[len(names) // 2:]])))
    canon = (set(names[0::2]), set(names[1::2]))
    for cfg in configs:
        cands = [k for k in R if k[0] == cfg]
        full = fit(cands, names)
        v = R[full]
        # cross-fit on the canonical split: each half scored with the cell fitted on the other half
        xf = {}
        for s in (s4, s1, s2):
            arr = np.zeros_like(cons[s])
            for fit_h, test_h in (canon, canon[::-1]):
                kk = fit(cands, sorted(fit_h))
                msk = np.isin(unit_rec[s], sorted(test_h))
                arr[msk] = R[kk][s][msk]
            xf[s] = arr
        # many random splits: held-out set-4 gain v consensus (sum over both directions = every record once)
        hg, hg50 = [], []
        for A_, B_ in half_splits:
            arr = np.zeros_like(cons[s4])
            for fit_h, test_h in ((A_, B_), (B_, A_)):
                kk = fit(cands, sorted(fit_h))
                msk = np.isin(unit_rec[s4], sorted(test_h))
                arr[msk] = R[kk][s4][msk]
            hg.append(gain(arr, cons[s4]))
            hg50.append(100 * (cons[s4][:, 3].sum() / arr[:, 3].sum() - 1))
        hg, hg50 = np.array(hg), np.array(hg50)
        lo, hi = CR.boot_steps(cons[s4], xf[s4], clusters=list(unit_rec[s4]), n=args.boot)
        better = int((xf[s4][:, 0] < cons[s4][:, 0]).sum())
        worse = int((xf[s4][:, 0] > cons[s4][:, 0]).sum())
        row = dict(cfg=cfg, cell=full[1:], ins4=gain(v[s4], cons[s4]), ins50=100 * (cons[s4][:, 3].sum() / v[s4][:, 3].sum() - 1),
                   g5=gain(v[s5], cons[s5]), g3=gain(v[s3], cons[s3]), g1=gain(v[s1], cons[s1]), g2=gain(v[s2], cons[s2]),
                   xf4=gain(xf[s4], cons[s4]), xf1=gain(xf[s1], cons[s1]), xf2=gain(xf[s2], cons[s2]),
                   lo=lo, hi=hi, bw=(better, worse), hg=hg.mean(), hgp=(hg > 0).mean(),
                   hg50=hg50.mean(), steps4=int(v[s4][:, 0].sum()), steps5=int(v[s5][:, 0].sum()),
                   steps3=int(v[s3][:, 0].sum()), f50=int(v[s4][:, 3].sum()), xs4=int(xf[s4][:, 0].sum()))
        summary.append(row)
        print(f"   {cfg[0]:<5} K={cfg[1]:<3} {cfg[2]:<5} best(theta,FA,FS)={full[1:]}: in-sample set4 {row['ins4']:+.2f}% "
              f"({row['steps4']}), first50 {row['ins50']:+.2f}% ({row['f50']}); replies clipped {row['g5']:+.2f}% "
              f"({row['steps5']}), fresh {row['g3']:+.2f}% ({row['steps3']}); agentic {row['g1']:+.2f}%, general {row['g2']:+.2f}%")
        print(f"         held-out set4 (canonical split, cross-fitted) {row['xf4']:+.2f}% ({row['xs4']}) "
              f"95% [{lo:+.2f},{hi:+.2f}] (records), spans better/worse {better}/{worse}; "
              f"agentic {row['xf1']:+.2f}%, general {row['xf2']:+.2f}%; {args.splits} random splits: mean held-out set4 "
              f"{row['hg']:+.2f}% (P>0 {row['hgp']:.2f}), first50 {row['hg50']:+.2f}%", flush=True)
    with open(os.path.join(HERE, "summary_aligned.pkl" if args.aligned else "summary.pkl"), "wb") as f:
        pickle.dump(summary, f)
    print(f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
