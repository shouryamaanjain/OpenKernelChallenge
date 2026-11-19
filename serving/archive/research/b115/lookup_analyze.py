#!/usr/bin/env python3
"""b115 extension: request-local prompt lookup inside the DFlash2 selector lattice (offline, CPU only).

    python3 research/b115/lookup_analyze.py /opt/dlami/nvme/okc/b115/main/dense__none__r0 [--json out.json]

Per dumped block (anchor at position P, drafts for P+1..P+7):
  lookup chain: longest suffix (n in 16, 12, 8, 5, 3: rig/traces/pld_sim.py Index, reused verbatim) of the
  request's tokens up to and including the anchor P whose LATEST earlier occurrence lies inside the last 16,384
  tokens; chain = the up-to-7 tokens that followed that occurrence (never past the anchor). n_min filters it.
Policies (accepted drafts = leading matches with the actual next tokens, as in serving's greedy verify):
  P0 greedy walk (stock); P1 DP walk (T=1); P2 substitution (chain if n >= n_min, padded after its end by the
  greedy walk continued from the chain's last token when that token is in the lattice, else by the greedy
  path's own tokens); P3 boosted DP (+beta on every lattice edge that follows the chain, then DP at T=1);
  P4 chooser as specified (DP value V vs the chain's expected length under the same boosted probabilities,
  chain truncated at its first out-of-lattice token) -- degenerate by construction (V >= that expectation),
  checked numerically; P4e empirical chooser (P1 path vs P2 proposal, or P3 path vs P2 proposal: expected
  acceptance of each read from tables fitted on the other half of the records); P5 hindsight max(P0, P2).
Fitted parameters (n_min, beta, chooser tables) are fitted on one half of the records and evaluated on the
other (2-fold, alternating records in sorted order), exactly like the calibrated temperature in analyze.py.
"""
import argparse
import json
import os
import struct
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import dp_idx, greedy_idx, lead, load, oracle, seq_sim, softmax, tokens_of  # noqa: E402

# pld_sim imports pyarrow / tokenizers at module level (only its CLI needs them); stub them to reuse Index.
for m in ("pyarrow", "pyarrow.parquet", "tokenizers"):
    sys.modules.setdefault(m, types.ModuleType(m))
sys.modules["tokenizers"].Tokenizer = object
sys.path.insert(0, "/home/ubuntu/okc-work/serving/rig/traces")
from pld_sim import Index  # noqa: E402

NS = [16, 12, 8, 5, 3]
WINDOW = 16384
RECORDS = "/opt/dlami/nvme/okc/records"
BETAS = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, np.inf]
NMINS = [3, 5, 8, 16]
INF_BOOST = 1e4


def read_prompt_ids(rec):
    path = os.path.join(RECORDS, rec, "000", "record.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        e = hdr["prompt_ids"]
        assert e["dtype"] == "I32", e
        s, t = e["data_offsets"]
        f.seek(8 + n + s)
        return np.frombuffer(f.read(t - s), dtype=np.int32).astype(np.int64)


def chains_for(ids, positions):
    """positions sorted ascending (anchor positions). Returns n_long [N] (0 = none) and chain [N,7] (-2 pad)."""
    idx = Index(NS)
    out_n = np.zeros(len(positions), dtype=np.int64)
    out_c = np.full((len(positions), 7), -2, dtype=np.int64)
    seq_np = ids
    for i, P in enumerate(positions):
        while len(idx.seq) < P + 1:
            idx.append(int(ids[len(idx.seq)]))
        L = len(idx.seq)
        for n in NS:
            j = idx.prev[n]
            if j >= 0 and j - n + 1 >= L - WINDOW:
                ch = seq_np[j + 1: min(j + 8, L)]
                out_n[i] = n
                out_c[i, : len(ch)] = ch
                break
    return out_n, out_c


def chain_len(chain):
    return (chain >= 0).sum(1)


def pad_with_greedy(cand, scores, chain, use):
    """P2 tokens: chain where use, padded after its end by the greedy walk continued from the chain's last token
    (when in the lattice) or by the greedy path's own tokens; greedy path where not use."""
    gi = greedy_idx(scores)
    gt = tokens_of(cand, gi)
    out = gt.copy()
    K = chain_len(chain)
    for i in np.nonzero(use)[0]:
        k = int(K[i])
        out[i, :k] = chain[i, :k]
        if k < 7:
            hit = np.nonzero(cand[i, k - 1] == chain[i, k - 1])[0]
            if len(hit):
                p = int(hit[0])
                for j in range(k, 7):
                    p = int(scores[i, j, p].argmax())
                    out[i, j] = cand[i, j, p]
            # else: keep the greedy path's tokens for slots k..6
    return out


def boost_mask(cand, chain):
    """mask[n,j,p,c]: edge (slot j, parent row p, candidate c) follows the chain."""
    mc = cand == chain[:, :, None]  # [N,7,16]
    N, S, K = cand.shape
    parent = np.ones((N, S, K), dtype=bool)
    parent[:, 1:] = mc[:, :-1]
    return parent[:, :, :, None] & mc[:, :, None, :]


def boosted_scores(scores, mask, beta):
    if beta == 0:
        return scores.astype(np.float64)
    b = INF_BOOST if np.isinf(beta) else beta
    return scores.astype(np.float64) + b * mask


def path_expect(P, idx):
    """sum_k prod_{j<=k} P[j, prev, idx_j] (prev = row 0 for slot 0)."""
    N, S = idx.shape
    ar = np.arange(N)
    prev = np.zeros(N, dtype=np.int64)
    run = np.ones(N)
    tot = np.zeros(N)
    for j in range(S):
        run = run * P[ar, j, prev, idx[:, j]]
        tot += run
        prev = idx[:, j]
    return tot


def chain_in_lattice_idx(cand, chain):
    """index of chain token j in cand[j] (or -1), and the length of the leading in-lattice run."""
    hit = cand == chain[:, :, None]
    has = hit.any(-1)
    ci = np.where(has, hit.argmax(-1), -1)
    kin = np.cumprod(has.astype(np.int64), axis=1).sum(1)
    return ci, kin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    recs = load(args.dir)
    out = {"window": WINDOW, "ns": NS}
    for r in recs:
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        assert (ids[r["pos"]] == r["anchor"]).all(), rec
        r["n_long"], r["chain"] = chains_for(ids, r["pos"].tolist())
        sc, cd, t7 = r["scores"], r["cand"].astype(np.int64), r["true7"]
        r["acc_g"] = lead(tokens_of(cd, greedy_idx(sc)), t7)
        di, V = dp_idx(sc, 1.0)
        r["acc_dp"] = lead(tokens_of(cd, di), t7)
        r["V_dp"] = V
        r["p0"] = softmax(sc[:, 0, 0, :], 1.0)[np.arange(len(t7)), greedy_idx(sc)[:, 0]]
        r["acc_or"] = oracle(cd, t7)
        ch = r["chain"]
        r["chain_acc"] = lead(np.where(ch >= 0, ch, -3), t7)  # leading matches of the bare chain
        has = r["n_long"] > 0
        p2_all = pad_with_greedy(cd, sc, ch, has)
        r["acc_p2_all"] = lead(p2_all, t7)  # P2 with n_min = 3 (any chain)
        ci, kin = chain_in_lattice_idx(cd, np.where(ch >= 0, ch, -3))
        r["kin"] = kin
        r["chain_in_slot"] = (ci >= 0) & (ch >= 0)
        mask = boost_mask(cd, np.where(ch >= 0, ch, -3))
        r["acc_p3"] = {}
        r["p4_choose_chain"] = {}
        r["V_p3"] = {}
        for beta in BETAS:
            bs = boosted_scores(sc, mask, beta)
            bi, bV = dp_idx(bs, 1.0)
            r["acc_p3"][beta] = lead(tokens_of(cd, bi), t7)
            r["V_p3"][beta] = bV
            # P4 literal: chain expectation (truncated at first out-of-lattice token) under boosted P
            Pb = softmax(bs, 1.0)
            ci_t = np.where(ci >= 0, ci, 0)
            N = len(t7)
            ar = np.arange(N)
            prev = np.zeros(N, dtype=np.int64)
            run = np.ones(N)
            Ech = np.zeros(N)
            for j in range(7):
                alive = (kin > j)
                run = np.where(alive, run * Pb[ar, j, prev, ci_t[:, j]], 0.0)
                Ech += run
                prev = ci_t[:, j]
            r["p4_choose_chain"][beta] = has & (Ech > bV + 1e-12)
        r["E_chain_model"] = None
    # ---------- helpers ----------
    VV = lambda r: r["valid"]
    folds = [[i for i in range(len(recs)) if i % 2 == 0], [i for i in range(len(recs)) if i % 2 == 1]]

    def acc_p2(r, nmin):
        use = r["n_long"] >= nmin
        return np.where(use, r["acc_p2_all"], r["acc_g"])

    def acc_p3(r, nmin, beta):
        use = r["n_long"] >= nmin
        return np.where(use, r["acc_p3"][beta], r["acc_dp"])  # without a chain P3 is P1

    def total(ix, f):
        return float(sum(f(recs[i])[VV(recs[i])].sum() for i in ix))

    def npos(ix):
        return int(sum(VV(recs[i]).sum() for i in ix))

    # ---------- lookup chain statistics ----------
    allix = list(range(len(recs)))
    N_all = npos(allix)
    stats = {}
    for nmin in NMINS:
        ex = np.concatenate([(recs[i]["n_long"] >= nmin)[VV(recs[i])] for i in allix])
        ca = np.concatenate([recs[i]["chain_acc"][VV(recs[i])] for i in allix])
        cl = np.concatenate([chain_len(recs[i]["chain"])[VV(recs[i])] for i in allix])
        ga = np.concatenate([recs[i]["acc_g"][VV(recs[i])] for i in allix])
        stats[nmin] = dict(chain_exists_pct=100 * float(ex.mean()), chain_lead_mean=float(ca[ex].mean()) if ex.any() else None,
                           chain_full7_pct=100 * float((ca[ex] == 7).mean()) if ex.any() else None,
                           chain_len_mean=float(cl[ex].mean()) if ex.any() else None,
                           greedy_lead_same_blocks=float(ga[ex].mean()) if ex.any() else None,
                           chain_lead_hist=[int((ca[ex] == k).sum()) for k in range(8)])
    out["chain_stats_by_nmin"] = stats
    # by exact match length
    out["by_match_len"] = []
    nl = np.concatenate([recs[i]["n_long"][VV(recs[i])] for i in allix])
    ga = np.concatenate([recs[i]["acc_g"][VV(recs[i])] for i in allix])
    dpa = np.concatenate([recs[i]["acc_dp"][VV(recs[i])] for i in allix])
    ca = np.concatenate([recs[i]["chain_acc"][VV(recs[i])] for i in allix])
    p2a = np.concatenate([recs[i]["acc_p2_all"][VV(recs[i])] for i in allix])
    p0 = np.concatenate([recs[i]["p0"][VV(recs[i])] for i in allix])
    for n in [0] + NS[::-1]:
        m = nl == n
        if not m.any():
            continue
        out["by_match_len"].append(dict(n=n, blocks=int(m.sum()), share_pct=100 * float(m.mean()),
                                        greedy=float(ga[m].mean()), dp=float(dpa[m].mean()),
                                        chain=float(ca[m].mean()) if n else None, p2=float(p2a[m].mean()),
                                        p5=float(np.maximum(ga[m], p2a[m]).mean())))
    # top-16 membership of lookup tokens per slot
    cis = np.concatenate([recs[i]["chain_in_slot"][VV(recs[i])] for i in allix])
    chs = np.concatenate([recs[i]["chain"][VV(recs[i])] for i in allix])
    t7 = np.concatenate([recs[i]["true7"][VV(recs[i])] for i in allix])
    out["lookup_token_in_top16"] = []
    for nmin in NMINS:
        m = nl >= nmin
        row = {"n_min": nmin}
        for j in range(7):
            present = m & (chs[:, j] >= 0)
            correct = present & (chs[:, j] == t7[:, j]) & np.all(chs[:, :j] == t7[:, :j], axis=1)
            row[f"slot{j}"] = 100 * float(cis[present, j].mean()) if present.any() else None
            row[f"slot{j}_when_chain_right"] = 100 * float(cis[correct, j].mean()) if correct.any() else None
        out["lookup_token_in_top16"].append(row)

    # ---------- fit n_min / beta on one half, evaluate on the other ----------
    def fit_p2(ix):
        return max(NMINS, key=lambda nm: total(ix, lambda r: acc_p2(r, nm)))

    def fit_p3(ix):
        best = None
        for nm in NMINS:
            for b in BETAS:
                v = total(ix, lambda r: acc_p3(r, nm, b))
                if best is None or v > best[0]:
                    best = (v, nm, b)
        return best[1], best[2]

    def bin_v(v):
        return np.minimum((v / 0.25).astype(np.int64), 28)

    def fit_chooser(ix, lattice_acc, lattice_V):
        """Tables: mean realised acceptance of the lattice path by V bin; of the P2 proposal by (n_long, kin)."""
        vb = np.concatenate([bin_v(lattice_V(recs[i]))[VV(recs[i])] for i in ix])
        la = np.concatenate([lattice_acc(recs[i])[VV(recs[i])] for i in ix])
        tabV = np.full(29, np.nan)
        for b in range(29):
            m = vb == b
            if m.sum() >= 20:
                tabV[b] = la[m].mean()
        # fill gaps by nearest
        good = np.nonzero(~np.isnan(tabV))[0]
        for b in range(29):
            if np.isnan(tabV[b]):
                tabV[b] = tabV[good[np.argmin(np.abs(good - b))]]
        nlx = np.concatenate([recs[i]["n_long"][VV(recs[i])] for i in ix])
        kx = np.concatenate([recs[i]["kin"][VV(recs[i])] for i in ix])
        pa = np.concatenate([recs[i]["acc_p2_all"][VV(recs[i])] for i in ix])
        tabC = {}
        for n in NS:
            for k in range(8):
                m = (nlx == n) & (kx == k)
                if m.sum() >= 20:
                    tabC[(n, k)] = float(pa[m].mean())
            mm = nlx == n
            tabC[(n, -1)] = float(pa[mm].mean()) if mm.any() else 0.0
        return tabV, tabC

    def apply_chooser(r, tabV, tabC, lattice_acc, lattice_V):
        eV = tabV[bin_v(lattice_V(r))]
        eC = np.array([tabC.get((int(n), int(k)), tabC.get((int(n), -1), 0.0)) if n > 0 else -1.0
                       for n, k in zip(r["n_long"], r["kin"])])
        pick = eC > eV
        return np.where(pick, r["acc_p2_all"], lattice_acc(r)), pick

    held = {}
    fitted = []
    for f in range(2):
        train, test = folds[1 - f], folds[f]
        nm2 = fit_p2(train)
        nm3, b3 = fit_p3(train)
        tabV1, tabC1 = fit_chooser(train, lambda r: r["acc_dp"], lambda r: r["V_dp"])
        tabV3, tabC3 = fit_chooser(train, lambda r: acc_p3(r, nm3, b3), lambda r: np.where(r["n_long"] >= nm3, r["V_p3"][b3], r["V_dp"]))
        fitted.append(dict(test_fold=f, p2_nmin=nm2, p3_nmin=nm3, p3_beta=b3))
        for i in test:
            r = recs[i]
            r["H_p2"] = acc_p2(r, nm2)
            r["H_p3"] = acc_p3(r, nm3, b3)
            r["H_p4e1"], r["pick1"] = apply_chooser(r, tabV1, tabC1, lambda r: r["acc_dp"], lambda r: r["V_dp"])
            l3 = lambda r: acc_p3(r, nm3, b3)
            v3 = lambda r: np.where(r["n_long"] >= nm3, r["V_p3"][b3], r["V_dp"])
            r["H_p4e3"], r["pick3"] = apply_chooser(r, tabV3, tabC3, l3, v3)
            r["H_p4lit"] = np.where(r["p4_choose_chain"][b3] & (r["n_long"] >= nm3), r["acc_p2_all"], acc_p3(r, nm3, b3))
            r["H_p5"] = np.maximum(r["acc_g"], r["H_p2"])
            r["H_p5_3"] = np.maximum(r["acc_g"], r["acc_p2_all"])
    out["fitted"] = [{k: (str(v) if isinstance(v, float) and np.isinf(v) else v) for k, v in d.items()} for d in fitted]
    out["p4_literal_ever_picks_chain"] = {str(b): int(sum((recs[i]["p4_choose_chain"][b] & VV(recs[i])).sum() for i in allix))
                                          for b in BETAS}

    pols = {"P0 greedy": lambda r: r["acc_g"], "P1 DP": lambda r: r["acc_dp"],
            "P2 substitution (held-out n_min)": lambda r: r["H_p2"],
            "P3 boosted DP (held-out n_min, beta)": lambda r: r["H_p3"],
            "P4 literal chooser (held-out)": lambda r: r["H_p4lit"],
            "P4e chooser P1-path vs chain (held-out tables)": lambda r: r["H_p4e1"],
            "P4e chooser P3-path vs chain (held-out tables)": lambda r: r["H_p4e3"],
            "P5 hindsight max(P0, P2[held-out n_min])": lambda r: r["H_p5"],
            "P5 hindsight max(P0, P2[n_min=3])": lambda r: r["H_p5_3"],
            "lattice oracle": lambda r: r["acc_or"]}

    def summarize(ix):
        res = {}
        g = total(ix, pols["P0 greedy"])
        n = npos(ix)
        sg = [seq_sim(recs[i]["pos"], recs[i]["acc_g"], recs[i]["valid"]) for i in ix]
        G = sum(t for _, t in sg) / sum(s for s, _ in sg)
        for name, f in pols.items():
            t = total(ix, f)
            sq = [seq_sim(recs[i]["pos"], f(recs[i]), recs[i]["valid"]) for i in ix]
            D = sum(t2 for _, t2 in sq) / sum(s for s, _ in sq)
            res[name] = dict(acc_per_block=t / n, gain_pct=100 * (t / g - 1), seq_tps=D, seq_gain_pct=100 * (D / G - 1))
        return res

    groups = {"all": allix, "agentic(place1)": [i for i in allix if recs[i]["group"] == "agentic"],
              "general(gen1)": [i for i in allix if recs[i]["group"] == "general"]}
    out["policies"] = {g: summarize(ix) for g, ix in groups.items() if ix}
    # share of P5's gain captured
    a = out["policies"]["all"]
    p5g = a["P5 hindsight max(P0, P2[held-out n_min])"]["gain_pct"]
    out["share_of_P5_gain_pct"] = {k: 100 * v["gain_pct"] / p5g for k, v in a.items() if p5g > 0}
    # full grids on all records (in-sample, for the n_min / beta table)
    out["grid_p2_all"] = {nm: 100 * (total(allix, lambda r: acc_p2(r, nm)) / total(allix, pols["P0 greedy"]) - 1) for nm in NMINS}
    out["grid_p3_all"] = {f"nmin{nm}_beta{b}": 100 * (total(allix, lambda r: acc_p3(r, nm, b)) / total(allix, pols["P0 greedy"]) - 1)
                          for nm in NMINS for b in BETAS}
    # seq grid for P2 / P3 per n_min (in-sample)
    # where the gain sits: by match length and by greedy first-slot probability (held-out policies)
    def cat(key_or_f):
        return np.concatenate([(key_or_f(recs[i]))[VV(recs[i])] for i in allix])

    acc = {k: cat(f) for k, f in pols.items()}
    out["gain_by_match_len"] = []
    for n in [0] + NS[::-1]:
        m = nl == n
        if not m.any():
            continue
        out["gain_by_match_len"].append(dict(n=n, blocks=int(m.sum()), **{k: float(v[m].mean() - acc["P0 greedy"][m].mean()) for k, v in acc.items()}))
    out["gain_by_p0"] = []
    bins = [0, 0.3, 0.5, 0.7, 0.9, 0.99, 1.0001]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p0 >= lo) & (p0 < hi)
        if not m.any():
            continue
        out["gain_by_p0"].append(dict(bin=f"[{lo},{min(hi, 1.0)})", blocks=int(m.sum()),
                                      **{k: float(v[m].mean() - acc["P0 greedy"][m].mean()) for k, v in acc.items()}))
    pick1 = cat(lambda r: r["pick1"])
    pick3 = cat(lambda r: r["pick3"])
    out["chooser_pick_chain_pct"] = dict(p4e1=100 * float(pick1.mean()), p4e3=100 * float(pick3.mean()))
    # bootstrap over records for the main policies (held-out)
    rng = np.random.default_rng(1234)
    per = {k: np.array([f(recs[i])[VV(recs[i])].sum() for i in allix], float) for k, f in pols.items()}
    out["boot_gain_ci95"] = {}
    for k in pols:
        bs = []
        for _ in range(3000):
            ix = rng.integers(0, len(recs), len(recs))
            bs.append(per[k][ix].sum() / per["P0 greedy"][ix].sum() - 1)
        out["boot_gain_ci95"][k] = [100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
    txt = json.dumps(out, indent=1, default=str)
    if args.json:
        open(args.json, "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
