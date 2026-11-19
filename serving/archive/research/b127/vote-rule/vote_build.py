#!/usr/bin/env python3
"""b127 vote-rule: per-anchor occurrence-vote features on top of consensus-ref/features.pkl. CPU only.

    cd /home/ubuntu/okc-work/serving && python3 -B research/b127/vote-rule/vote_build.py

For every anchor with longest match m >= 3 (as consensus-ref: capped at 16, latest among the longest):
  OCC  = earlier positions whose capped match length equals m, latest first (= kernel keys m*W+pos in key order);
         enumerated up to NALL (the "all" vote is capped there; the cap count is reported).
  L2   = longest length 3..16 with at least two earlier occurrences (= min(m, mlen of kernel key2)); OCC2 = positions
         with match length >= L2, latest first, up to NALL (Astra X2's candidate set).
  chain(i) = seq[i + 1 + (j mod (a - i))], j = 0..6 (= kernel LZ77 continuation); acc(i) = lead(chain, true7),
  w(i) = lead(chain, walk drafts).
Stored per anchor (prefix-friendly so every K is a slice): for the first KMAX occurrences of OCC the chain ids;
for OCC / OCC2 as a whole, the chains are reduced on the fly into the vote summaries for K = all (see vote_eval.py).
"""
import glob
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REF = "/home/ubuntu/okc-work/serving/research/b127/consensus-ref"
sys.path.insert(0, REF)
import spans as SP  # noqa: E402

CAP, NALL, KMAX = 16, 512, 8
PROMPT = "/opt/dlami/nvme/okc/b115/main/dense__none__r0"
FRESH = "/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0"


def hashes_prev(seq):
    """prev[n][a] = latest i < a with the same n-gram ending at i (n = 1..CAP), as research/b115/chooser_grid."""
    L = len(seq)
    rng = np.random.default_rng(7)
    base = np.uint64(int(rng.integers(1 << 40, 1 << 62)) | 1)
    x = (seq.astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    h = np.zeros(L, dtype=np.uint64)
    prev = {}
    with np.errstate(over="ignore"):
        for n in range(1, CAP + 1):
            hn = np.zeros(L, dtype=np.uint64)
            if n == 1:
                hn[:] = x
            else:
                hn[n - 1:] = h[n - 2: L - 1] * base + x[n - 1:]
            h = hn
            valid = np.arange(L) >= n - 1
            key = np.where(valid, hn, np.uint64(0))
            order = np.lexsort((np.arange(L), key))
            ks = key[order]
            same = np.zeros(L, dtype=bool)
            same[1:] = ks[1:] == ks[:-1]
            p = np.full(L, -1, dtype=np.int64)
            p[order[1:][same[1:]]] = order[:-1][same[1:]]
            p[~valid] = -1
            prev[n] = p
    return prev


def walk_chain(prev_n, a, limit):
    out = []
    i = int(prev_n[a])
    while i >= 0 and len(out) < limit:
        out.append(i)
        i = int(prev_n[i])
    full = i < 0
    return out, full


def chains_of(seq, P, a):
    P = np.asarray(P, dtype=np.int64)
    q = a - P
    j = np.arange(7)
    return seq[P[:, None] + 1 + (j[None, :] % q[:, None])]


def lead_rows(C, ref):
    return np.cumprod((C == ref[None, :]).astype(np.int64), axis=1).sum(1)


KS_SAME = (2, 3, 4, 5, 8, NALL)
KS_ASTRA = (2, 3, 5, NALL)
KS_MIXED = (2, 3, 4, 5, 8)


def summarize(C, a_lat, drafts, true7, K):
    """Vote summary of the first K rows of C (latest / best key first; rows with a negative id dropped except row 0).
    Returns n, n_agree (others with lead(C_k, C_0) > a_lat), accP, aP, supP (rows with lead(C_k, P) > aP), isP0."""
    C = C[:K]
    if len(C) > 1:
        keep = np.ones(len(C), bool)
        keep[1:] = C[1:].min(1) >= 0
        C = C[keep]
    n = len(C)
    g = lead_rows(C, C[0])
    n_agree = int((g[1:] > a_lat).sum())
    # plurality chain, ties to the earliest row (latest occurrence / best key)
    _, first, inv, cnt = np.unique(C, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).reshape(-1)
    best = max(range(len(cnt)), key=lambda u: (cnt[u], -first[u]))
    Pc = C[first[best]]
    aP = int(lead_rows(Pc[None], drafts)[0])
    accP = int(lead_rows(Pc[None], true7)[0])
    supP = int((lead_rows(C, Pc) > aP).sum())
    return n, n_agree, accP, aP, supP, int(first[best] == 0)


def build_one(r, seq, true7):
    prev = hashes_prev(seq)
    A = len(r["pos"])
    S = {}
    for fam, ks in (("same", KS_SAME), ("astra", KS_ASTRA), ("mixed", KS_MIXED)):
        for K in ks:
            S[(fam, K)] = np.zeros((A, 6), np.int64)
    l2 = np.zeros(A, np.int64)
    mixed_len = {K: np.zeros(A, np.int64) for K in KS_MIXED}
    capped = np.zeros(A, bool)
    nocc = np.zeros(A, np.int64)
    bad = 0
    for k in range(A):
        m = int(r["m"][k])
        if m < 3:
            continue
        a = int(r["pos"][k])
        dr, t7, al = r["drafts"][k], true7[k], int(r["agree"][k])
        P, full = walk_chain(prev[m], a, NALL)
        for i in P[:3]:
            if not np.array_equal(seq[i - m + 1: i + 1], seq[a - m + 1: a + 1]):
                bad += 1
        capped[k] = not full
        nocc[k] = len(P)
        C = chains_of(seq, P, a)
        for K in KS_SAME:
            S[("same", K)][k] = summarize(C, al, dr, t7, K)
        if len(P) >= 2:
            L2, C2 = m, C
        else:
            L2, C2 = 0, None
            for n in range(m - 1, 2, -1):
                i1 = int(prev[n][a])
                if i1 >= 0 and int(prev[n][i1]) >= 0:
                    L2 = n
                    P2, _ = walk_chain(prev[n], a, NALL)
                    C2 = chains_of(seq, P2, a)
                    break
        l2[k] = L2
        if L2:
            a2 = int(lead_rows(C2[:1], dr)[0])
            for K in KS_ASTRA:
                S[("astra", K)][k] = summarize(C2, a2, dr, t7, K)
        taken = list(P[:max(KS_MIXED)])
        ml = [m] * len(taken)
        seen = set(taken)
        n = m - 1
        while len(taken) < max(KS_MIXED) and n >= 3:
            Q, _ = walk_chain(prev[n], a, max(KS_MIXED) + len(seen))
            for i in Q:
                if i not in seen:
                    seen.add(i)
                    taken.append(i)
                    ml.append(n)
                    if len(taken) >= max(KS_MIXED):
                        break
            n -= 1
        Cm = chains_of(seq, taken, a)
        for K in KS_MIXED:
            S[("mixed", K)][k] = summarize(Cm, al, dr, t7, K)
            mixed_len[K][k] = min(ml[:K])
    return dict(S=S, l2=l2, mixed_len=mixed_len, capped=capped, nocc=nocc, true7=true7, bad=bad)


def check(r, d):
    """K=2 'same' must reproduce consensus-ref: n == 2 iff has2; n_agree == (g > agree)."""
    s2 = d["S"][("same", 2)]
    live = r["m"] >= 3
    assert ((s2[live, 0] == 2) == r["has2"][live]).all(), r["name"]
    h = r["has2"] & live
    assert (s2[h, 1] == (r["g"][h] > r["agree"][h])).all(), r["name"]
    assert (s2[live, 5] == 1).all() and (s2[live, 2] == r["chain"][live]).all(), r["name"]
    assert (s2[live, 3] == r["agree"][live]).all(), r["name"]


def main():
    t0 = time.time()
    with open(os.path.join(REF, "features.pkl"), "rb") as f:
        P, F = pickle.load(f)
    out = {}
    tot_bad = 0
    for r in P:
        z = np.load(os.path.join(PROMPT, r["name"] + ".npz"))
        o = np.argsort(z["pos"])
        assert (z["pos"][o] == r["pos"]).all()
        true7 = z["true7"][o]
        seq = SP.prompt_ids(r["rec"])
        d = build_one(r, seq, true7)
        # consistency: latest chain == consensus chain_tok; acc == r["chain"]
        check(r, d)
        out[r["name"]] = d
        tot_bad += d["bad"]
        print(f"{r['name']}: {len(r['pos'])} anchors, capped at NALL {int(d['capped'].sum())} "
              f"({time.time() - t0:.0f}s)", flush=True)
    for r in F:
        conv, turn = r["name"].split("/")
        f = [x for x in glob.glob(os.path.join(FRESH, "*.npz")) if x.endswith(f"__{conv}_{turn}.npz")]
        assert len(f) == 1, (r["name"], f)
        z = np.load(f[0])
        o = np.argsort(z["pos"])
        assert (z["pos"][o] == r["pos"]).all()
        rr = SP._read(os.path.join(SP.FRESH_RECORDS, conv, turn, "record.safetensors"), ("prompt_ids", "output_ids"))
        seq = np.concatenate([rr["prompt_ids"], rr["output_ids"]])
        d = build_one(r, seq, z["true7"][o])
        check(r, d)
        out[r["name"]] = d
        tot_bad += d["bad"]
        print(f"{r['name']}: {len(r['pos'])} anchors ({time.time() - t0:.0f}s)", flush=True)
    print(f"hash mismatches on verified occurrences: {tot_bad}")
    with open(os.path.join(HERE, "occ.pkl"), "wb") as f:
        pickle.dump(out, f, protocol=4)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
