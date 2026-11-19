#!/usr/bin/env python3
"""policy-search (b127): build per-anchor features for the walk-v-chain choice. CPU only.
Writes research/b127/policy-search/feat.pkl. Run with python3 -B (read-only source dirs).
Per anchor: m, chain (latest among the longest, cap 16, LZ77 self-extension), copy distance, occurrences of the matched
m-gram (up to OCC_MAX, latest first) with each continuation's agreement with the chain (g_k) and with the walk (h_k),
extended match length of the chosen occurrence (uncapped up to 256), the cap-64 choice, lattice features along the walk
path (p, entropy, margin, rank of the chain token), the chain path's own lattice probabilities, expected acceptance
under the lattice for walk and chain, and alternative proposals (re-walk after the chain's fork token, second
occurrence's continuation, cap-64 chain) with their accepted lengths."""
import glob, os, pickle, sys, time
import numpy as np
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
from analyze import load as load_prompt_dumps  # noqa
from chooser_grid import lead, prev_occurrence, CAP  # noqa
from fresh_report import read_ids  # noqa
from lookup_analyze import read_prompt_ids  # noqa

PROMPT = "/opt/dlami/nvme/okc/b115/main/dense__none__r0"
FRESH = "/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0"
RECORDS = "/opt/dlami/nvme/okc/records/fresh1"
OCC_MAX = 32
EXT_MAX = 256
OUT = "/home/ubuntu/okc-work/serving/research/b127/policy-search/feat.pkl"


def cont(seq, i, a):
    q = a - i
    c = []
    for j in range(7):
        c.append(int(seq[i + 1 + j]) if j < q else c[j - q])
    return c


def ext_len(seq, i, a, cap=EXT_MAX):
    mm = 0
    while mm < cap and i - mm >= 0 and seq[i - mm] == seq[a - mm]:
        mm += 1
    return mm


def lead1(c, t):
    k = 0
    while k < 7 and c[k] == t[k]:
        k += 1
    return k


def match_feats(seq, anchors, prev, drafts, true7):
    A = len(anchors)
    m = np.zeros(A, dtype=np.int64); ii = np.full(A, -1, dtype=np.int64)
    for n in range(1, CAP + 1):
        p = prev[n][anchors]; ok = p >= 0
        m[ok] = n; ii[ok] = p[ok]
    ch = np.full((A, 7), -2, dtype=np.int64)
    out = {k: np.full(A, -1, dtype=np.int64) for k in ("dist", "g2", "g3", "nocc", "nagree_past", "nwalk_sup", "nwalk_sup_dist", "mext", "m64", "dist64", "g2lead", "c64lead", "c2tok_eq_walk")}
    c2 = np.full((A, 7), -2, dtype=np.int64); c64 = np.full((A, 7), -2, dtype=np.int64)
    gk_all = []
    for k in range(A):
        mk, a, i = int(m[k]), int(anchors[k]), int(ii[k])
        if mk == 0:
            gk_all.append(None); continue
        if not np.array_equal(seq[a - mk + 1: a + 1], seq[i - mk + 1: i + 1]):
            # hash collision: direct search (rare)
            best_m, best_i = 0, -1
            for j in np.nonzero(seq[:a] == seq[a])[0][::-1]:
                mm = ext_len(seq, int(j), a, CAP)
                if mm > best_m:
                    best_m, best_i = mm, int(j)
                    if mm == CAP:
                        break
            mk, i = best_m, best_i; m[k], ii[k] = mk, i
            if mk == 0:
                gk_all.append(None); continue
        c1 = cont(seq, i, a); ch[k] = c1
        dr = [int(x) for x in drafts[k]]
        aw = lead1(c1, dr)  # leading agreement chain v walk
        out["dist"][k] = a - i
        out["mext"][k] = ext_len(seq, i, a)
        # occurrences of the m-gram, latest first
        occ = [i]
        j = int(prev[mk][i])
        key = seq[a - mk + 1: a + 1]
        while j >= 0 and len(occ) < OCC_MAX:
            if np.array_equal(seq[j - mk + 1: j + 1], key):
                occ.append(j)
            j = int(prev[mk][j])
        out["nocc"][k] = len(occ)
        gks, hks = [], []
        for t, o in enumerate(occ):
            co = cont(seq, o, a)
            gks.append(lead1(co, c1)); hks.append(lead1(co, dr))
            if t == 1:
                c2[k] = co
        gk_all.append((gks, hks, [a - o for o in occ]))
        if len(occ) >= 2:
            out["g2"][k] = gks[1]
            out["c2tok_eq_walk"][k] = int(hks[1] > aw)
        if len(occ) >= 3:
            out["g3"][k] = gks[2]
        out["nagree_past"][k] = sum(1 for g in gks[1:] if g > aw)
        out["nwalk_sup"][k] = sum(1 for h in hks[1:] if h > aw)
        # cap-64 choice (only differs when m == 16): latest among the longest over the 16-gram's occurrences
        if mk == CAP:
            best, bi = -1, i
            for o in occ:
                e = ext_len(seq, o, a, 64)
                if e > best:
                    best, bi = e, o
            out["m64"][k] = best; out["dist64"][k] = a - bi
            c64[k] = cont(seq, bi, a)
        else:
            out["m64"][k] = mk; out["dist64"][k] = a - i; c64[k] = c1
    return m, ch, out, c2, c64, gk_all


def lattice_feats(cand, scores, drafts, ch):
    N = len(drafts); ar = np.arange(N)
    pw = np.zeros((N, 7)); ent = np.zeros((N, 7)); marg = np.zeros((N, 7)); pcd = np.zeros((N, 7)); rank = np.full((N, 7), 99)
    pwi = np.zeros((N, 7), dtype=np.int64)
    probs = []  # walk-path conditional distributions per slot
    prev = np.zeros(N, dtype=np.int64)
    for j in range(7):
        z = scores[ar, j, prev, :].astype(np.float64)
        z -= z.max(-1, keepdims=True); e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
        c = pr.argmax(-1); pwi[:, j] = c
        srt = np.sort(pr, -1)
        pw[:, j] = pr[ar, c]; marg[:, j] = srt[:, -1] - srt[:, -2]
        ent[:, j] = -(pr * np.log(np.maximum(pr, 1e-30))).sum(-1)
        hit = cand[:, j, :] == ch[:, j:j + 1]; has = hit.any(-1) & (ch[:, j] >= 0); ci = hit.argmax(-1)
        pcd[:, j] = np.where(has, pr[ar, ci], 0.0)
        rk = (pr > pr[ar, ci][:, None]).sum(-1)
        rank[:, j] = np.where(has, rk, 99)
        probs.append(pr)
        prev = c
    # chain path inside the lattice (conditionals along the CHAIN's own path)
    cpp = np.zeros((N, 7)); inlat = np.zeros(N, dtype=np.int64); alive = np.ones(N, dtype=bool)
    cprev = np.zeros(N, dtype=np.int64); cidx = np.zeros((N, 7), dtype=np.int64); chas = np.zeros((N, 7), dtype=bool)
    for j in range(7):
        z = scores[ar, j, cprev, :].astype(np.float64)
        z -= z.max(-1, keepdims=True); e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
        hit = cand[:, j, :] == ch[:, j:j + 1]; has = hit.any(-1) & (ch[:, j] >= 0); ci = hit.argmax(-1)
        chas[:, j] = has; cidx[:, j] = ci
        alive = alive & has
        cpp[:, j] = np.where(alive, pr[ar, ci], 0.0)
        inlat += alive
        cprev = np.where(has, ci, cprev)
    # expected acceptance under the lattice model
    Ew = np.cumprod(pw, 1).sum(1); Ec = np.cumprod(cpp, 1).sum(1)
    # re-walk: walk prefix, chain token at the fork, lattice greedy from there
    agree = np.cumprod((ch == drafts).astype(np.int64), axis=1).sum(1)
    rew = drafts.copy()
    for k in range(N):
        a = int(agree[k])
        if a >= 7 or ch[k, 0] < 0 or not chas[k, a]:
            continue
        rew[k, a] = ch[k, a]
        p = int(cidx[k, a])
        for j in range(a + 1, 7):
            z = scores[k, j, p, :]
            p = int(z.argmax()); rew[k, j] = cand[k, j, p]
    return dict(pw=pw, ent=ent, marg=marg, pcd=pcd, rank=rank, cpp=cpp, inlat=inlat, Ew=Ew, Ec=Ec, agree=agree), rew


def one(kind, name, group, seq, pos, true7, cand, scores, drafts, valid=None, n_out=None, out_ids=None, prompt_len=None):
    prev = prev_occurrence(seq)
    m, ch, mf, c2, c64, gk = match_feats(seq, pos, prev, drafts, true7)
    lf, rew = lattice_feats(cand, scores, drafts, ch)
    d = dict(kind=kind, name=name, group=group, pos=pos, m=m, ch=ch, walk=lead(drafts, true7), chain=lead(ch, true7),
             rew=lead(rew, true7), c2l=lead(c2, true7), c64l=lead(c64, true7), occ=gk)
    d.update(mf); d.update(lf)
    if valid is not None:
        d["valid"] = valid
    if n_out is not None:
        d["n_out"] = n_out
    d["seq"] = seq
    if prompt_len is not None:
        d["prompt_len"] = prompt_len
    return d


def main():
    t0 = time.time()
    R = []
    for r in load_prompt_dumps(PROMPT):
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        assert (ids[r["pos"]] == r["anchor"]).all()
        R.append(one("prompt", r["name"], r["group"], ids, r["pos"], r["true7"], r["cand"].astype(np.int64), r["scores"], r["drafts"], valid=r["valid"]))
        print(f"  {r['name']} {len(r['pos'])} anchors ({time.time()-t0:.0f}s)", flush=True)
    for f in sorted(glob.glob(os.path.join(FRESH, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rec = read_ids(os.path.join(RECORDS, conv, turn, "record.safetensors"))
        z = np.load(f)
        seq = np.concatenate([rec["prompt_ids"], rec["output_ids"]])
        o = np.argsort(z["pos"])
        R.append(one("fresh", f"{conv}/{turn}", "fresh", seq, z["pos"][o], z["true7"][o], z["cand"][o].astype(np.int64), z["scores"][o], z["drafts"][o],
                     n_out=len(rec["output_ids"]), out_ids=rec["output_ids"], prompt_len=len(rec["prompt_ids"])))
    with open(OUT, "wb") as fh:
        pickle.dump(R, fh)
    print(f"built {len(R)} records in {time.time()-t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
