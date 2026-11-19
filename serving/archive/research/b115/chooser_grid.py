#!/usr/bin/env python3
"""b115 job G: confidence-gated chooser C(N, tau) between the drafter's greedy walk and the request-local lookup
chain, on the prompt-text dumps (41 records) and on the fresh greedy replies (F1 dumps). CPU only.

    python3 research/b115/chooser_grid.py [--prompt DIR] [--fresh DIR] [--json out.json]

Chain (F1 definition, whole-prefix window): longest suffix match m (cap 16) of the tokens up to and including the
anchor, latest earlier occurrence among the longest (ending at i < anchor, anywhere in the prefix); chain[j] =
seq[i+1+j] for j < q = anchor - i, else chain[j-q] (LZ77 self-extension: always 7 tokens). Found with per-n
rolling hashes (n = 1..16) + previous-occurrence arrays; every chosen match is verified token by token.
Walk confidence: product of the T=1 softmax probabilities of the greedy walk's first k picks, k = 1 (p0), 2, 3.
C(N, tau): propose the chain when m >= N and confidence < tau, else the walk (tau = 1.0: plain substitution).
Sequential: prompt text = start a block at the stretch's first anchor, advance 1 + accepted while all 7 true tokens
exist, tokens/step = sum(1 + accepted) / steps; fresh replies = start at output position 0, advance until
position >= 219, tokens/step = 220 / steps (as in fresh_report.py).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import load as load_prompt_dumps  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402

CAP = 16
NS = [3, 5, 8, 12, 16]
TAUS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
KS = [1, 2, 3]
MASK = (1 << 64) - 1


def prev_occurrence(seq):
    """For n = 1..CAP: prev[n][a] = latest i < a whose n-gram ending at i equals the n-gram ending at a (or -1)."""
    L = len(seq)
    rng = np.random.default_rng(7)
    base = np.uint64(int(rng.integers(1 << 40, 1 << 62)) | 1)
    x = (seq.astype(np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
    h = np.zeros(L, dtype=np.uint64)
    prev = {}
    with np.errstate(over="ignore"):
        for n in range(1, CAP + 1):
            # h_n[a] = h_{n-1}[a-1] * base + x[a] (n-gram ending at a), defined for a >= n-1
            hn = np.zeros(L, dtype=np.uint64)
            if n == 1:
                hn[:] = x
            else:
                hn[n - 1:] = h[n - 2: L - 1] * base + x[n - 1:]
            h = hn
            valid = np.arange(L) >= n - 1
            key = np.where(valid, hn, np.uint64(0))
            order = np.lexsort((np.arange(L), key))  # by key, then position
            ks = key[order]
            same = np.zeros(L, dtype=bool)
            same[1:] = ks[1:] == ks[:-1]
            p = np.full(L, -1, dtype=np.int64)
            p[order[1:][same[1:]]] = order[:-1][same[1:]]
            p[~valid] = -1
            prev[n] = p
    return prev


def chains(seq, anchors):
    """m [A], chain [A,7] for anchors (absolute indices into seq)."""
    prev = prev_occurrence(seq)
    A = len(anchors)
    m = np.zeros(A, dtype=np.int64)
    ii = np.full(A, -1, dtype=np.int64)
    for n in range(1, CAP + 1):
        p = prev[n][anchors]
        ok = p >= 0
        m[ok] = n
        ii[ok] = p[ok]
    ch = np.full((A, 7), -2, dtype=np.int64)
    bad = 0
    for k in range(A):
        if m[k] == 0:
            continue
        a, i, mk = int(anchors[k]), int(ii[k]), int(m[k])
        if not np.array_equal(seq[a - mk + 1: a + 1], seq[i - mk + 1: i + 1]):
            bad += 1  # hash collision: fall back to a direct search
            mk, i = slow_match(seq, a)
            m[k], ii[k] = mk, i
            if mk == 0:
                continue
        q = a - i
        c = []
        for j in range(7):
            c.append(int(seq[i + 1 + j]) if j < q else c[j - q])
        ch[k] = c
    return m, ch, bad


def slow_match(seq, end):
    best_m, best_i = 0, -1
    cand = np.nonzero(seq[:end] == seq[end])[0]
    for i in cand[::-1]:
        mm = 1
        while mm < CAP and i - mm >= 0 and seq[i - mm] == seq[end - mm]:
            mm += 1
        if mm > best_m:
            best_m, best_i = mm, int(i)
            if mm == CAP:
                break
    return best_m, best_i


def lead(tok, true7):
    return np.cumprod((tok == true7).astype(np.int64), axis=1).sum(1)


def walk_conf(scores):
    """[N,3]: product of the T=1 softmax probabilities of the greedy walk's first 1, 2, 3 picks."""
    N = scores.shape[0]
    ar = np.arange(N)
    prev = np.zeros(N, dtype=np.int64)
    run = np.ones(N)
    out = np.zeros((N, 3))
    for j in range(3):
        z = scores[ar, j, prev, :].astype(np.float64)
        z -= z.max(-1, keepdims=True)
        e = np.exp(z)
        pr = e / e.sum(-1, keepdims=True)
        c = pr.argmax(-1)
        run = run * pr[ar, c]
        out[:, j] = run
        prev = c
    return out


def seq_prompt(acc, valid):
    p, steps, toks, visited = 0, 0, 0, []
    n = len(acc)
    while p < n and valid[p]:
        visited.append(p)
        steps += 1
        toks += 1 + int(acc[p])
        p += 1 + int(acc[p])
    return steps, toks, visited


def seq_fresh(acc, n_out=220):
    p, steps, visited = 0, 0, []
    while p < n_out - 1:
        visited.append(p)
        steps += 1
        p += 1 + int(acc[p])
    return steps, n_out, visited


def build_prompt(d):
    recs = load_prompt_dumps(d)
    out = []
    for r in recs:
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        assert (ids[r["pos"]] == r["anchor"]).all(), rec
        assert (np.diff(r["pos"]) == 1).all(), rec
        m, ch, bad = chains(ids, r["pos"])
        t7 = r["true7"]
        out.append(dict(name=r["name"], group=r["group"], valid=r["valid"], walk=lead(r["drafts"], t7),
                        chain=lead(ch, t7), m=m, conf=walk_conf(r["scores"]), bad=bad, kind="prompt"))
    return out


def build_fresh(d, records):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rec = read_ids(os.path.join(records, conv, turn, "record.safetensors"))
        z = np.load(f)
        P0 = len(rec["prompt_ids"])
        seq = np.concatenate([rec["prompt_ids"], rec["output_ids"]])
        order = np.argsort(z["pos"])
        pos = z["pos"][order]
        assert (pos - P0 == np.arange(len(pos))).all()
        t7 = z["true7"][order]
        m, ch, bad = chains(seq, pos)
        out.append(dict(name=f"{conv}/{turn}", group="fresh", walk=lead(z["drafts"][order], t7), chain=lead(ch, t7),
                        m=m, conf=walk_conf(z["scores"][order]), bad=bad, kind="fresh", n_out=len(rec["output_ids"])))
    return out


def evaluate(R, N, tau, k):
    """Pooled sequential tokens/step of the walk and of C(N, tau) over the records R, plus details."""
    sw = tw = sc = tc = 0
    sub_c, sub_w, worse, per = [], [], 0, []
    for r in R:
        use = (r["m"] >= N) & (r["conf"][:, k - 1] < tau)
        acc = np.where(use, r["chain"], r["walk"])
        if r["kind"] == "prompt":
            s0, t0, _ = seq_prompt(r["walk"], r["valid"])
            s1, t1, vis = seq_prompt(acc, r["valid"])
        else:
            s0, t0, _ = seq_fresh(r["walk"], r["n_out"])
            s1, t1, vis = seq_fresh(acc, r["n_out"])
        sw += s0
        tw += t0
        sc += s1
        tc += t1
        v = np.array(vis, dtype=np.int64)
        sel = v[use[v]]
        sub_c.extend(r["chain"][sel].tolist())
        sub_w.extend(r["walk"][sel].tolist())
        worse += (t1 / s1) < (t0 / s0) - 1e-12
        per.append((t1 / s1) / (t0 / s0) - 1)
    return dict(tps_walk=tw / sw, tps=tc / sc, gain_pct=100 * ((tc / sc) / (tw / sw) - 1), sub_share_pct=100 * len(sub_c) / sc,
                sub_chain=float(np.mean(sub_c)) if sub_c else None, sub_walk=float(np.mean(sub_w)) if sub_w else None,
                worse=int(worse), n=len(R))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="/opt/dlami/nvme/okc/b115/main/dense__none__r0")
    ap.add_argument("--fresh", default="/opt/dlami/nvme/okc/b115/freshF1/dense__none__r0")
    ap.add_argument("--records", default="/opt/dlami/nvme/okc/records/fresh1")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    P = build_prompt(args.prompt)
    F = build_fresh(args.fresh, args.records)
    sets = {"prompt": P, "agentic": [r for r in P if r["group"] == "agentic"], "gen1": [r for r in P if r["group"] == "general"],
            "fresh": F}
    lines = []
    pr = lines.append
    nblk = int(sum(r["valid"].sum() for r in P))
    pr(f"b115-G: prompt text {len(P)} records ({len(sets['agentic'])} agentic place1, {len(sets['gen1'])} gen1), {nblk} blocks; "
       f"fresh1 {len(F)} turns, {sum(len(r['walk']) for r in F)} anchors; hash collisions re-searched: "
       f"{sum(r['bad'] for r in P + F)}")
    for name, R in sets.items():
        e = evaluate(R, 99, 0.0, 3)
        m8 = np.concatenate([(r["m"] >= 8)[r["valid"]] if r["kind"] == "prompt" else (r["m"] >= 8) for r in R]).mean()
        m16 = np.concatenate([(r["m"] >= 16)[r["valid"]] if r["kind"] == "prompt" else (r["m"] >= 16) for r in R]).mean()
        pr(f"  {name:<8}: walk sequential {e['tps_walk']:.3f} tokens/step; anchors with match >= 8: {100 * m8:.1f}%, >= 16: {100 * m16:.1f}%")
    res = {}
    for k in KS:
        for N in NS:
            for tau in TAUS:
                res[(k, N, tau)] = {s: evaluate(R, N, tau, k) for s, R in sets.items()}
    conf_name = {1: "p0 (first pick)", 2: "first 2 picks", 3: "first 3 picks"}
    for k in KS:
        pr("")
        pr(f"== confidence = product over {conf_name[k]}: pooled prompt-text sequential tokens/step change vs walk "
           f"(agentic / gen1 / fresh1 in the second matrix) ==")
        pr("   N \\ tau | " + " | ".join(f"{t:>6}" for t in TAUS))
        for N in NS:
            pr(f"   {N:>7} | " + " | ".join(f"{res[(k, N, t)]['prompt']['gain_pct']:+6.2f}" for t in TAUS))
        pr("   agentic / gen1 / fresh1:")
        for N in NS:
            pr(f"   {N:>7} | " + " | ".join(f"{res[(k, N, t)]['agentic']['gain_pct']:+.1f}/{res[(k, N, t)]['gen1']['gain_pct']:+.1f}/"
                                         f"{res[(k, N, t)]['fresh']['gain_pct']:+.1f}" for t in TAUS))
    pr("")
    pr("== every cell: conf k, N, tau | prompt gain | agentic | gen1 | fresh1 | prompt: substituted share, chain/walk acc on them, "
       "records worse (of 41) | fresh1: substituted share, chain/walk, turns worse (of %d) ==" % len(F))
    for (k, N, tau), v in res.items():
        p, f = v["prompt"], v["fresh"]
        cw = lambda x: "-" if x["sub_chain"] is None else f"{x['sub_chain']:.2f}/{x['sub_walk']:.2f}"
        pr(f"  k{k} N{N:<2} tau{tau:<4} | {p['gain_pct']:+6.2f}% | {v['agentic']['gain_pct']:+6.2f}% | {v['gen1']['gain_pct']:+6.2f}% | "
           f"{f['gain_pct']:+6.2f}% | {p['sub_share_pct']:5.1f}% {cw(p)} worse {p['worse']} | {f['sub_share_pct']:5.1f}% {cw(f)} worse {f['worse']}")
    # best 3 by pooled prompt-text gain, side by side with fresh1, plus a 2-fold split of the prompt records
    best = sorted(res, key=lambda c: -res[c]["prompt"]["gain_pct"])[:3]
    both = sorted(res, key=lambda c: -min(res[c]["prompt"]["gain_pct"], res[c]["fresh"]["gain_pct"]))[:5]
    halves = [[r for i, r in enumerate(P) if i % 2 == 0], [r for i, r in enumerate(P) if i % 2 == 1]]
    pr("")
    pr("== best 3 cells by pooled prompt-text gain: prompt | agentic | gen1 | half A | half B | fresh1 (worse turns) ==")
    out_best = []
    for c in best + [x for x in both if x not in best]:
        v = res[c]
        hA, hB = evaluate(halves[0], c[1], c[2], c[0]), evaluate(halves[1], c[1], c[2], c[0])
        tag = "best-prompt" if c in best else "best-min(prompt,fresh)"
        pr(f"  [{tag}] k{c[0]} N{c[1]} tau{c[2]} | {v['prompt']['gain_pct']:+.2f}% | {v['agentic']['gain_pct']:+.2f}% | "
           f"{v['gen1']['gain_pct']:+.2f}% | {hA['gain_pct']:+.2f}% | {hB['gain_pct']:+.2f}% | {v['fresh']['gain_pct']:+.2f}% ({v['fresh']['worse']} of {len(F)})")
        out_best.append(dict(cell=list(c), tag=tag, **{s: v[s] for s in sets}, halfA=hA, halfB=hB))
    txt = "\n".join(lines)
    print(txt)
    if args.json:
        json.dump(dict(cells=[dict(k=c[0], N=c[1], tau=c[2], **v) for c, v in res.items()], best=out_best), open(args.json, "w"), indent=1)
        open(args.json[:-5] + ".txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
