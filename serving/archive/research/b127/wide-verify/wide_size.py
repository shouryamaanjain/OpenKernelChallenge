#!/usr/bin/env python3
"""b127 wide-verify (helper, Nov 19): size a per-request WIDE verify (15 / 23 / 31 proposals) on the recorded dumps.
CPU only.  python3 research/b127/wide-verify/wide_size.py [--json out.json]

Chain (same as the live kernel and research/b115/chooser_grid.chains): longest suffix match m (cap 16) ending at the
anchor, latest earlier occurrence i1 among the longest; chain[j] = seq[i1+1+j] for j < q1 = a - i1, else chain[j-q1]
(LZ77 self-extension), here for j < 31.  Second occurrence i2 = prev[m][i1] (same m-gram, verified), its own
continuation c2 likewise; g = leading agreement of chain and c2 over 31 tokens (-1: no second occurrence).
Truth = the recorded token ids seq[a+1+j] (greedy: the target's own picks).
Narrow baseline = tonight's union rule (armed gate m>=12 & p0p1p2<0.7, OR fork gate m+a>=5 & p_fork<0.95).
Wide policies: a width gate Gw (variants below) chooses the request's proposals for that step:
  W1 (forced): Gw -> chain[0:K]; else the union's 7.
  W2 (only where the union already proposes the chain): Gw & (union substitutes | walk == chain on 7) -> chain[0:K].
  LAG: host-decided lane (overlap scheduler: the host prepares step t+1 knowing results through t-1, i.e. the gate
       at step t's anchor): a lane is PAID at step t iff Gw held at the previous visited anchor; the step is wide
       (chain[0:K]) iff it also holds now; a paid lane without the gate now carries union-7 + chain[7:K] (exact
       either way, rarely accepted).
  ADAPT: lanes = 1 / 2 / 3 when g >= 7 / 15 / 23 (propose as far as both occurrences agree), m >= 16.
Scorers (as research/b127/consensus-ref/spans.py and research/b115/chooser_grid.py): assistant spans (seq_span),
clipped fresh replies (seq_clip), unclipped fresh replies (seq_fresh, 220 tokens), pooled prompt text (fixed L = the
leading valid stretch of each record's dumped anchors: steps to cover it).
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b118")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b115")
sys.path.insert(0, "/home/ubuntu/okc-work/serving/research/b127/consensus-ref")
from analyze import load as load_prompt_dumps  # noqa: E402
from chooser_grid import prev_occurrence, slow_match, CAP  # noqa: E402
from fresh_report import read_ids  # noqa: E402
from lookup_analyze import read_prompt_ids  # noqa: E402
from div_rule import feats, rule_gate, rule_div, PROMPT, FRESH, RECORDS  # noqa: E402
import spans as SP  # noqa: E402

KMAX = 31
KS = (7, 15, 23, 31)


def ext(seq, a, i, K):
    q = a - i
    c = np.empty(K, dtype=np.int64)
    for j in range(K):
        c[j] = seq[i + 1 + j] if j < q else c[j - q]
    return c


def lead_rows(P, T):
    return np.cumprod((P == T).astype(np.int64), axis=1).sum(1)


def build_one(seq, pos, drafts, cand, scores):
    prev = prev_occurrence(seq)
    A = len(pos)
    m = np.zeros(A, dtype=np.int64)
    i1 = np.full(A, -1, dtype=np.int64)
    for n in range(1, CAP + 1):
        p = prev[n][pos]
        ok = p >= 0
        m[ok] = n
        i1[ok] = p[ok]
    C1 = np.full((A, KMAX), -2, dtype=np.int64)
    C2 = np.full((A, KMAX), -4, dtype=np.int64)
    g = np.full(A, -1, dtype=np.int64)
    for k in range(A):
        if m[k] == 0:
            continue
        a, i, mk = int(pos[k]), int(i1[k]), int(m[k])
        if not np.array_equal(seq[a - mk + 1: a + 1], seq[i - mk + 1: i + 1]):
            mk, i = slow_match(seq, a)
            m[k], i1[k] = mk, i
            if mk == 0:
                continue
        C1[k] = ext(seq, a, i, KMAX)
        j2 = int(prev[mk][i])
        if j2 >= 0 and np.array_equal(seq[j2 - mk + 1: j2 + 1], seq[a - mk + 1: a + 1]):
            C2[k] = ext(seq, a, j2, KMAX)
            g[k] = int(np.cumprod(C1[k] == C2[k]).sum())
    T = np.full((A, KMAX), -3, dtype=np.int64)
    for j in range(KMAX):
        idx = pos + 1 + j
        ok = idx < len(seq)
        T[ok, j] = seq[idx[ok]]
    pw, _, agree, _ = feats(cand.astype(np.int64), scores, drafts, C1[:, :7])
    r = dict(m=m, pw=pw, agree=agree)
    U = rule_gate()(r) | rule_div(5, 1, 0.95, "eff")(r)
    walk = lead_rows(drafts, T[:, :7])
    lc = lead_rows(C1, T)  # leading chain matches over 31
    first7 = np.where(U[:, None], C1[:, :7], drafts)
    lu = lead_rows(np.concatenate([first7, C1[:, 7:]], axis=1), T)  # union 7 + chain continuation
    return dict(m=m, g=g, U=U, agree=agree, walk=walk, lc=lc, lu=lu, T7=T[:, :7], pw=pw)


def load_all():
    recs = []
    for r in load_prompt_dumps(PROMPT):
        rec = r["name"].split("_000@")[0].replace("__", "/")
        ids = read_prompt_ids(rec)
        b = build_one(ids, r["pos"], r["drafts"], r["cand"], r["scores"])
        v = r["valid"]
        assert (b["T7"][v] == r["true7"][v]).all()
        b.update(name=r["name"], group=r["group"], kind="prompt", valid=v)
        recs.append(b)
    for f in sorted(glob.glob(os.path.join(FRESH, "*.npz"))):
        name = os.path.basename(f)[:-4]
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rr = read_ids(os.path.join(RECORDS, conv, turn, "record.safetensors"))
        z = np.load(f)
        seq = np.concatenate([rr["prompt_ids"], rr["output_ids"]])
        o = np.argsort(z["pos"])
        b = build_one(seq, z["pos"][o], z["drafts"][o], z["cand"][o], z["scores"][o])
        b.update(name=f"{conv}/{turn}", group="fresh", kind="fresh", n_out=len(rr["output_ids"]))
        recs.append(b)
    return recs


# ---- policies: per visited anchor k (and previous visited anchor kp, -1 at the first step) -> (acc, lanes paid, wide)
def union7(r, k):
    return int(r["walk"][k]) if not r["U"][k] else min(int(r["lc"][k]), 7)


def make_policy(kind, K=15, N=16, A=7, lag=False):
    nl = (K - 7) // 8

    def gate(r, k):
        if kind == "none":
            return False
        if kind == "force7":
            return r["m"][k] >= N and r["g"][k] >= A
        if kind == "nocons":
            return r["m"][k] >= N
        return r["m"][k] >= N and r["g"][k] >= (A if A > 0 else K)

    def f(r, k, kp):
        if kind == "none":
            return union7(r, k), 0, False, 0
        if kind == "force7":
            return (min(int(r["lc"][k]), 7) if gate(r, k) else union7(r, k)), 0, False, 0
        if kind == "adapt":
            def want(kk):
                if kk < 0 or not (r["m"][kk] >= N and r["g"][kk] >= 7):
                    return 0
                return min(nl, 1 + int(r["g"][kk] >= 15) + int(r["g"][kk] >= 23))
            if not lag:
                lanes = want(k)
                if lanes == 0:
                    return union7(r, k), 0, False, 0
                return min(int(r["lc"][k]), 7 + 8 * lanes), lanes, True, lanes
            paid, now = want(kp), want(k)
            if paid == 0:
                return union7(r, k), 0, False, 0
            if now:
                return min(int(r["lc"][k]), 7 + 8 * min(paid, now)), paid, True, min(paid, now)
            return min(int(r["lu"][k]), 7 + 8 * paid), paid, False, 0
        if lag:
            paid = kp >= 0 and gate(r, kp)
            if not paid:
                return union7(r, k), 0, False, 0
            if gate(r, k):
                return min(int(r["lc"][k]), K), nl, True, nl
            return min(int(r["lu"][k]), K), nl, False, 0
        g_now = gate(r, k)
        if kind == "w2":
            g_now = g_now and (r["U"][k] or r["agree"][k] == 7)
        if not g_now:
            return union7(r, k), 0, False, 0
        return min(int(r["lc"][k]), K), nl, True, nl

    return f


def run(r, pol, k0, L, mode):
    """mode 'span': anchors k0+q while q < L; 'clip'/'fresh': p while p < L-1. Returns steps, tokens, lanes, wide,
    extra accepted beyond 7 on wide steps, acc on wide steps."""
    q, kp, steps, lanes, wide, extra, accw, live = 0, -1, 0, 0, 0, 0, 0, 0
    stop = L if mode == "span" else L - 1
    while q < stop:
        k = k0 + q
        acc, nl, w, lv = pol(r, k, kp)
        steps += 1
        lanes += nl
        live += lv
        if w:
            wide += 1
            extra += max(0, acc - 7)
            accw += acc
        kp = k
        q += 1 + acc
    return np.array([steps, L, lanes, wide, extra, accw, live], dtype=np.float64)


def datasets(recs):
    by_name = {r["name"]: r for r in recs}
    out = {}
    sp = SP.prompt_spans()
    out["assistant spans"] = [(by_name[s["name"]], s["k0"], s["L"], "span") for s in sp]
    sp_g = SP.prompt_spans(group="general")
    out["assistant spans (general dumps)"] = [(by_name[s["name"]], s["k0"], s["L"], "span") for s in sp_g]
    cl = SP.fresh_clip_lengths()
    out["clipped fresh replies"] = [(by_name[n], 0, L, "clip") for n, L in cl.items()]
    out["unclipped fresh replies"] = [(r, 0, r["n_out"], "fresh") for r in recs if r["kind"] == "fresh"]
    pooled = []
    for r in recs:
        if r["kind"] != "prompt" or r["group"] != "agentic":
            continue
        v = r["valid"]
        L = int(np.argmin(v)) if not v.all() else len(v)
        if L > 8:
            pooled.append((r, 0, L, "span"))
    out["pooled agentic text"] = pooled
    return out


def main():
    t0 = time.time()
    recs = load_all()
    print(f"built {len(recs)} records in {time.time() - t0:.0f}s")
    D = datasets(recs)
    pols = [("union (narrow, tonight)", make_policy("none"), 0),
            ("consensus-forced chain, 7 rows (m>=16, g>=7)", make_policy("force7"), 0)]
    for K in (15, 23, 31):
        pols += [
            (f"W1 K={K} m>=16 g>=7", make_policy("w1", K, 16, 7), K),
            (f"W1 K={K} m>=16 g>=K", make_policy("w1", K, 16, 0), K),
            (f"W1 K={K} m>=12 g>=7", make_policy("w1", K, 12, 7), K),
            (f"W1 K={K} m>=16 no consensus", make_policy("nocons", K, 16), K),
            (f"W2 K={K} m>=16 g>=7 (union already chain)", make_policy("w2", K, 16, 7), K),
            (f"LAG K={K} m>=16 g>=7 (host lane, 1-step lag)", make_policy("w1", K, 16, 7, lag=True), K),
            (f"LAG K={K} m>=16 g>=K", make_policy("w1", K, 16, 0, lag=True), K),
        ]
    pols += [("ADAPT lanes by g (7/15/23), m>=16", make_policy("adapt", 31, 16), -1),
             ("ADAPT max 2 lanes, m>=16", make_policy("adapt", 23, 16), -1),
             ("ADAPT m>=12", make_policy("adapt", 31, 12), -1),
             ("LAG ADAPT m>=16 (host lanes, 1-step lag)", make_policy("adapt", 31, 16, lag=True), -1),
             ("LAG ADAPT max 2 lanes", make_policy("adapt", 23, 16, lag=True), -1)]
    res = {}
    for dn, items in D.items():
        print(f"\n== {dn}: {len(items)} items, {sum(L for _, _, L, _ in items)} tokens")
        print(f"   {'policy':<50} {'steps':>6} {'tok/step':>8} {'v union':>8} {'wide%':>6} {'lanes/step':>10} "
              f"{'acc|wide':>8} {'extra|wide':>10}")
        base = None
        res[dn] = {}
        for pn, pol, K in pols:
            s = sum(run(r, pol, k0, L, mode) for r, k0, L, mode in items)
            steps, toks, lanes, wide, extra, accw, live = s
            if base is None:
                base = steps
            dv = 100 * (steps / base - 1)
            res[dn][pn] = dict(steps=steps, tokens=toks, lanes=lanes, wide=wide, extra=extra, accw=accw, K=K, live=live)
            print(f"   {pn:<50} {int(steps):>6} {toks / steps:>8.3f} {dv:>+7.2f}% {100 * wide / steps:>5.1f}% "
                  f"{lanes / steps:>10.3f} {accw / max(wide, 1):>8.2f} {extra / max(wide, 1):>10.2f}")
    if len(sys.argv) > 2 and sys.argv[1] == "--json":
        with open(sys.argv[2], "w") as f:
            json.dump(res, f, indent=1)
    print(f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
