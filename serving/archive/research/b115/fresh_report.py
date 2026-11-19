#!/usr/bin/env python3
"""b115 job F: drafter walk versus request-local lookup chain on the model's OWN greedy replies (CPU only).

    python3 research/b115/fresh_report.py DUMP_DIR [--records /opt/dlami/nvme/okc/records/fresh1] [--json out.json]

DUMP_DIR = /opt/dlami/nvme/okc/b115/<run>/dense__none__r0 (research/b115/replay.py dense policy over the fresh
records: the real drafter, teacher-forced on the recorded reply, anchor at every output position p = 0..218).
Per anchor p (absolute a = P0 + p; the anchor token is known; drafts are for p+1..p+7):
  walk   = the worker's own greedy walk (dumped), accepted = leading matches with the recorded reply (0..7)
  conf   = product of the T=1 softmax probabilities of the walk's first 3 picks
  chain  = research/b118/out_lookup.py definition: longest suffix match (cap 16) of seq[:a+1] (prompt + reply so
           far, incl. the anchor) ending at an earlier position i inside the last 16,384 tokens (i - m + 1 >=
           a + 1 - 16384), latest occurrence among the longest; chain[j] = seq[i+1+j] for j < q = a - i, else
           chain[j - q] (LZ77 extension past the anchor); chain lead = leading matches with the reply (7, 15, 31)
Sequential: start at p = 0, each verify step advances 1 + accepted; a reply of 220 tokens is done when p >= 219.
tokens/step = 220 / steps (the prefill token counted, as the Nov 12 replay did).
"""
import argparse
import glob
import json
import os
import struct

import numpy as np

CAP, WINDOW = 16, 16384
BINS = [(0, 2), (3, 4), (5, 7), (8, 11), (12, 15), (16, 16)]
NS = [3, 5, 8, 12, 16]
THRS = [0.1, 0.3, 0.5, 1.0]


def read_ids(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        out = {}
        for k in ("prompt_ids", "output_ids"):
            s, t = hdr[k]["data_offsets"]
            f.seek(8 + n + s)
            out[k] = np.frombuffer(f.read(t - s), dtype=np.int32).astype(np.int64)
    return out


def best_match(seq, end, lo):
    """b118's best_match with CAP = 16: longest suffix match ending at an earlier i < end, i - m + 1 >= lo;
    latest among the longest."""
    best_m, best_i = 0, -1
    tok = seq[end]
    cand = np.nonzero(seq[lo:end] == tok)[0] + lo
    for i in cand[::-1]:
        m = 1
        while m < CAP and i - m >= lo and seq[i - m] == seq[end - m]:
            m += 1
        if m > best_m:
            best_m, best_i = m, i
            if m == CAP:
                break
    return best_m, best_i


def chain_tokens(seq, a, i, H):
    q = a - i
    ch = []
    for j in range(H):
        ch.append(int(seq[i + 1 + j]) if j < q else ch[j - q])
    return ch


def lead(prop, true):
    k = 0
    for x, y in zip(prop, true):
        if x != y:
            break
        k += 1
    return k


def softmax_rows(x):
    z = x.astype(np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def seq_steps(acc_at, n_out=220):
    """acc_at[p] = accepted drafts if a block starts at p (p = 0..n_out-2). Returns steps, and the list of p visited."""
    p, steps, visited = 0, 0, []
    while p < n_out - 1:
        visited.append(p)
        steps += 1
        p += 1 + int(acc_at[p])
    return steps, visited


def load_turns(dump, records):
    turns = []
    for f in sorted(glob.glob(os.path.join(dump, "*.npz"))):
        name = os.path.basename(f)[:-4]  # fresh1__t00204_004
        conv_part, turn = name.rsplit("_", 1)
        conv = conv_part.split("__", 1)[1]
        rec = read_ids(os.path.join(records, conv, turn, "record.safetensors"))
        z = np.load(f)
        P0 = len(rec["prompt_ids"])
        out = rec["output_ids"]
        n_out = len(out)
        seq = np.concatenate([rec["prompt_ids"], out])
        pos = z["pos"]
        p = pos - P0
        order = np.argsort(p)
        p = p[order]
        assert (p == np.arange(len(p))).all() and len(p) == n_out - 1, (name, p[:5], len(p))
        drafts = z["drafts"][order]
        scores = z["scores"][order]
        cand = z["cand"][order]
        assert (z["anchor"][order] == out[p]).all(), name
        true7 = np.array([[int(out[q + 1 + j]) if q + 1 + j < n_out else -1 for j in range(7)] for q in p])
        assert (true7 == z["true7"][order]).all(), name
        walk_acc = np.array([lead(drafts[k], true7[k]) for k in range(len(p))])
        # walk confidence: product of T=1 softmax probs of the first 3 picks along the walk
        conf = np.ones(len(p))
        prev = np.zeros(len(p), dtype=np.int64)
        ar = np.arange(len(p))
        for j in range(3):
            pr = softmax_rows(scores[ar, j, prev, :])
            c = pr.argmax(-1)
            conf *= pr[ar, c]
            prev = c
        pr0 = softmax_rows(scores[ar, 0, 0, :])
        walk_p0 = pr0.max(-1)
        walk0 = drafts[:, 0]
        chain0 = np.full(len(p), -1, dtype=np.int64)
        m_arr = np.zeros(len(p), dtype=np.int64)
        lead7 = np.zeros(len(p), dtype=np.int64)
        lead31 = np.zeros(len(p), dtype=np.int64)
        for k, q in enumerate(p):
            a = P0 + q
            lo = max(0, a + 1 - WINDOW)
            m, i = best_match(seq, a, lo)
            m_arr[k] = m
            if m >= 1:
                ch = chain_tokens(seq, a, i, 31)
                chain0[k] = ch[0]
                truth = [int(out[q + 1 + j]) for j in range(31) if q + 1 + j < n_out]
                lead31[k] = lead(ch, truth)
                lead7[k] = min(lead31[k], 7)
        turns.append(dict(name=f"{conv}/{turn}", P0=P0, n_out=n_out, walk=walk_acc, conf=conf, m=m_arr,
                          agree=(chain0 == walk0), walk_p0=walk_p0,
                          chain=lead7, chain31=lead31, oracle=(cand == true7[:, :, None]).any(-1).cumprod(1).sum(1)))
    return turns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--records", default="/opt/dlami/nvme/okc/records/fresh1")
    ap.add_argument("--json", default="")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()
    T = load_turns(args.dump, args.records)
    nT = len(T)
    rng = np.random.default_rng(1234)
    out = {"turns": [t["name"] for t in T], "positions": int(sum(len(t["walk"]) for t in T))}
    lines = []
    pr = lines.append
    pr(f"b115-F: {nT} fresh greedy turns, {out['positions']} anchors (every output position 0..218)")
    allw = np.concatenate([t["walk"] for t in T])
    pr(f"alignment check: walk accepted drafts per anchor (all positions) {allw.mean():.3f}; lattice oracle "
       f"{np.concatenate([t['oracle'] for t in T]).mean():.3f}")
    # ---- (1) by match-length bin ----
    pr("")
    pr("(1) by match length (cap 16) | share | walk acc | chain acc | hindsight max | chain - walk [95% CI over turns]")
    out["by_bin"] = []
    for lo, hi in BINS:
        sel = [(t["m"] >= lo) & (t["m"] <= hi) for t in T]
        n = sum(int(s.sum()) for s in sel)
        if n == 0:
            continue
        w = np.concatenate([t["walk"][s] for t, s in zip(T, sel)])
        c = np.concatenate([t["chain"][s] for t, s in zip(T, sel)])
        sums = np.array([[(t["chain"][s] - t["walk"][s]).sum(), s.sum()] for t, s in zip(T, sel)], float)
        bs = []
        for _ in range(args.boot):
            ix = rng.integers(0, nT, nT)
            tot = sums[ix].sum(0)
            if tot[1] > 0:
                bs.append(tot[0] / tot[1])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        row = dict(bin=f"{lo}-{hi}", share_pct=100 * n / out["positions"], n=n, walk=float(w.mean()), chain=float(c.mean()),
                   hindsight=float(np.maximum(w, c).mean()), diff=float((c - w).mean()), diff_ci95=ci)
        out["by_bin"].append(row)
        pr(f"  {row['bin']:>5} | {row['share_pct']:5.1f}% (n={n}) | {row['walk']:.2f} | {row['chain']:.2f} | "
           f"{row['hindsight']:.2f} | {row['diff']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    # ---- (2) sequential ----
    # policies = substitution masks (True = propose the chain at this anchor, else the walk)
    pols = {"P0 walk": lambda t: np.zeros(len(t["walk"]), bool)}
    for N in NS:
        pols[f"P2 chain if m>={N}"] = (lambda N: lambda t: t["m"] >= N)(N)
    for N in NS:
        for thr in THRS:
            pols[f"C m>={N} & conf<{thr}"] = (lambda N, thr: lambda t: (t["m"] >= N) & (t["conf"] < thr))(N, thr)
    for N in (3, 5, 8):
        pols[f"P2a m>={N} & chain0==walk0"] = (lambda N: lambda t: (t["m"] >= N) & t["agree"])(N)
    for N in (3, 5, 8):
        pols[f"P2b m>=16 or (m>={N} & agree)"] = (lambda N: lambda t: (t["m"] >= 16) | ((t["m"] >= N) & t["agree"]))(N)
    for N in NS:
        for g in (0.9, 0.7):
            pols[f"P2c m>={N}, keep walk if !agree & p0>={g}"] = (lambda N, g: lambda t: (t["m"] >= N) & (t["agree"] | (t["walk_p0"] < g)))(N, g)
    pols["hindsight max(walk, chain)"] = lambda t: t["chain"] > t["walk"]
    pols["hindsight max(walk, chain m>=3)"] = lambda t: (t["m"] >= 3) & (t["chain"] > t["walk"])
    acc_of = lambda f, t: np.where(f(t), t["chain"], t["walk"])
    res = {}
    base = [seq_steps(t["walk"], t["n_out"])[0] for t in T]
    for name, f in pols.items():
        st, sub_chain, sub_walk = [], [], []
        for t in T:
            s, visited = seq_steps(acc_of(f, t), t["n_out"])
            st.append(s)
            u = f(t)
            v = np.array(visited)
            sel = v[u[v]]
            sub_chain.extend(t["chain"][sel].tolist())
            sub_walk.extend(t["walk"][sel].tolist())
        tot, tot0 = sum(st), sum(base)
        toks = sum(t["n_out"] for t in T)
        worse = sum(s > b for s, b in zip(st, base))
        better = sum(s < b for s, b in zip(st, base))
        # paired bootstrap over turns of the pooled step change
        sa, sb = np.array(st, float), np.array(base, float)
        bs = []
        for _ in range(args.boot):
            ix = rng.integers(0, nT, nT)
            bs.append(100 * (sa[ix].sum() / sb[ix].sum() - 1))
        res[name] = dict(steps_per_reply=tot / nT, tokens_per_step=toks / tot, steps_change_pct=100 * (tot / tot0 - 1),
                         tps_change_pct=100 * (tot0 / tot - 1), steps_change_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         turns_worse=worse, turns_better=better, per_turn_steps=st,
                         sub_steps=len(sub_chain), sub_steps_share_pct=100 * len(sub_chain) / tot,
                         sub_acc_chain=float(np.mean(sub_chain)) if sub_chain else None,
                         sub_acc_walk_same_anchors=float(np.mean(sub_walk)) if sub_walk else None,
                         blocks_all_anchors=float(np.concatenate([acc_of(f, t) for t in T]).mean()))
    out["sequential"] = res
    pr("")
    pr(f"(2) sequential over each reply ({nT} turns) | steps/reply | tok/step | steps vs P0 [95% CI] | tok/step vs P0 | turns worse / better"
       f" | substituted steps (share) | acc on them: chain / walk same anchors | acc/block all anchors")
    for name, r in res.items():
        sa = "-" if r["sub_acc_chain"] is None else f"{r['sub_acc_chain']:.2f} / {r['sub_acc_walk_same_anchors']:.2f}"
        pr(f"  {name:<44} | {r['steps_per_reply']:6.2f} | {r['tokens_per_step']:.3f} | {r['steps_change_pct']:+6.2f}% "
           f"[{r['steps_change_ci95'][0]:+.1f}, {r['steps_change_ci95'][1]:+.1f}] | {r['tps_change_pct']:+6.2f}% | {r['turns_worse']} / {r['turns_better']}"
           f" | {r['sub_steps']} ({r['sub_steps_share_pct']:.0f}%) | {sa} | {r['blocks_all_anchors']:.3f}")
    # ---- (1b) per match bin, accepted drafts per block (every anchor) for the substitution policies ----
    extra = [n for n in pols if n.startswith(("P2 ", "P2a", "P2b", "P2c"))]
    out["by_bin_policies"] = []
    pr("")
    pr("(1b) accepted drafts per block by match bin (every anchor), substitution policies:")
    pr("  bin | n | walk | " + " | ".join(extra))
    for lo, hi in BINS:
        sel = [(t["m"] >= lo) & (t["m"] <= hi) for t in T]
        n = sum(int(s.sum()) for s in sel)
        if n == 0:
            continue
        w = np.concatenate([t["walk"][s] for t, s in zip(T, sel)])
        vals = {e: float(np.concatenate([acc_of(pols[e], t)[s] for t, s in zip(T, sel)]).mean()) for e in extra}
        out["by_bin_policies"].append(dict(bin=f"{lo}-{hi}", n=n, walk=float(w.mean()), **vals))
        pr(f"  {lo}-{hi} | {n} | {w.mean():.2f} | " + " | ".join(f"{vals[e]:.2f}" for e in extra))
    # ---- (3) wide verify on m >= 16 steps ----
    out["wide"] = {}
    pr("")
    pr("(3) variable-length verify: steps with m>=16 verify 16 / 32 rows (tokens 1 + min(chain lead, 15 / 31)), others walk")
    for W in (8, 16, 32):
        st, wide_steps, all_steps = [], 0, 0
        for t in T:
            p, s, w = 0, 0, 0
            while p < t["n_out"] - 1:
                s += 1
                if t["m"][p] >= 16:
                    w += 1
                    adv = 1 + min(int(t["chain31"][p]), W - 1)
                else:
                    adv = 1 + int(t["walk"][p])
                p += adv
            st.append(s)
            wide_steps += w
            all_steps += s
        tot = sum(st)
        worse = sum(s > b for s, b in zip(st, base))
        out["wide"][W] = dict(steps_per_reply=tot / nT, tokens_per_step=sum(t["n_out"] for t in T) / tot,
                              steps_change_pct=100 * (tot / sum(base) - 1), wide_share_pct=100 * wide_steps / all_steps,
                              turns_worse=worse, per_turn_steps=st)
        lab = "8 (= P2 m>=16)" if W == 8 else str(W)
        pr(f"  block {lab:<15} | steps/reply {tot / nT:6.2f} | tok/step {out['wide'][W]['tokens_per_step']:.3f} | "
           f"steps vs P0 {out['wide'][W]['steps_change_pct']:+6.2f}% | m>=16 steps {out['wide'][W]['wide_share_pct']:.1f}% of steps | turns worse {worse}")
    # ---- per turn ----
    pr("")
    key_pols = ["P0 walk", "P2 chain if m>=8", "P2 chain if m>=16", "C m>=8 & conf<0.3", "P2a m>=5 & chain0==walk0",
                "P2b m>=16 or (m>=5 & agree)", "P2c m>=8, keep walk if !agree & p0>=0.9", "hindsight max(walk, chain)"]
    pr("per turn: P0 | m>=16 share | " + " | ".join(key_pols[1:]) + " | wide16 | wide32   (steps per reply)")
    out["per_turn"] = []
    for k, t in enumerate(T):
        row = dict(turn=t["name"], P0_len=t["P0"], m16_share=float((t["m"] >= 16).mean()),
                   walk_mean=float(t["walk"].mean()), **{n: res[n]["per_turn_steps"][k] for n in key_pols},
                   wide16=out["wide"][16]["per_turn_steps"][k], wide32=out["wide"][32]["per_turn_steps"][k])
        out["per_turn"].append(row)
        pr(f"  {t['name']} (prompt {t['P0']}) | {row['P0 walk']} | {100 * row['m16_share']:.0f}% | "
           + " | ".join(str(row[n]) for n in key_pols[1:]) + f" | {row['wide16']} | {row['wide32']}")
    txt = "\n".join(lines)
    print(txt)
    if args.json:
        open(args.json, "w").write(json.dumps(out, indent=1))
        open(args.json[:-5] + ".txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
