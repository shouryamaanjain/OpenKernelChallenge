"""CPU only: what stock SGLang's EPLB placement would do to the busiest EP rank on recorded Muse routing.

    PYTHONPATH=<tree>/python python eplb_sim.py routes_prompt.npy [--decode routes_decode.npy] [--tokens 16384]
        [--redundant 0,8,16,32] [--train-chunks 1,4]
Uses sglang.srt.eplb.eplb_algorithms.deepseek.rebalance_experts itself. A placement is fit on the route
counts of some chunks and scored on other chunks: per layer the busiest rank's routes over the mean
rank's routes (every layer waits for its busiest rank), route-weighted over layers. A logical expert
with n replicas sends 1/n of its routes to each (the rank-invariant `dynamic` dispatch picks by row index).
  causal-K   fit on the K chunks before the scored chunk
  first-K    fit once on the first K chunks, scored on all later chunks
  other      fit on the first half of the stream, scored on the second half
Decode: batches of bs requests x 8 consecutive tokens taken from the decode stream.
"""
import argparse

import numpy as np
import torch

from sglang.srt.eplb.eplb_algorithms import deepseek

E, R = 256, 8


def counts_of(routes):
    """routes [tokens, layers, 8] -> [layers, E] route counts"""
    out = np.zeros((routes.shape[1], E), dtype=np.int64)
    for li in range(routes.shape[1]):
        out[li] = np.bincount(np.asarray(routes[:, li, :]).reshape(-1).astype(np.int64), minlength=E)[:E]
    return out


def fit(counts, redundant):
    """-> rank_share [layers, R, E]: fraction of logical expert e's routes that rank r serves"""
    w = torch.from_numpy(counts.astype(np.float32))
    phy2log, _, logcnt = deepseek.rebalance_experts(w, E + redundant, 1, 1, R, False)
    phy2log, logcnt = phy2log.numpy(), logcnt.numpy()
    per = (E + redundant) // R
    share = np.zeros((counts.shape[0], R, E))
    for li in range(counts.shape[0]):
        for p, e in enumerate(phy2log[li]):
            share[li, p // per, e] += 1.0 / logcnt[li, e]
    return share


def stock_share(layers):
    share = np.zeros((layers, R, E))
    for e in range(E):
        share[:, e // (E // R), e] = 1.0
    return share


def score(share, counts):
    """route-weighted busiest/mean over layers, and the per-layer ratios"""
    load = np.einsum("lre,le->lr", share, counts.astype(np.float64))
    return load.max(1).sum() / load.mean(1).sum(), load.max(1) / load.mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--decode")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--redundant", default="0,8,16,32")
    ap.add_argument("--train-chunks", default="1,4")
    args = ap.parse_args()
    routes = np.load(args.routes, mmap_mode="r")
    n = routes.shape[0] // args.tokens
    layers = routes.shape[1]
    chunks = [counts_of(routes[i * args.tokens : (i + 1) * args.tokens]) for i in range(n)]
    print(f"{n} chunks of {args.tokens} tokens, {layers} layers")
    base = np.mean([score(stock_share(layers), c)[0] for c in chunks[1:]])
    print(f"stock placement: busiest/mean {base:.3f}")
    reds = [int(v) for v in args.redundant.split(",")]
    ks = [int(v) for v in args.train_chunks.split(",")]
    print("redundant | " + " | ".join(f"causal-{k}" for k in ks) + " | " + " | ".join(f"first-{k}" for k in ks) + " | other | oracle(same chunk)")
    for red in reds:
        cells = []
        for k in ks:
            vals = [score(fit(sum(chunks[i - k : i]), red), chunks[i])[0] for i in range(max(ks), n)]
            cells.append(f"{np.mean(vals):.3f}")
        for k in ks:
            sh = fit(sum(chunks[:k]), red)
            cells.append(f"{np.mean([score(sh, c)[0] for c in chunks[max(ks):]]):.3f}")
        sh = fit(sum(chunks[: n // 2]), red)
        cells.append(f"{np.mean([score(sh, c)[0] for c in chunks[n // 2 :]]):.3f}")
        cells.append(f"{np.mean([score(fit(c, red), c)[0] for c in chunks[max(ks):]]):.3f}")
        print(f"{red:9d} | " + " | ".join(cells))
    if args.decode:
        dec = np.load(args.decode, mmap_mode="r")
        prompt_counts = sum(chunks)
        dec_counts = counts_of(dec[: dec.shape[0] // 2])
        rng = np.random.default_rng(0)
        print("decode batches (bs requests x 8 consecutive tokens), busiest/mean routes; placement fit on the prompt stream / on the first half of the decode stream")
        print("   bs | stock | " + " | ".join(f"red {r}: prompt-fit  decode-fit" for r in reds))
        for bs in (1, 4, 16, 32):
            batches = []
            for _ in range(60):
                starts = rng.integers(dec.shape[0] // 2, dec.shape[0] - 8, size=bs)
                batches.append(counts_of(np.concatenate([np.asarray(dec[s : s + 8]) for s in starts])))
            row = [f"{np.mean([score(stock_share(layers), b)[0] for b in batches]):.3f}"]
            for red in reds:
                a = fit(prompt_counts, red)
                d = fit(dec_counts, red)
                row.append(f"{np.mean([score(a, b)[0] for b in batches]):.3f}  {np.mean([score(d, b)[0] for b in batches]):.3f}")
            print(f"{bs:5d} | " + " | ".join(row))


if __name__ == "__main__":
    main()
