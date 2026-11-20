"""CPU only: how much would a load-aware expert placement cut the busiest EP rank's load?

    python placement_sim.py routes_prompt.npy [--decode routes_decode.npy] [--tokens 16384]
Every layer waits for its slowest rank, so the cost of a placement is sum over layers of the
busiest rank's load. Placements keep 32 experts per rank (memory stays balanced):
  stock    expert e on rank e // 32
  oracle   balanced on the counts of the chunk being scored (upper bound)
  causal   balanced on the counts of all earlier chunks of the same stream
  prev     balanced on the previous chunk only
  other    balanced on a different part of the stream (a different conversation)
Prefill cost = routes (MMA-bound). Decode cost = distinct experts touched (weight reads) and routes.
"""
import argparse

import numpy as np

E, R, PER = 256, 8, 32


def balance(counts):
    """Greedy largest-first with 32 experts per rank, then pairwise swaps off the busiest rank."""
    order = np.argsort(-counts, kind="stable")
    load = np.zeros(R)
    size = np.zeros(R, dtype=np.int64)
    rank_of = np.zeros(E, dtype=np.int64)
    for e in order:
        open_ranks = np.flatnonzero(size < PER)
        r = open_ranks[np.argmin(load[open_ranks])]
        rank_of[e] = r
        load[r] += counts[e]
        size[r] += 1
    for _ in range(200):
        hi, lo = int(np.argmax(load)), int(np.argmin(load))
        gap = load[hi] - load[lo]
        if gap <= 0:
            break
        a = np.flatnonzero(rank_of == hi)
        b = np.flatnonzero(rank_of == lo)
        d = counts[a][:, None] - counts[b][None, :]
        ok = (d > 0) & (d < gap)
        if not ok.any():
            break
        score = np.where(ok, np.abs(d - gap / 2), np.inf)
        i, j = np.unravel_index(np.argmin(score), score.shape)
        ea, eb = a[i], b[j]
        rank_of[ea], rank_of[eb] = lo, hi
        load[hi] -= d[i, j]
        load[lo] += d[i, j]
    return rank_of


def rank_load(counts, rank_of):
    return np.bincount(rank_of, weights=counts, minlength=R)


def chunk_counts(win):
    """[T, layers, 8] -> [layers, 256] route counts."""
    nl = win.shape[1]
    out = np.zeros((nl, E))
    for li in range(nl):
        out[li] = np.bincount(win[:, li, :].ravel(), minlength=E)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--decode", default="")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--batches", type=int, default=200)
    args = ap.parse_args()
    routes = np.load(args.routes, mmap_mode="r")
    T = args.tokens
    n_chunks = routes.shape[0] // T
    nl = routes.shape[1]
    stock = np.arange(E) // PER
    counts = np.stack([chunk_counts(np.asarray(routes[c * T : (c + 1) * T]).astype(np.int64)) for c in range(n_chunks)])
    print(f"{n_chunks} chunks of {T} tokens, {nl} layers")
    tot = {k: 0.0 for k in ("stock", "oracle", "causal", "prev", "other")}
    mean_tot = 0.0
    per_layer = {k: np.zeros(nl) for k in tot}
    cum = np.zeros((nl, E))
    for c in range(n_chunks):
        other = counts[(c + n_chunks // 2) % n_chunks]
        for li in range(nl):
            cnt = counts[c, li]
            mean = cnt.sum() / R
            vals = {
                "stock": rank_load(cnt, stock).max(),
                "oracle": rank_load(cnt, balance(cnt)).max(),
                "causal": rank_load(cnt, balance(cum[li]) if c else stock).max(),
                "prev": rank_load(cnt, balance(counts[c - 1, li]) if c else stock).max(),
                "other": rank_load(cnt, balance(other[li])).max(),
            }
            if c:
                mean_tot += mean
                for k, v in vals.items():
                    tot[k] += v
                    per_layer[k][li] += v / mean / (n_chunks - 1)
        cum += counts[c]
    print("prefill, busiest rank / mean, summed over layers (first chunk left out):")
    for k, v in tot.items():
        pl = per_layer[k]
        print(f"  {k:7s} {v / mean_tot:.3f}   per layer: min {pl.min():.2f} median {np.median(pl):.2f} max {pl.max():.2f}")
    top = np.sort(counts.sum(0) / counts.sum(0).sum(1, keepdims=True), axis=1)[:, ::-1]
    print(f"expert share of a layer's routes: top-1 {top[:, 0].mean():.3%}  top-8 {top[:, :8].sum(1).mean():.2%}  "
          f"top-32 {top[:, :32].sum(1).mean():.2%}  (uniform: 0.39% / 3.1% / 12.5%)")

    if not args.decode:
        return
    dec = np.load(args.decode, mmap_mode="r")
    prompt_place = np.stack([balance(cum[li]) for li in range(nl)])
    dec_counts = chunk_counts(np.asarray(dec).astype(np.int64))
    dec_place = np.stack([balance(dec_counts[li]) for li in range(nl)])
    rng = np.random.default_rng(0)
    print("decode batches (bs requests x 8 consecutive tokens); busiest rank / mean over ranks, summed over layers:")
    print("   bs | distinct experts: stock  prompt-placed  decode-placed | routes: stock  prompt-placed  decode-placed | mean distinct per rank")
    for bs in (1, 4, 16, 32):
        acc = np.zeros(6)
        mean_d = 0.0
        mean_r = 0.0
        for _ in range(args.batches):
            starts = rng.integers(0, dec.shape[0] - 8, size=bs)
            win = np.concatenate([np.asarray(dec[s : s + 8]) for s in starts]).astype(np.int64)
            for li in range(nl):
                cnt = np.bincount(win[:, li, :].ravel(), minlength=E).astype(np.float64)
                hit = (cnt > 0).astype(np.float64)
                for i, place in enumerate((stock, prompt_place[li], dec_place[li])):
                    acc[i] += rank_load(hit, place).max()
                    acc[3 + i] += rank_load(cnt, place).max()
                mean_d += hit.sum() / R
                mean_r += cnt.sum() / R
        print(f"  {bs:3d} | {acc[0] / mean_d:17.3f} {acc[1] / mean_d:13.3f} {acc[2] / mean_d:14.3f} | "
              f"{acc[3] / mean_r:13.3f} {acc[4] / mean_r:13.3f} {acc[5] / mean_r:14.3f} | {mean_d / args.batches / nl:.1f}")


if __name__ == "__main__":
    main()
