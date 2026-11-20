"""CPU only: fit a static expert placement (32 experts per EP rank) to recorded Muse routing and score it held out.

    python place_fit.py routes_prompt.npy [--tokens 16384] [--sub 16384] [--iters 30000] [--out placement.json]
The cost of a layer on a chunk is its busiest rank's routes (all ranks wait for it). Fits, per layer:
  aggregate   greedy largest-first on total counts, then swaps off the busiest rank (what an EPLB-style solver sees)
  chunkwise   starts from `aggregate`, then random swaps that lower sum over training windows of the busiest rank's
              load; windows are --sub tokens long (shorter than a chunk gives more samples of the content drift)
Cross-validation: fit on one half of the chunks, score busiest/mean on the other half (both directions).
--out writes {"physical_to_logical_map": [[...] per layer]} fit on everything, for --init-expert-location.
"""
import argparse
import json

import numpy as np

E, R, PER = 256, 8, 32


def window_counts(routes, size, bounds=None, skip=0):
    """-> ([windows, layers, E] route counts of consecutive windows of `size` tokens, prompt index of each window).
    With bounds (row offsets of the prompts) no window straddles two prompts; a prompt's last partial window is dropped.
    skip: leave out this many tokens at the start of every prompt (the part every conversation of one agent shares)."""
    if bounds is None:
        bounds = [0, routes.shape[0]]
    starts, owner = [], []
    for pi in range(len(bounds) - 1):
        for s in range(int(bounds[pi]) + skip, int(bounds[pi + 1]) - size + 1, size):
            starts.append(s)
            owner.append(pi)
    out = np.zeros((len(starts), routes.shape[1], E), dtype=np.float64)
    for w, s in enumerate(starts):
        blk = np.asarray(routes[s : s + size]).astype(np.int64)
        for li in range(blk.shape[1]):
            out[w, li] = np.bincount(blk[:, li, :].reshape(-1), minlength=E)[:E]
    return out, np.asarray(owner)


def aggregate_fit(total):
    """total [E] -> rank_of [E]"""
    order = np.argsort(-total, kind="stable")
    load, size, rank_of = np.zeros(R), np.zeros(R, dtype=np.int64), np.zeros(E, dtype=np.int64)
    for e in order:
        open_ranks = np.flatnonzero(size < PER)
        r = open_ranks[np.argmin(load[open_ranks])]
        rank_of[e], load[r], size[r] = r, load[r] + total[e], size[r] + 1
    for _ in range(300):
        hi, lo = int(np.argmax(load)), int(np.argmin(load))
        gap = load[hi] - load[lo]
        a, b = np.flatnonzero(rank_of == hi), np.flatnonzero(rank_of == lo)
        d = total[a][:, None] - total[b][None, :]
        ok = (d > 0) & (d < gap)
        if not ok.any():
            break
        i, j = np.unravel_index(np.argmin(np.where(ok, np.abs(d - gap / 2), np.inf)), d.shape)
        rank_of[a[i]], rank_of[b[j]] = lo, hi
        load[hi] -= d[i, j]
        load[lo] += d[i, j]
    return rank_of


def chunkwise_fit(x, rank_of, iters, rng, touched=None, decode_weight=0.0):
    """x [windows, E]; random swaps that lower sum_w max_r load[w, r].
    With touched [blocks, E] (0/1: expert used by a verify block) the cost adds decode_weight times the busiest rank's
    count of touched experts summed over blocks, each term relative to its value under the starting placement."""
    rank_of = rank_of.copy()
    load = np.stack([x[:, rank_of == r].sum(1) for r in range(R)], axis=1)  # [W, R]
    p0 = load.max(1).sum()
    use_dec = touched is not None and decode_weight > 0
    if use_dec:
        dload = np.stack([touched[:, rank_of == r].sum(1) for r in range(R)], axis=1)  # [B, R]
        d0 = dload.max(1).sum()
    cost = 1.0 + (decode_weight if use_dec else 0.0)
    for _ in range(iters):
        e1, e2 = rng.integers(E, size=2)
        r1, r2 = rank_of[e1], rank_of[e2]
        if r1 == r2:
            continue
        d = x[:, e2] - x[:, e1]
        new = load.copy()
        new[:, r1] += d
        new[:, r2] -= d
        c = new.max(1).sum() / p0
        if use_dec:
            dd = touched[:, e2] - touched[:, e1]
            dnew = dload.copy()
            dnew[:, r1] += dd
            dnew[:, r2] -= dd
            c += decode_weight * dnew.max(1).sum() / d0
        if c < cost:
            load, cost = new, c
            if use_dec:
                dload = dnew
            rank_of[e1], rank_of[e2] = r2, r1
    return rank_of


def verify_blocks(dec, lo, hi):
    """Consecutive 8-token blocks of decode rows [lo, hi) -> [blocks, layers, E] 0/1 expert-touched matrix"""
    n = (hi - lo) // 8
    out = np.zeros((n, dec.shape[1], E), dtype=np.float64)
    rows = np.asarray(dec[lo : lo + n * 8]).astype(np.int64).reshape(n, 8, dec.shape[1], -1)
    for li in range(dec.shape[1]):
        ids = rows[:, :, li, :].reshape(n, -1)
        out[np.arange(n)[:, None], li, ids] = 1.0
    return out


def distinct_ratio(blocks, placement):
    """blocks [B, L, E] -> busiest/mean count of touched experts over ranks, summed over layers and blocks"""
    hi = mean = 0.0
    for li in range(blocks.shape[1]):
        dload = np.stack([blocks[:, li][:, placement[li] == r].sum(1) for r in range(R)], axis=1)
        hi, mean = hi + dload.max(1).sum(), mean + dload.mean(1).sum()
    return hi / mean


def ratio(x, rank_of):
    """x [windows, E] -> (sum of busiest, sum of mean) over windows"""
    load = np.stack([x[:, rank_of == r].sum(1) for r in range(R)], axis=1)
    return load.max(1).sum(), load.mean(1).sum()


def score(chunks, placement):
    """chunks [C, L, E], placement [L][E] rank_of -> route-weighted busiest/mean"""
    hi = mean = 0.0
    for li in range(chunks.shape[1]):
        h, m = ratio(chunks[:, li], placement[li])
        hi, mean = hi + h, mean + m
    return hi / mean


def to_physical(rank_of):
    """rank_of [E] -> physical_to_logical row: rank r holds physical ids [32r, 32r+32)"""
    row = []
    for r in range(R):
        row.extend(int(e) for e in np.flatnonzero(rank_of == r))
    return row


def decode_table(dec, placements, names):
    """Verify-step batches (bs requests x 8 consecutive tokens): busiest/mean over ranks, summed over layers,
    of the routes and of the distinct experts a rank touches (small batches pay per expert touched)."""
    rng = np.random.default_rng(1)
    print("decode batches | " + " | ".join(f"{n}: routes  distinct" for n in names))
    for bs in (1, 4, 16, 32):
        acc = np.zeros((len(placements), 4))
        for _ in range(40):
            starts = rng.integers(0, dec.shape[0] - 8, size=bs)
            rows = np.concatenate([np.asarray(dec[s : s + 8]) for s in starts]).astype(np.int64)  # [bs*8, L, 8]
            for li in range(rows.shape[1]):
                cnt = np.bincount(rows[:, li, :].reshape(-1), minlength=E)[:E]
                for pi, placement in enumerate(placements):
                    routes = np.bincount(placement[li], weights=cnt, minlength=R)
                    distinct = np.bincount(placement[li], weights=(cnt > 0), minlength=R)
                    acc[pi] += (routes.max(), routes.mean(), distinct.max(), distinct.mean())
        print(f"   bs {bs:3d}     | " + " | ".join(f"{a[0] / a[1]:.3f}  {a[2] / a[3]:.3f}" for a in acc))


def fit_all(chunks, subs, iters, rng, chunkwise=True, blocks=None, decode_weight=0.0):
    placement = []
    for li in range(chunks.shape[1]):
        rank_of = aggregate_fit(chunks[:, li].sum(0))
        if chunkwise:
            rank_of = chunkwise_fit(subs[:, li], rank_of, iters, rng, None if blocks is None else blocks[:, li], decode_weight)
        placement.append(rank_of)
    return placement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--bounds", help="OUT.bounds.npy of export_long_routes.py: windows then stay inside one prompt")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--sub", type=int, default=16384)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--folds", type=int, default=2, help="cross-validation folds, split by prompt")
    ap.add_argument("--also", help="another routes file to score the final placement on (never fitted)")
    ap.add_argument("--skip-score", type=int, default=0,
                    help="also report held-out scores on windows that start this many tokens into each prompt")
    ap.add_argument("--decode", help="decode routes file: verify-step imbalance under stock and the final placement")
    ap.add_argument("--decode-weight", type=float, default=0.0,
                    help="> 0: also fit the verify-step term (busiest rank's touched experts) on --decode, with this weight")
    ap.add_argument("--out")
    ap.add_argument("--score-json", help="only score this placement file on the routes (and --decode), then exit")
    args = ap.parse_args()
    routes = np.load(args.routes, mmap_mode="r")
    bounds = np.load(args.bounds) if args.bounds else None
    chunks, owner = window_counts(routes, args.tokens, bounds)
    subs, sub_owner = window_counts(routes, args.sub, bounds) if args.sub != args.tokens else (chunks, owner)
    C, L = chunks.shape[:2]
    rng = np.random.default_rng(0)
    stock = [np.arange(E) // PER for _ in range(L)]
    prompts = np.unique(owner)
    print(f"{C} windows of {args.tokens} tokens from {len(prompts)} prompts, {L} layers; stock placement busiest/mean {score(chunks, stock):.3f}")
    if bounds is None:
        fold_of = (np.arange(C) * args.folds) // C  # contiguous blocks of the stream
        sub_fold = (np.arange(subs.shape[0]) * args.folds) // subs.shape[0]
    else:
        fold_of, sub_fold = owner % args.folds, sub_owner % args.folds
    dec = np.load(args.decode, mmap_mode="r") if args.decode else None
    use_dec = dec is not None and args.decode_weight > 0
    half = dec.shape[0] // 2 if dec is not None else 0
    dec_halves = [verify_blocks(dec, 0, half), verify_blocks(dec, half, dec.shape[0])] if dec is not None else None
    if dec is not None:
        print(f"verify blocks (8 tokens): stock busiest/mean touched experts {distinct_ratio(np.concatenate(dec_halves), stock):.3f}")
    if args.score_json:
        rows = json.load(open(args.score_json))["physical_to_logical_map"]
        given = []
        for row in rows:
            rank_of = np.empty(E, dtype=np.int64)
            rank_of[np.asarray(row)] = np.arange(E) // PER
            given.append(rank_of)
        per_prompt = [f"{score(chunks[owner == p], given):.3f}" for p in prompts]
        print(f"{args.score_json}: busiest/mean {score(chunks, given):.3f} (stock {score(chunks, stock):.3f}); per prompt: {' '.join(per_prompt)}")
        if args.skip_score:
            late, _ = window_counts(routes, args.tokens, bounds, skip=args.skip_score)
            print(f"  windows starting {args.skip_score} tokens in: {score(late, given):.3f} (stock {score(late, stock):.3f})")
        if dec is not None:
            blocks = np.concatenate(dec_halves)
            print(f"  verify blocks: touched experts busiest/mean {distinct_ratio(blocks, given):.3f} (stock {distinct_ratio(blocks, stock):.3f})")
        return
    late, late_owner = window_counts(routes, args.tokens, bounds, skip=args.skip_score) if args.skip_score else (None, None)
    late_fold = None if late is None else (late_owner % args.folds if bounds is not None else (np.arange(late.shape[0]) * args.folds) // late.shape[0])
    if late is not None:
        print(f"windows starting {args.skip_score} tokens into each prompt: {late.shape[0]}; stock busiest/mean {score(late, stock):.3f}")
    for name in ("aggregate", "chunkwise") + (("chunk+decode",) if use_dec else ()):
        tr_scores, te_scores, dec_scores, late_scores = [], [], [], []
        for f in range(args.folds):
            tr, te = fold_of != f, fold_of == f
            blocks = dec_halves[f % 2] if name == "chunk+decode" else None
            placement = fit_all(chunks[tr], subs[sub_fold != f], args.iters, rng, chunkwise=name != "aggregate",
                                blocks=blocks, decode_weight=args.decode_weight)
            tr_scores.append(score(chunks[tr], placement))
            te_scores.append(score(chunks[te], placement))
            if late is not None:
                late_scores.append(score(late[late_fold == f], placement))
            if dec is not None:
                dec_scores.append(distinct_ratio(dec_halves[1 - f % 2], placement))  # the half never fitted
        extra = f"   verify blocks held-out {np.mean(dec_scores):.3f}" if dec_scores else ""
        if late_scores:
            extra += f"   late windows held-out {np.mean(late_scores):.3f}"
        print(f"{name:12s}: train {np.mean(tr_scores):.3f}  held-out {np.mean(te_scores):.3f}   (folds: {', '.join(f'{v:.3f}' for v in te_scores)}){extra}")
    if args.out:
        placement = fit_all(chunks, subs, args.iters, rng, blocks=np.concatenate(dec_halves) if use_dec else None, decode_weight=args.decode_weight)
        print(f"fit on everything: busiest/mean {score(chunks, placement):.3f} (in-sample)")
        if args.also:
            other, _ = window_counts(np.load(args.also, mmap_mode="r"), args.tokens)
            print(f"on {args.also}: stock {score(other, stock):.3f} -> {score(other, placement):.3f} (never fitted)")
        if dec is not None:
            decode_table(dec, [stock, placement], ["stock", "fitted"])
        rows = [to_physical(p) for p in placement]
        # 32 ids per line: a patch may not add lines over 400 characters
        body = ",\n".join("[\n" + ",\n".join(",".join(map(str, row[i : i + 32])) for i in range(0, E, 32)) + "\n]" for row in rows)
        open(args.out, "w").write('{"physical_to_logical_map": [\n' + body + "\n]}\n")
        assert json.load(open(args.out))["physical_to_logical_map"] == rows
        print("wrote", args.out)


if __name__ == "__main__":
    main()
