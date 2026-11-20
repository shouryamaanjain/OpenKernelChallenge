"""Prototype of the online expert-swap planner as batched integer tensor math (runs on CPU or GPU).

    python eplb_planner.py routes_long_place1.npy --bounds routes_long_place1.bounds.npy [--device cuda] [--check]

plan_swaps(counts, rank_of, ...) picks, for every layer at once, the swap of one expert on the layer's most often
busiest rank with one expert elsewhere that lowers the window's sum of busiest-rank routes the most. Everything is
int64, and ties are broken by index, so every rank computes the same plan from the same counts.
--check compares it swap for swap with the numpy reference in online_eplb_sim.py on the recorded stream.
"""
import argparse
import time

import numpy as np
import torch

E, R, PER = 256, 8, 32


def plan_swaps(counts: torch.Tensor, rank_of: torch.Tensor, max_swaps: int, min_gain_permille: int):
    """counts [W, L, E] int64 routes per expert per window chunk; rank_of [L, E] int64, updated in place.
    -> list of (layer, expert_a, expert_b) in application order."""
    W, L, _ = counts.shape
    dev = counts.device
    layers = torch.arange(L, device=dev)
    swaps = []
    for _ in range(max_swaps):
        load = torch.zeros(W, L, R, dtype=torch.int64, device=dev)
        load.scatter_add_(2, rank_of[None].expand(W, L, E), counts)
        cur = load.max(-1).values.sum(0)  # [L]
        busy_votes = torch.zeros(L, R, dtype=torch.int64, device=dev)
        busy_votes.scatter_add_(1, load.argmax(-1).t(), torch.ones(L, W, dtype=torch.int64, device=dev))
        # Ties between ranks go to the lowest rank id.
        busiest = (busy_votes * R + (R - 1 - torch.arange(R, device=dev))).argmax(-1)  # [L]
        members = torch.sort(rank_of * E + torch.arange(E, device=dev), dim=1).indices.view(L, R, PER)
        a = members[layers, busiest]  # [L, PER] experts on the busiest rank
        ca = counts.gather(2, a[None].expand(W, L, PER))  # [W, L, PER]
        d = counts[:, :, None, :] - ca[:, :, :, None]  # [W, L, PER, E] routes added to the busiest rank
        top = load.topk(3, dim=-1)
        v, idx = top.values, top.indices  # [W, L, 3]
        partner = torch.arange(R, device=dev).view(1, 1, R)
        b3 = busiest.view(1, L, 1)

        def free(k):
            return (idx[:, :, k : k + 1] != b3) & (idx[:, :, k : k + 1] != partner)

        # Busiest load among the ranks that are neither `busiest` nor the partner rank. [W, L, R]
        others = torch.where(free(0), v[:, :, 0:1], torch.where(free(1), v[:, :, 1:2], v[:, :, 2:3]))
        rb = rank_of[None].expand(W, L, E)
        hi = load.gather(2, busiest.view(1, L, 1).expand(W, L, 1))[:, :, :, None] + d
        lo = load.gather(2, rb)[:, :, None, :] - d
        new_max = torch.maximum(torch.maximum(hi, lo), others.gather(2, rb)[:, :, None, :])
        total = new_max.sum(0)  # [L, PER, E]
        same_rank = rank_of == busiest[:, None]  # [L, E]
        total = total.masked_fill(same_rank[:, None, :], torch.iinfo(torch.int64).max // (PER * E * 2))
        flat = total.view(L, PER * E)
        best = (flat * (PER * E) + torch.arange(PER * E, device=dev)).argmin(-1)  # unique keys: no ties
        gain = cur - flat.gather(1, best[:, None])[:, 0]
        # gain / mean load >= min_gain, in integers: mean load summed over the window = load.sum() / R.
        ok = gain * 1000 * R >= min_gain_permille * load.sum((0, 2))
        ok &= gain > 0
        if not bool(ok.any()):
            break
        li = layers[ok]
        ea = a[li, best[ok] // E]
        eb = best[ok] % E
        ra, rbk = rank_of[li, ea].clone(), rank_of[li, eb].clone()
        rank_of[li, ea], rank_of[li, eb] = rbk, ra
        swaps.extend(zip(li.tolist(), ea.tolist(), eb.tolist()))
    return swaps


def main():
    import sys

    sys.path.insert(0, ".")
    from online_eplb_sim import best_swap
    from place_fit import window_counts

    ap = argparse.ArgumentParser()
    ap.add_argument("routes")
    ap.add_argument("--bounds")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--swaps", type=int, default=4)
    ap.add_argument("--min-gain-permille", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--chunks", type=int, default=40)
    args = ap.parse_args()
    chunks, _ = window_counts(np.load(args.routes, mmap_mode="r"), 16384, np.load(args.bounds) if args.bounds else None)
    chunks = chunks[: args.chunks].astype(np.int64)
    C, L = chunks.shape[:2]
    rank_of = torch.arange(E, device=args.device).div(PER, rounding_mode="floor")[None].repeat(L, 1)
    ref = np.repeat(np.arange(R), PER)[None].repeat(L, 0)
    counts_all = torch.from_numpy(chunks).to(args.device)
    n_swaps, t_plan, mismatches = 0, 0.0, 0
    for t in range(C):
        lo = max(0, t + 1 - args.window)
        window = counts_all[lo : t + 1]
        if args.device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        swaps = plan_swaps(window, rank_of, args.swaps, args.min_gain_permille)
        if args.device != "cpu":
            torch.cuda.synchronize()
        t_plan += time.perf_counter() - t0
        n_swaps += len(swaps)
        if args.check:
            x_all = chunks[lo : t + 1].astype(np.float64)
            got = {}
            for li, ea, eb in swaps:
                got.setdefault(li, []).append((ea, eb))
            for li in range(L):
                x = x_all[:, li]
                load = np.stack([x[:, ref[li] == r].sum(1) for r in range(R)], axis=1)
                want = []
                for _ in range(args.swaps):
                    gain, e1, e2 = best_swap(x, ref[li], load)
                    if gain <= max(args.min_gain_permille / 1000 * load.mean(1).sum(), 1e-9):
                        break
                    r1, r2 = ref[li][e1], ref[li][e2]
                    dd = x[:, e2] - x[:, e1]
                    load[:, r1] += dd
                    load[:, r2] -= dd
                    ref[li][e1], ref[li][e2] = r2, r1
                    want.append((int(e1), int(e2)))
                if want != got.get(li, []):
                    mismatches += 1
                    ref[li] = rank_of[li].cpu().numpy()  # resync so later chunks stay comparable
    print(f"{C} chunks, window {args.window}: {n_swaps} swaps, plan time {1000 * t_plan / C:.2f} ms per chunk on {args.device}")
    if args.check:
        print(f"layer-chunks whose swap list differs from the numpy reference: {mismatches} of {C * L}")
    per_rank = torch.stack([(rank_of == r).sum(1) for r in range(R)], 1)
    print("every rank still holds 32 experts per layer:", bool((per_rank == PER).all()))


if __name__ == "__main__":
    main()
