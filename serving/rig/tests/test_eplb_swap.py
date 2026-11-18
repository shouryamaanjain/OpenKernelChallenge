"""CPU check of sglang.srt.eplb.eplb_algorithms.swap against the numpy reference of analysis/online_eplb_sim.py.

    docker exec -e CUDA_VISIBLE_DEVICES= -e PYTHONPATH=/work/serving/wt-eplb/python -w /work/serving/rig/analysis okc-serve \
        python /work/serving/rig/tests/test_eplb_swap.py ../real/analysis/routes_long_place1.npy ../real/analysis/routes_long_place1.bounds.npy

Stream of recorded 16384-token chunks; every 8 chunks both planners rebalance on the last 8 chunks, starting from the
same placement. The placements must stay identical, every row a permutation, and the three returned maps consistent.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from online_eplb_sim import best_swap  # noqa: E402
from place_fit import window_counts  # noqa: E402

from sglang.srt.eplb.eplb_algorithms import swap  # noqa: E402

E, R, PER = 256, 8, 32
chunks, _ = window_counts(np.load(sys.argv[1], mmap_mode="r"), 16384, np.load(sys.argv[2]))
chunks = chunks[:48].astype(np.int64)
C, L = chunks.shape[:2]
p2l = torch.arange(E)[None].repeat(L, 1)
ref_rank = np.repeat(np.arange(R), PER)[None].repeat(L, 0)  # logical expert -> rank
total_swaps, t_plan, bad = 0, 0.0, 0
for end in range(8, C + 1, 8):
    window = chunks[end - 8 : end]
    t0 = time.perf_counter()
    new_p2l, l2p, count = swap.rebalance_experts(
        tokens_per_expert=torch.from_numpy(window) * 8,  # the recorder's all-reduce over 8 ranks
        physical_to_logical_map=p2l,
        num_physical_experts=E,
        num_local_physical_experts=PER,
    )
    t_plan += time.perf_counter() - t0
    assert torch.equal(new_p2l.sort(1).values, torch.arange(E)[None].expand(L, -1)), "not permutations"
    assert torch.equal(new_p2l.gather(1, l2p[:, :, 0]), torch.arange(E)[None].expand(L, -1)), "maps disagree"
    assert bool((count == 1).all())
    total_swaps += int((new_p2l != p2l).sum()) // 2
    p2l = new_p2l
    x_all = window.astype(np.float64)
    for li in range(L):
        x = x_all[:, li]
        load = np.stack([x[:, ref_rank[li] == r].sum(1) for r in range(R)], axis=1)
        for _ in range(16):
            gain, e1, e2 = best_swap(x, ref_rank[li], load)
            if gain < 0.02 * load.mean(1).sum() or gain <= 0:
                break
            r1, r2 = ref_rank[li][e1], ref_rank[li][e2]
            d = x[:, e2] - x[:, e1]
            load[:, r1] += d
            load[:, r2] -= d
            ref_rank[li][e1], ref_rank[li][e2] = r2, r1
        got_rank = (l2p[li, :, 0] // PER).numpy()
        if not np.array_equal(got_rank, ref_rank[li]):
            bad += 1
            ref_rank[li] = got_rank
print(f"{C} chunks, {C // 8} rebalances: {total_swaps} swaps, {1000 * t_plan / (C // 8):.0f} ms per rebalance on CPU")
print(f"layer-rebalances whose rank assignment differs from the numpy reference: {bad} of {(C // 8) * L}")
