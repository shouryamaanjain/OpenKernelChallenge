"""GPU timing of sglang.srt.eplb.eplb_algorithms.swap at the judge's size (62 layers, 256 experts, 8 ranks).

    docker exec -e PYTHONPATH=/work/serving/wt-eplb/python -w /work/serving/rig/analysis okc-serve \
        python /work/serving/rig/tests/bench_eplb_swap.py ../real/analysis/routes_long_place1.npy ../real/analysis/routes_long_place1.bounds.npy

Stream of recorded 16384-token chunks, a rebalance every 8 chunks on the last 8, as the stock manager would run it.
Prints the swaps and the wall time of each rebalance (synchronized), plus the time when nothing is left to gain.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
from place_fit import window_counts  # noqa: E402

from sglang.srt.eplb.eplb_algorithms import swap  # noqa: E402

E, PER = 256, 32
chunks, _ = window_counts(np.load(sys.argv[1], mmap_mode="r"), 16384, np.load(sys.argv[2]))
counts = torch.from_numpy(chunks[:64].astype(np.int64) * 8).cuda()
L = counts.shape[1]
p2l = torch.arange(E, device="cuda")[None].repeat(L, 1)
swap.rebalance_experts(tokens_per_expert=counts[:8], physical_to_logical_map=p2l, num_physical_experts=E, num_local_physical_experts=PER)
for end in range(8, 65, 8):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    new_p2l, _, _ = swap.rebalance_experts(
        tokens_per_expert=counts[end - 8 : end], physical_to_logical_map=p2l, num_physical_experts=E, num_local_physical_experts=PER
    )
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    moved = int((new_p2l != p2l).sum()) // 2
    layers = int((new_p2l != p2l).any(1).sum())
    print(f"rebalance at chunk {end}: {moved} swaps in {layers} layers, {1000 * dt:.1f} ms")
    p2l = new_p2l
torch.cuda.synchronize()
t0 = time.perf_counter()
swap.rebalance_experts(tokens_per_expert=counts[56:64], physical_to_logical_map=p2l, num_physical_experts=E, num_local_physical_experts=PER)
torch.cuda.synchronize()
print(f"same window again (little left to gain): {1000 * (time.perf_counter() - t0):.1f} ms; peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
