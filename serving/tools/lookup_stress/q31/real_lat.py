#!/usr/bin/env python3
"""b125/q31: latency of the union and the consensus lookup inside a CUDA graph on rings of REAL token ids at the
judge's lengths (real_rings.py). In the container, PYTHONPATH = the candidate tree. Prints net us over a graph that
only refreshes the proposals, per request count, median over the draws, plus the synthetic extremes for reference."""
import sys
from functools import partial
from statistics import median
import numpy as np, torch
from sglang.kernels.ops.speculative import dflash

SLOTS = 7
z = np.load("/work/serving/research/b125/q31/real_rings.npz")
RINGS, ANCH = z["rings"], z["anchors"]
W = dflash.W
rng = np.random.default_rng(7)


def measure(calls, n=12, groups=9):
    start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    samples = {k: [] for k in calls}
    for g in range(groups):
        for name in list(calls) if g % 2 == 0 else list(reversed(calls)):
            start.record()
            for _ in range(n):
                calls[name]()
            stop.record(); stop.synchronize()
            samples[name].append(start.elapsed_time(stop) * 1000 / n)
    return {k: np.array(v) for k, v in samples.items()}


for bs in (1, 4, 16, 32):
    pool = torch.empty((bs + 1, W), dtype=torch.int32, device="cuda")
    rows = torch.arange(1, bs + 1, device="cuda")
    positions = rows.new_full((bs, SLOTS + 1), W - 1)
    best = pool.new_full((2, bs + 1), -1)
    out = rows.new_empty((bs, SLOTS))
    greedy = rows.new_ones(bs, dtype=torch.uint8)
    host_scores = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
    host_scores[..., 0] += 2          # moderately confident walk: both gates are exercised
    scores = torch.from_numpy(host_scores).cuda()
    staged = rows.new_empty((bs, SLOTS))

    def lookup(fork_agree, fork_split):
        out.copy_(staged)
        dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, fork_agree=fork_agree, fork_split=fork_split)

    base = torch.cuda.CUDAGraph()
    with torch.cuda.graph(base):
        out.copy_(staged)
    pool.copy_(torch.from_numpy(RINGS[0, : bs + 1]))
    positions[:, 0] = torch.from_numpy(ANCH[0, :bs]).cuda()
    staged.copy_(torch.from_numpy(rng.integers(40000, 50000, size=(bs, SLOTS))).cuda())
    graphs = {"base": base.replay}
    for arm, fa, fs in (("union", dflash.FORK_MAX, dflash.FORK_MAX), ("consensus", dflash.FORK_AGREE, dflash.FORK_SPLIT)):
        run = partial(lookup, fa, fs)
        run()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        for _ in range(4):
            g.replay()
        graphs[arm] = g.replay
    res = {"real": [], "sparse": [], "periodic": []}
    subst = []
    for d in range(RINGS.shape[0]):
        # each draw: other rows of the 32 for smaller request counts, so that every draw differs
        sel = (np.arange(bs) * (32 // bs) + d) % 32
        pool[1:].copy_(torch.from_numpy(RINGS[d, 1 + sel]))
        positions[:, 0] = torch.from_numpy(ANCH[d, sel]).cuda()
        # the walk: the true continuation of the latest longest match is unknown here; random ids make every row a fork at slot 0
        t = measure(graphs)
        res["real"].append((median(t["union"] - t["base"]), median(t["consensus"] - t["base"])))
        graphs["consensus"]()
        subst.append(int((out != staged).any(1).sum()))
    for dist in ("sparse", "periodic"):
        if dist == "sparse":
            rings = rng.integers(100, 32000, size=(bs + 1, W), dtype=np.int32)
        else:
            rings = np.tile(np.arange(W, dtype=np.int32) % 4, (bs + 1, 1))
        pool.copy_(torch.from_numpy(rings))
        positions[:, 0] = W - 1
        t = measure(graphs)
        res[dist].append((median(t["union"] - t["base"]), median(t["consensus"] - t["base"])))
    r = np.array(res["real"])
    print(f"bs={bs:2d} REAL text ({len(r)} draws, lengths {int(ANCH.min()) + 1}-{int(ANCH.max()) + 1}): union {np.median(r[:, 0]):6.1f} us (min {r[:, 0].min():.1f}, max {r[:, 0].max():.1f}) | "
          f"consensus {np.median(r[:, 1]):6.1f} us (min {r[:, 1].min():.1f}, max {r[:, 1].max():.1f}) | consensus - union {np.median(r[:, 1] - r[:, 0]):+6.1f} us "
          f"(max {np.max(r[:, 1] - r[:, 0]):+.1f}) | rows substituted per draw {subst} || sparse union {res['sparse'][0][0]:.1f} consensus {res['sparse'][0][1]:.1f} | "
          f"periodic union {res['periodic'][0][0]:.1f} consensus {res['periodic'][0][1]:.1f}", flush=True)
