#!/usr/bin/env python3
"""b125/q31: determinism of the lookup on rings of REAL token ids at the judge's lengths, graph-only replays (the
server's mode). Every replay of one captured graph on unchanged inputs must give the first replay's proposals.
    PYTHONPATH=<tree>/python python3 real_stress.py [replays per draw = 20000] [request counts = 32,16]
Works on trees with the union kernel (1-D best) and with the consensus kernel ((2, rows) best). The walk of every
substituted row shares a random-length prefix with its chain, so forks at every slot and all three consensus classes
are exercised; the scores give each row its own confidence level."""
import inspect, sys, time
import numpy as np, torch
from sglang.kernels.ops.speculative import dflash

SLOTS = 7
z = np.load("/work/serving/research/b125/q31/real_rings.npz")
RINGS, ANCH = z["rings"], z["anchors"]
W = dflash.W
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
BSS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [32, 16]
consensus = "fork_agree" in inspect.signature(dflash.substitute_lookup).parameters
rng = np.random.default_rng(11)
print(f"tree kernel: {'consensus' if consensus else 'union'}; replays per draw {N}; draws {RINGS.shape[0]}", flush=True)
grand = [0, 0, 0]
for bs in BSS:
    pool = torch.empty((bs + 1, W), dtype=torch.int32, device="cuda")
    rows = torch.arange(1, bs + 1, device="cuda")
    positions = rows.new_full((bs, SLOTS + 1), W - 1)
    best = pool.new_full((2, bs + 1), -1) if consensus else pool.new_full((bs + 1,), -1)
    out = rows.new_empty((bs, SLOTS))
    greedy = rows.new_ones(bs, dtype=torch.uint8)
    scores = torch.zeros((bs, SLOTS, 16, 16), dtype=torch.float32, device="cuda")
    staged = rows.new_empty((bs, SLOTS))

    def run():
        out.copy_(staged)
        dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores)

    pool.copy_(torch.from_numpy(RINGS[0, : bs + 1]))
    positions[:, 0] = torch.from_numpy(ANCH[0, :bs]).cuda()
    staged.copy_(torch.from_numpy(rng.integers(40000, 50000, size=(bs, SLOTS))).cuda())
    run()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run()
    t0 = time.time()
    calls = wrong_calls = wrong_rows = 0
    cover = []
    for d in range(RINGS.shape[0]):
        sel = (np.arange(bs) * (32 // bs) + d) % 32
        pool[1:].copy_(torch.from_numpy(RINGS[d, 1 + sel]))
        positions[:, 0] = torch.from_numpy(ANCH[d, sel]).cuda()
        # pass 1: random walk and a walk the gates reject little (low confidence): the rows that substitute show their chain
        rand = rng.integers(40000, 50000, size=(bs, SLOTS))
        staged.copy_(torch.from_numpy(rand).cuda())
        scores.copy_(torch.from_numpy(rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)).cuda())
        g.replay()
        chain = out.cpu().numpy()
        has = (chain != rand).any(1)
        # pass 2: each such row walks its chain for a random number of slots, then parts; confidence differs per row
        a = rng.integers(0, SLOTS, size=bs)
        walk = np.where((np.arange(SLOTS)[None, :] < a[:, None]) & has[:, None], chain, rand)
        staged.copy_(torch.from_numpy(walk).cuda())
        hs = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
        hs[..., 0] += rng.choice([0.5, 2.0, 3.5, 5.0, 8.0], size=(bs, 1, 1))
        scores.copy_(torch.from_numpy(hs).cuda())
        g.replay()
        ref = out.clone()
        cover.append((int(has.sum()), int((ref != staged).any(1).sum().item())))
        bad_calls = torch.zeros((), dtype=torch.int64, device="cuda")
        bad_rows = torch.zeros((), dtype=torch.int64, device="cuda")
        for _ in range(N):
            g.replay()
            ne = (out != ref).any(1)
            bad_rows += ne.sum()
            bad_calls += ne.any()
        calls += N
        wrong_calls += int(bad_calls.item())
        wrong_rows += int(bad_rows.item())
    grand[0] += calls; grand[1] += wrong_calls; grand[2] += wrong_rows
    print(f"bs={bs:2d} real text: {wrong_calls} wrong calls ({wrong_rows} rows) of {calls} graph replays in {time.time() - t0:.0f}s; "
          f"per draw (rows with a chain, rows substituted in the reference): {cover}", flush=True)
print(f"TOTAL: {grand[1]} wrong calls ({grand[2]} rows) of {grand[0]}", flush=True)
