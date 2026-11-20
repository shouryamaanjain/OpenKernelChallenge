"""b125 stress7: the same cross-variant sequences on a tree WITHOUT the consensus code (PL9q26 / PL9q23 kernels):
graph replay of variant X (+ sync), then an EAGER call of variant Y, for X, Y in {armed-only, union, bypass}.
  python3 stress7.py [n]      (PYTHONPATH = the tree's python dir)"""
import sys
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
SLOTS = 7
width = dflash.W
has_fork = hasattr(dflash, "FORK_MAX")
BSL = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "4,16").split(",")]
for bs in BSL:
    rng = np.random.default_rng(593)
    pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
    rows = torch.arange(1, bs + 1, device="cuda")
    positions = rows.new_full((bs, SLOTS + 1), width - 1)
    best = pool.new_full((bs + 1,), -1)
    out = rows.new_empty((bs, SLOTS))
    greedy = rows.new_ones(bs, dtype=torch.uint8)
    a = np.arange(bs) % SLOTS
    host_scores = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
    host_scores[..., 0] += 12
    host_scores[np.arange(0, bs, 2), a[::2]] = 0
    scores = torch.from_numpy(host_scores).cuda()
    rings = np.tile(np.arange(width, dtype=np.int32) % 4, (bs + 1, 1))
    expected_copy = rings[1:, :SLOTS]
    pool.copy_(torch.from_numpy(rings))
    walk = np.where(np.arange(SLOTS) < a[:, None], expected_copy, rng.integers(40000, 50000, size=(bs, SLOTS)))
    staged = torch.from_numpy(walk).cuda()
    V = {"armed": dict(fork_max=0.0) if has_fork else {}, "bypass": dict(conf_max=1.0, **({"fork_max": 0.0} if has_fork else {}))}
    if has_fork:
        V["union"] = {}

    def run(**kw):
        out.copy_(staged)
        dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)

    refs, graphs = {}, {}
    for name, kw in V.items():
        run(**kw); refs[name] = out.cpu().numpy().copy()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run(**kw)
        graphs[name] = g
    for gname in V:
        for ename in V:
            bad = 0
            for i in range(N):
                graphs[gname].replay(); torch.cuda.synchronize(); run(**V[ename])
                bad += not np.array_equal(out.cpu().numpy(), refs[ename])
            print(f"bs {bs}: graph {gname} + sync, then EAGER {ename}: {bad} of {N} wrong", flush=True)
