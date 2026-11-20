"""b125 stress8: determinism matrix for a lookup kernel with the consensus cutoffs.
For bs in BS, history in (sparse, periodic, split): variants armed-only / union / consensus; every ordered pair
"graph replay of X, synchronize, EAGER call of Y" N times (the sequence that exposed PL9q27's nondeterminism), plus
graph-only replays of the consensus graph. Any output that differs from the variant's reference is a failure.
  python3 stress8.py [n] [bs,bs,...]     (PYTHONPATH = the tree's python dir)"""
import sys
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
BS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,4,16,32").split(",")]
SLOTS = 7
width = dflash.W
total = bad_total = 0
for bs in BS:
    for hist in ("sparse", "periodic", "split"):
        rng = np.random.default_rng(593 + bs)
        pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
        rows = torch.arange(1, bs + 1, device="cuda")
        positions = rows.new_full((bs, SLOTS + 1), width - 1)
        best = pool.new_full((2, bs + 1), -1)
        out = rows.new_empty((bs, SLOTS))
        greedy = rows.new_ones(bs, dtype=torch.uint8)
        a = np.arange(bs) % SLOTS
        host_scores = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
        host_scores[..., 0] += 12
        host_scores[np.arange(0, bs, 2), a[::2]] = 0          # even rows: unsure at the fork
        if bs >= 3:
            host_scores[np.arange(1, bs, 4), a[1::4], 0] -= 9   # some odd rows: p_fork between the cutoffs (~0.57)
        scores = torch.from_numpy(host_scores).cuda()
        if hist == "periodic":
            rings = np.tile(np.arange(width, dtype=np.int32) % 4, (bs + 1, 1))
            expected_copy = rings[1:, :SLOTS]
        else:
            rings = rng.integers(100, 32000, size=(bs + 1, width), dtype=np.int32)
            rings[:, 300:316] = np.arange(16)
            rings[:, -16:] = rings[:, 300:316]
            if hist == "split":                                # an earlier copy that continues differently
                rings[:, 100:116] = np.arange(16)
                rings[:, 116:123] = rings[:, 316:323]
                rings[:, 118] += 1
            expected_copy = rings[1:, 316 : 316 + SLOTS]
        pool.copy_(torch.from_numpy(rings))
        walk = np.where(np.arange(SLOTS) < a[:, None], expected_copy, rng.integers(40000, 50000, size=(bs, SLOTS)))
        staged = torch.from_numpy(walk).cuda()
        V = {"armed": dict(fork_max=0.0, fork_agree=0.0, fork_split=0.0),
             "union": dict(fork_agree=dflash.FORK_MAX, fork_split=dflash.FORK_MAX), "consensus": {}}

        def run(**kw):
            out.copy_(staged)
            dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)

        refs, graphs = {}, {}
        for name, kw in V.items():
            for _ in range(3):
                run(**kw)
            refs[name] = out.cpu().numpy().copy()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run(**kw)
            graphs[name] = g
        sub = {n: int((refs[n] != walk).any(1).sum()) for n in V}
        line = []
        for gname in V:
            for ename in V:
                bad = 0
                for i in range(N):
                    graphs[gname].replay(); torch.cuda.synchronize(); run(**V[ename])
                    bad += not np.array_equal(out.cpu().numpy(), refs[ename])
                total += N; bad_total += bad
                if bad:
                    line.append(f"{gname}->{ename}:{bad}")
        bad = 0
        for i in range(4 * N):
            graphs["consensus"].replay()
            if i % 4 == 3:
                bad += not np.array_equal(out.cpu().numpy(), refs["consensus"])
        total += N; bad_total += bad
        if bad:
            line.append(f"graph-only consensus:{bad}")
        print(f"bs {bs:2d} {hist:8s}: rows substituted armed/union/consensus {sub['armed']}/{sub['union']}/{sub['consensus']} | failures: {line if line else 'none'}", flush=True)
print(f"TOTAL sequences {total}, wrong {bad_total}")
