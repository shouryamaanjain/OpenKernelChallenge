"""b125 stress9: is the failure tied to the SECOND best row being an unaligned view (best[1] of a (2, bs+1) buffer)?
Same failing sequence (union graph replay, sync, eager consensus), with `best` of shape (2, COLS) for several COLS.
  python3 stress9.py [n] [bs]"""
import sys
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
bs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
SLOTS = 7
width = dflash.W
rng = np.random.default_rng(593)
pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
rows = torch.arange(1, bs + 1, device="cuda")
positions = rows.new_full((bs, SLOTS + 1), width - 1)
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
UNION = dict(fork_agree=dflash.FORK_MAX, fork_split=dflash.FORK_MAX)
for cols in (bs + 1, ((bs + 1 + 3) // 4) * 4, 64, 4096):
    best = pool.new_full((2, cols), -1)

    def run(**kw):
        out.copy_(staged)
        dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)

    for _ in range(3):
        run()
    ref = out.cpu().numpy().copy()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run(**UNION)
    bad = 0
    for i in range(N):
        g.replay(); torch.cuda.synchronize(); run()
        bad += not np.array_equal(out.cpu().numpy(), ref)
    print(f"bs {bs}: best shape (2, {cols}) -> second row at byte offset {cols * 4} (mod 16 = {cols * 4 % 16}), pointers {best.data_ptr() % 64} / {best[1].data_ptr() % 64} mod 64: {bad} of {N} wrong", flush=True)
