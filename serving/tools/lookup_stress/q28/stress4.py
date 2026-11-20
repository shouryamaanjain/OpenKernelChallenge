"""b125 stress4: what is being raced on when EAGER consensus follows a UNION-graph replay?  python3 stress4.py [n]"""
import sys, time
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

bs = 4
N = int(sys.argv[1]) if len(sys.argv) > 1 else 800
SLOTS = 7
width = dflash.W
rng = np.random.default_rng(593)
pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
rows = torch.arange(1, bs + 1, device="cuda")
positions = rows.new_full((bs, SLOTS + 1), width - 1)
best = pool.new_full((2, bs + 1), -1)
best_g = pool.new_full((2, bs + 1), -1)   # a separate buffer for the graph variants
out = rows.new_empty((bs, SLOTS))
out_g = rows.new_empty((bs, SLOTS))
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


def run(o=None, b=None, sync_after_copy=False, **kw):
    o = out if o is None else o
    b = best if b is None else b
    o.copy_(staged)
    if sync_after_copy:
        torch.cuda.synchronize()
    dflash.substitute_lookup(pool, rows, positions[:, 0], b, o, greedy, scores, **kw)


run(); ref = out.cpu().numpy().copy()


def graph(o, b, **kw):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run(o, b, **kw)
    return g


G = {"same buffers": graph(out, best, **UNION), "own best": graph(out, best_g, **UNION), "own out": graph(out_g, best, **UNION),
     "own best and out": graph(out_g, best_g, **UNION)}


def count(label, body, n=N):
    bad = 0; first = None
    for i in range(n):
        body()
        o = out.cpu().numpy()
        if not np.array_equal(o, ref):
            bad += 1
            if first is None:
                first = (i, np.nonzero((o != ref).any(1))[0].tolist())
    print(f"{label}: {bad} of {n} wrong; first {first}", flush=True)


for name, g in G.items():
    def body(g=g):
        g.replay(); torch.cuda.synchronize(); run()
    count(f"union graph ({name}) + sync, then eager consensus", body)

g0 = G["same buffers"]
def b_sleep():
    g0.replay(); torch.cuda.synchronize(); time.sleep(0.002); run()
count("same buffers, + 2 ms host sleep before the eager call", b_sleep)
def b_sync_copy():
    g0.replay(); torch.cuda.synchronize(); run(sync_after_copy=True)
count("same buffers, sync between out.copy_ and the lookup", b_sync_copy)
def b_prefill_out():
    g0.replay(); torch.cuda.synchronize(); out.fill_(7); torch.cuda.synchronize(); run()
count("same buffers, out overwritten with 7s (and synced) before the eager call", b_prefill_out)
