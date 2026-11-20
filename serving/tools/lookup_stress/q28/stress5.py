"""b125 stress5: is the eager consensus result wrong at once, or overwritten later?  python3 stress5.py [n]"""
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


def run(**kw):
    out.copy_(staged)
    dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)


run(); ref = out.cpu().numpy().copy()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    run(**UNION)
print("streams: current", torch.cuda.current_stream().cuda_stream, "default", torch.cuda.default_stream().cuda_stream)
st = {"wrong at first read": 0, "right first, wrong 1 ms later": 0, "wrong first, right later": 0}
for i in range(N):
    g.replay(); torch.cuda.synchronize()
    run()
    torch.cuda.synchronize()
    o1 = out.cpu().numpy().copy()
    time.sleep(0.001)
    torch.cuda.synchronize()
    o2 = out.cpu().numpy().copy()
    w1, w2 = not np.array_equal(o1, ref), not np.array_equal(o2, ref)
    st["wrong at first read"] += w1
    st["right first, wrong 1 ms later"] += (not w1) and w2
    st["wrong first, right later"] += w1 and not w2
print("A (graph union, sync, eager consensus, sync, read, 1 ms, read):", st)

# B: the eager call does the copy and the kernels, but we look at the walk the apply kernel SAW: put a sentinel
# into out between the copy and the lookup is not possible without a sync; instead check whether the copy landed:
st = {"wrong": 0, "of which out != staged walk before the lookup": 0}
for i in range(N):
    g.replay(); torch.cuda.synchronize()
    out.copy_(staged)
    torch.cuda.synchronize()
    w0 = out.cpu().numpy().copy()
    dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores)
    o = out.cpu().numpy()
    if not np.array_equal(o, ref):
        st["wrong"] += 1
        st["of which out != staged walk before the lookup"] += not np.array_equal(w0, walk)
print("B (copy, sync + read, then lookup):", st)

# C: replace the graph replay by the same three ops issued eagerly on a side stream
side = torch.cuda.Stream()
bad = 0
for i in range(N):
    with torch.cuda.stream(side):
        run(**UNION)
    torch.cuda.synchronize()
    run()
    bad += not np.array_equal(out.cpu().numpy(), ref)
print("C (eager union on a SIDE stream, sync, eager consensus on the default stream):", bad, "of", N)
# D: graph replay, sync, eager consensus issued on the side stream
bad = 0
for i in range(N):
    g.replay(); torch.cuda.synchronize()
    with torch.cuda.stream(side):
        run()
        o = out.cpu().numpy()
    bad += not np.array_equal(o, ref)
print("D (graph union, sync, eager consensus on a side stream):", bad, "of", N)
