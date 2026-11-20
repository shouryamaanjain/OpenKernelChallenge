"""b125 stress6: in the failing sequence (union graph replay, sync, eager consensus), record the intermediate buffers
with stream-ordered clones (no host sync between the three kernels).  python3 stress6.py [n]"""
import sys
import numpy as np
import torch
import triton
from sglang.kernels.ops.speculative import dflash

bs = 4
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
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
anchors = positions[:, 0]


def run(**kw):
    out.copy_(staged)
    dflash.substitute_lookup(pool, rows, anchors, best, out, greedy, scores, **kw)


run(); ref = out.cpu().numpy().copy()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    run(**UNION)

# the wrapper's three launches by hand (same arguments as substitute_lookup builds), with clones in between
import inspect
src = inspect.getsource(dflash.substitute_lookup)
search = dflash._lookup_tile[(bs, triton.cdiv(width, 128))]
stride = anchors.stride(0)
k1c = torch.empty_like(best[0]); k2c = torch.empty_like(best[1]); wc = torch.empty_like(out)
stat = {"wrong": 0, "key1 wrong": 0, "key2 wrong": 0, "walk seen wrong": 0}
k1_ref = k2_ref = None
examples = []
for i in range(N):
    g.replay(); torch.cuda.synchronize()
    out.copy_(staged)
    search(pool, rows, anchors, best, stride, width, 128)
    k1c.copy_(best[0])
    second = best[1]
    search(pool, rows, anchors, second, stride, width, 128, best)
    k2c.copy_(best[1])
    wc.copy_(out)
    # the apply launch exactly as the wrapper issues it: call the wrapper's tail by re-running the wrapper is not
    # possible without the searches, so use the wrapper itself on a second pass ONLY when this hand-made pass is done:
    # here we just issue the wrapper (it repeats both searches on already-filled cells: atomic max is idempotent).
    dflash.substitute_lookup(pool, rows, anchors, best, out, greedy, scores)
    o = out.cpu().numpy(); k1 = k1c.cpu().numpy(); k2 = k2c.cpu().numpy(); w = wc.cpu().numpy()
    if k1_ref is None and np.array_equal(o, ref):
        k1_ref, k2_ref = k1.copy(), k2.copy()
    if not np.array_equal(o, ref):
        stat["wrong"] += 1
        if k1_ref is not None:
            stat["key1 wrong"] += not np.array_equal(k1, k1_ref)
            stat["key2 wrong"] += not np.array_equal(k2, k2_ref)
        stat["walk seen wrong"] += not np.array_equal(w, walk)
        if len(examples) < 3:
            examples.append((i, np.nonzero((o != ref).any(1))[0].tolist(), k1.tolist(), k2.tolist()))
print("hand-issued searches + wrapper:", stat, "| key refs", None if k1_ref is None else (k1_ref.tolist(), k2_ref.tolist()))
for e in examples:
    print("   example", e)
