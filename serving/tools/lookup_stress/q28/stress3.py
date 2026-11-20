"""b125 stress3: which stage is off when an eager call after graph replays fails; is it specific to the consensus
variant?  python3 stress3.py [bs] [n]"""
import sys
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

bs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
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
graphs = {}
for name, kw in (("union", UNION), ("consensus", {})):
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run(**kw)
    graphs[name] = g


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


for gname in ("union", "consensus"):
    for ename, ekw in (("union", UNION), ("consensus", {})):
        def body(g=graphs[gname], kw=ekw):
            g.replay(); torch.cuda.synchronize(); run(**kw)
        count(f"graph {gname} replay + sync, then EAGER {ename}", body)

# no graph at all, but a synchronize before every eager call
def body_sync():
    torch.cuda.synchronize(); run()
count("sync, then EAGER consensus (no graph)", body_sync)

# eager consensus in stages after a union-graph replay + sync, reading the buffers after each stage
stride = positions[:, 0].stride(0)
search = dflash._lookup_tile[(bs, (width + 127) // 128)]
k1_ref = k2_ref = None
stat = {"key1": 0, "key2": 0, "final": 0}
for i in range(N):
    graphs["union"].replay(); torch.cuda.synchronize()
    out.copy_(staged)
    search(pool, rows, positions[:, 0], best, stride, width, 128)
    k1 = best[0].cpu().numpy().copy()
    search(pool, rows, positions[:, 0], best[1], stride, width, 128, best)
    k2 = best[1].cpu().numpy().copy()
    w_before = out.cpu().numpy().copy()
    # the apply through the public wrapper would redo the searches: call it and compare the final output only
    dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores)
    o = out.cpu().numpy()
    if k1_ref is None:
        k1_ref, k2_ref = k1, k2
    stat["key1"] += not np.array_equal(k1, k1_ref)
    stat["key2"] += not np.array_equal(k2, k2_ref)
    if not np.array_equal(o, ref):
        stat["final"] += 1
        if stat["final"] <= 2:
            print("   staged failure at", i, "| key1", k1.tolist(), "| key2", k2.tolist(), "| out before apply == staged walk:", np.array_equal(w_before, walk), "| rows wrong", np.nonzero((o != ref).any(1))[0].tolist())
print("staged after union-graph replay:", stat)
