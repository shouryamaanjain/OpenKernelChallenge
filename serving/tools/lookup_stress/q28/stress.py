"""b125 stress (main thread, Nov 19 19:05 UTC): the consensus arm of test_cuda_full_window_latency fails now and then
(periodic ring, bs=4, row 0 not substituted). Repeat the eager call many times and find which stage goes wrong.
  python3 stress.py [bs] [n]      (inside okc-serve, PYTHONPATH = the tree's python dir)"""
import sys
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

bs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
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


def run(best, **kw):
    out.copy_(staged)
    dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)
    return out.cpu().numpy().copy()


for name, kw, two_d in (("union, best 2-D", dict(fork_agree=dflash.FORK_MAX, fork_split=dflash.FORK_MAX), True),
                        ("consensus, best 2-D", {}, True)):
    best = pool.new_full((2, bs + 1), -1) if two_d else pool.new_full((bs + 1,), -1)
    ref = run(best, **kw)
    bad = 0
    first = None
    kinds = {}
    for i in range(N):
        o = run(best, **kw)
        if not np.array_equal(o, ref):
            bad += 1
            rows_bad = tuple(np.nonzero((o != ref).any(1))[0].tolist())
            kinds[rows_bad] = kinds.get(rows_bad, 0) + 1
            if first is None:
                first = (i, rows_bad, o[rows_bad[0]].tolist(), ref[rows_bad[0]].tolist(), best.cpu().numpy().tolist())
    print(f"{name}: bs {bs}, {N} eager calls: {bad} differ from the first call; rows {kinds}; first {first}")
    print("   reference (first call):", ref.tolist()[:4])

# staged: the two searches by hand, reading the buffers after each, in consensus mode
best = pool.new_full((2, bs + 1), -1)
search = dflash._lookup_tile[(bs, (width + 127) // 128)]
stride = positions[:, 0].stride(0)
anoms = {"k1": 0, "k2": 0}
k1_ref = k2_ref = None
for i in range(N):
    best.fill_(-1)
    search(pool, rows, positions[:, 0], best, stride, width, 128)
    k1 = best[0].cpu().numpy().copy()
    search(pool, rows, positions[:, 0], best[1], stride, width, 128, best)
    k2 = best[1].cpu().numpy().copy()
    if k1_ref is None:
        k1_ref, k2_ref = k1, k2
        print("staged reference: key1", k1.tolist(), "-> m", (k1 // width).tolist(), "pos", (k1 % width).tolist(), "| key2", k2.tolist(), "-> m", (k2 // width).tolist(), "pos", (k2 % width).tolist())
    if not np.array_equal(k1, k1_ref):
        anoms["k1"] += 1
        if anoms["k1"] == 1:
            print("   key1 anomaly at", i, k1.tolist())
    if not np.array_equal(k2, k2_ref):
        anoms["k2"] += 1
        if anoms["k2"] <= 3:
            print("   key2 anomaly at", i, k2.tolist(), "m", (k2 // width).tolist(), "pos", (k2 % width).tolist())
print("staged searches with a sync after each:", anoms)
# unsynced: both searches back to back, then read
anom = 0
for i in range(N):
    best.fill_(-1)
    search(pool, rows, positions[:, 0], best, stride, width, 128)
    search(pool, rows, positions[:, 0], best[1], stride, width, 128, best)
    kk = best.cpu().numpy()
    if not (np.array_equal(kk[0], k1_ref) and np.array_equal(kk[1], k2_ref)):
        anom += 1
        if anom <= 3:
            print("   unsynced anomaly at", i, kk.tolist())
print("both searches back to back, read after:", anom, "anomalies of", N)
