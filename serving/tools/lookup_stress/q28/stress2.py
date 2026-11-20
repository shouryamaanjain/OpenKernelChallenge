"""b125 stress2: reproduce the test's SEQUENCE (graph replays of one variant, then an eager call of another), and the
server's real mode (one captured graph holding both searches and the apply, replayed over and over).
  python3 stress2.py [bs] [n]"""
import sys
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

bs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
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
run(**UNION); ref_u = out.cpu().numpy().copy()
print("consensus reference == union reference:", np.array_equal(ref, ref_u), ref.tolist()[0], ref.tolist()[2])
g_union = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_union):
    run(**UNION)
g_cons = torch.cuda.CUDAGraph()
with torch.cuda.graph(g_cons):
    run()


def count(label, body, n=N):
    bad = 0; first = None
    for i in range(n):
        body()
        o = out.cpu().numpy()
        if not np.array_equal(o, ref):
            bad += 1
            if first is None:
                first = (i, np.nonzero((o != ref).any(1))[0].tolist(), best.cpu().numpy().tolist())
    print(f"{label}: {bad} of {n} wrong; first {first}", flush=True)


def seq_a():
    for _ in range(4):
        g_union.replay()
    run()


def seq_b():
    for _ in range(4):
        g_union.replay()
    torch.cuda.synchronize()
    run()


def seq_c():
    for _ in range(4):
        g_cons.replay()


def seq_d():
    g_union.replay(); g_cons.replay()


def seq_e():
    run(**UNION); run()


count("A: 4 union-graph replays, then EAGER consensus (the test's sequence)", seq_a)
count("B: the same with a synchronize before the eager call", seq_b)
count("C: 4 consensus-graph replays (the server's mode)", seq_c, n=4 * N)
count("D: union-graph replay then consensus-graph replay", seq_d, n=2 * N)
count("E: eager union then eager consensus", seq_e, n=2 * N)
