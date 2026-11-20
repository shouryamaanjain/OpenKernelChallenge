"""b125 q30 equivalence: PL9q30's lookup kernels (= PL9q26 + a barrier in the apply kernel) must give exactly
PL9q26's outputs on every input. Random batches on the GPU, both modules loaded side by side.
  python3 equiv.py [n_batches]"""
import importlib.util, sys
import numpy as np
import torch

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m

A = load("dflash_q26", "/work/serving/research/b119/tree-cand26/python/sglang/kernels/ops/speculative/dflash.py")
B = load("dflash_q30", "/work/serving/research/b125/q30/tree-cand30/python/sglang/kernels/ops/speculative/dflash.py")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
SLOTS = 7
W = A.W
rng = np.random.default_rng(20261119)
tot = bad = sub = 0
for it in range(N):
    bs = int(rng.choice([1, 2, 3, 4, 8, 16, 32]))
    L = int(rng.choice([64, 300, 5000, 70000, W]))            # tokens written per ring
    vocab = int(rng.choice([4, 50, 3000, 150000]))
    rings = np.full((bs + 1, W), -1, dtype=np.int32)
    for r in range(1, bs + 1):
        kind = rng.integers(0, 4)
        if kind == 0:
            seq = rng.integers(0, vocab, size=L)
        elif kind == 1:
            per = int(rng.integers(1, 9)); seq = np.tile(rng.integers(0, vocab, size=per), L // per + 1)[:L]
        else:
            seq = rng.integers(0, vocab, size=L)
            k = int(rng.integers(3, 40))
            if L > 3 * k + 40:
                src = int(rng.integers(0, L - 2 * k - 20)); seq[L - k:] = seq[src:src + k]
        if rng.random() < 0.1 and L > 30:
            seq[rng.integers(0, L, size=3)] = -1
        rings[r, :L] = seq
    end = np.full(bs, L - 1)
    pool = torch.from_numpy(rings).cuda()
    rows_np = np.arange(1, bs + 1); 
    if bs > 2 and rng.random() < 0.3:
        rows_np[rng.integers(0, bs)] = 0                      # a padding lane
    rows = torch.from_numpy(rows_np).cuda()
    positions = torch.from_numpy(np.repeat(end[:, None], SLOTS + 1, 1)).cuda()
    scores_np = rng.normal(0, 1.0, (bs, SLOTS, 16, 16)).astype(np.float32)
    conf_rows = rng.random(bs) < 0.6
    scores_np[conf_rows, :, :, 0] += rng.choice([2.0, 4.0, 8.0, 12.0])
    if rng.random() < 0.1:
        scores_np[rng.integers(0, bs), rng.integers(0, SLOTS), 0, rng.integers(0, 16)] = np.nan
    scores = torch.from_numpy(scores_np).cuda()
    walk_np = rng.integers(0, vocab, size=(bs, SLOTS))
    for r in range(bs):                                        # make some walks agree with the ring's continuation
        if rng.random() < 0.6 and L > 40:
            a = int(rng.integers(0, 8)); 
            seq = rings[rows_np[r] if rows_np[r] else 1, :L]
            # continuation after the last occurrence of the final token, a cheap stand-in that often equals the chain
            idx = np.nonzero(seq[:-1] == seq[-1])[0]
            if len(idx):
                cont = seq[idx[-1] + 1: idx[-1] + 1 + a]
                walk_np[r, :len(cont)] = np.where(cont >= 0, cont, 0)
    greedy_np = np.ones(bs, dtype=np.uint8)
    if rng.random() < 0.1:
        greedy_np[rng.integers(0, bs)] = rng.choice([0, 2])
    greedy = torch.from_numpy(greedy_np).cuda()
    kw = {}
    if rng.random() < 0.3:
        kw = dict(n_min=int(rng.choice([3, 8, 12, 16])), conf_max=float(rng.choice([0.3, 0.7, 1.0])),
                  fork_min=int(rng.choice([3, 5, 9])), fork_max=float(rng.choice([0.0, 0.5, 0.95, 2.0])))
    outs = []
    for M in (A, B):
        best = pool.new_full((bs + 1,), -1)
        out = torch.from_numpy(walk_np).cuda()
        M.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, **kw)
        outs.append((out.cpu().numpy(), best.cpu().numpy()))
    tot += 1
    sub += int((outs[0][0] != walk_np).any(1).sum())
    if not (np.array_equal(outs[0][0], outs[1][0]) and np.array_equal(outs[0][1], outs[1][1])):
        bad += 1
        if bad <= 3:
            print("MISMATCH at batch", it, "bs", bs, "L", L, kw)
print(f"batches {tot}, rows substituted {sub}, mismatching batches {bad}")
