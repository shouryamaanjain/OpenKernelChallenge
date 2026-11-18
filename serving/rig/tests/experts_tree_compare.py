"""The expert op of two trees on the same inputs (rig-only, single GPU): dump with one tree, check with the other.

    cd /tmp && PYTHONPATH=<tree A>/python python /work/serving/rig/tests/experts_tree_compare.py dump DIR
    cd /tmp && PYTHONPATH=<tree B>/python python /work/serving/rig/tests/experts_tree_compare.py check DIR
Cases, in one fixed order (the op's scratch carries state from call to call, so the order is part of the test):
recorded prompt routing at 16,384 rows for every rank, 8,192 / 1,100 / 2,048 / 5,000 / 20,000 rows, decode-size
calls (8, 32, 512, 1,024 tokens) between the large ones, one expert taking every row, a rank with no local route,
a rank holding all 8 routes of every row (several launches in any build), ids masked to -1 as lending does, and
each large case twice in a row. `check` compares row by row: identical rows, the largest relative row error.
A route's result depends on the kernel path its expert takes in its launch (small-count below 9 rows, or wide), so
trees with different launch sizes may differ by rounding on the rows of experts that change path, and nowhere
else: `check` computes those rows from the routing (the dump tree's launches hold 8,185 rows) and fails on any
other differing row.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
mode, out_dir = sys.argv[1], sys.argv[2]
tol = float(sys.argv[3]) if len(sys.argv) > 3 else 5e-3
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

raw = []
orig = TMU.make_nvfp4_weight_and_ref


def recording(n, k, dtype, *a, **kw):
    p, s, g, ref = orig(n, k, dtype, *a, **kw)
    raw.append((p.clone(), s.clone(), g.clone()))
    return p, s, g, ref


TMU.make_nvfp4_weight_and_ref = recording
dtype = torch.bfloat16
layer, post, pre = B.build_layer(L, G, H, H, dtype, 0)
TMU.make_nvfp4_weight_and_ref = orig
w13p, w2p = E.pack_muse_spark_nvfp4_experts(
    w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
    w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
postw = post._get_effective_weight().float().contiguous()
del raw, layer
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(7)
gen = torch.Generator(device="cpu").manual_seed(7)


def window(T):
    s = int(rng.integers(0, routes.shape[0] - T))
    return np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)


cases = []  # (name, ids [T, 8] global, local_start)
for rank in range(R):
    cases.append((f"16384 recorded rank {rank}", window(16384), L * rank))
    if rank in (1, 4):
        cases.append((f"8 tokens after rank {rank}", window(8), L * rank))
        cases.append((f"512 tokens after rank {rank}", window(512), L * ((rank + 3) % R)))
w = window(16384)
cases += [("16384 twice a", w, 64), ("16384 twice b", w, 64), ("32 tokens", window(32), 96)]
for T in (8192, 1100, 2048, 1024, 5000, 20000, 1025):
    cases.append((f"{T} recorded rank {T % R}", window(T), L * (T % R)))
one = window(4096).copy()
one = np.where(one // L == 2, one + 100, one)  # no route to rank 2 ...
one[:, 0] = 2 * L + 5  # ... except expert 5, on every row
cases.append(("4096 rows, one expert takes every row", one % G, 2 * L))
cases.append(("3000 rows, no local route", (window(3000) % (G - L)) + L, 0))
allr = np.stack([np.stack([rng.permutation(L)[:8] for _ in range(1024)])] * 16).reshape(16384, 8) + 3 * L
cases.append(("16384 rows, all 8 routes local", allr, 3 * L))
m = window(16384).copy()
m[(m == 37) & (np.arange(16384) % 8 < 5)[:, None]] = -1
m[(m == 44)] = -1
cases.append(("16384 recorded, ids masked to -1, rank 1", m, L))
cases.append(("16384 recorded, ids masked to -1, rank 5", m, 5 * L))
cases.append(("8 tokens last", window(8), 0))
cases.append(("9000 recorded rank 6", window(9000), 6 * L))



def launch_wide(ids_np, local_start, fill):
    """Per (token, slot): whether the route's expert takes the wide path in the route's launch (>= 9 rows of
    it there), for route-row launches cut every `fill` local routes in token order; False where not local."""
    local = (ids_np >= local_start) & (ids_np < local_start + L)
    per_token = local.sum(1)
    start = np.concatenate([[0], np.cumsum(per_token)[:-1]])
    launch = start // fill
    e = np.where(local, ids_np - local_start, 0)
    key = launch[:, None] * L + e
    counts = np.bincount(key[local], minlength=(int(launch.max()) + 1) * L)
    return local & (counts[key] >= 9)


def path_changes(ids_np, local_start, old_fill=8192 - 7, new_fill=None):
    """Tokens with a local route whose expert is on a different kernel path (small-count or wide) under the two
    launch sizes. Calls of at most 1,024 tokens are one token-build launch in every tree."""
    if ids_np.shape[0] <= 1024:
        return np.zeros(ids_np.shape[0], dtype=bool)
    new_fill = new_fill or E._LAUNCH_FILL_ROWS
    return (launch_wide(ids_np, local_start, old_fill) != launch_wide(ids_np, local_start, new_fill)).any(1)


os.makedirs(out_dir, exist_ok=True)
worst, bad = 0.0, 0
with torch.inference_mode():
    xs = {}
    for ci, (name, ids_np, local_start) in enumerate(cases):
        T = ids_np.shape[0]
        if T not in xs:
            x = pre(torch.randn((T, H), generator=gen).to(device="cuda", dtype=dtype)).contiguous()
            wts = torch.rand((T, 8), generator=gen).to("cuda") + 0.1
            xs[T] = (x, (wts / wts.sum(-1, keepdim=True)).float().contiguous())
        x, wts = xs[T]
        ids = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous()
        out = E.muse_spark_nvfp4_experts(
            hidden_states=x, topk_ids=ids, topk_weights=wts, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
            post_norm_weight=postw, local_start=local_start)
        torch.cuda.synchronize()
        path = f"{out_dir}/case{ci:02d}.pt"
        local = ((ids_np >= local_start) & (ids_np < local_start + L)).sum()
        if mode == "dump":
            torch.save(out.cpu(), path)
            print(f"{ci:2d} {name}: local routes {int(local)}, finite {bool(torch.isfinite(out.float()).all())}", flush=True)
            continue
        ref = torch.load(path).to("cuda").float()
        got = out.float()
        err = (got - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-30)
        differs = (got != ref).any(dim=1).cpu().numpy()
        expected = path_changes(ids_np, local_start)
        zero_ok = bool(((ref.abs().sum(1) == 0) == (got.abs().sum(1) == 0)).all())
        same = int((got == ref).all(dim=1).sum())
        mx = float(err.max())
        worst = max(worst, mx)
        stray = int((differs & ~expected).sum())
        ok = mx <= tol and zero_ok and bool(torch.isfinite(got).all()) and stray == 0
        bad += not ok
        print(f"{ci:2d} {name}: local routes {int(local)} | identical rows {same} of {T} | largest row error {mx:.1e} | "
              f"rows over 1e-4: {int((err > 1e-4).sum())} | rows with an expert that changes path {int(expected.sum())}, "
              f"differing rows outside them {stray} | {'ok' if ok else 'FAIL'}", flush=True)
if mode == "check":
    print(f"RESULT: {len(cases)} cases, {bad} failed, largest row error {worst:.1e}")
