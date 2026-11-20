"""Cost of running a rank's expert stage as two calls: its own shard's rows first, then the rest (rig-only).

    cd /tmp && PYTHONPATH=/work/serving/snap-S2/python python /work/serving/rig/bench/split_call.py
For windows of recorded routing (16,384 rows) and every rank of an 8-rank node: one call over all rows, against
call A on the rank's own shard (rows r * T/8 .. (r+1) * T/8) plus call B on all rows with that shard's routes masked
out. Prints the mean times, i.e. what a split costs before any overlap with an incoming gather is counted, and
checks that every row's output is bit-identical to the single call's.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R, T = 32, 256, 4096, 8, 16384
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


def kernel(x, ids, w, rank):
    return E.muse_spark_nvfp4_experts(
        hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
        post_norm_weight=postw, local_start=L * rank)


def timed(fn, reps=4):
    out = fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3, out


routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
S = T // R
one, a_t, b_t, same = [], [], [], True
with torch.inference_mode():
    x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
    w = torch.rand((T, 8), device="cuda") + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    for wi in range(6):
        s = int(rng.integers(0, routes.shape[0] - T))
        win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
        ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
        for rank in range(R):
            lo, hi = rank * S, (rank + 1) * S
            t1, full = timed(lambda: kernel(x, ids, w, rank))
            xa, ia, wa = x[lo:hi].contiguous(), ids[lo:hi].contiguous(), w[lo:hi].contiguous()
            ta, out_a = timed(lambda: kernel(xa, ia, wa, rank))
            ids_b = ids.clone()
            ids_b[lo:hi] = -1
            tb, out_b = timed(lambda: kernel(x, ids_b, w, rank))
            one.append(t1)
            a_t.append(ta)
            b_t.append(tb)
            ok_a = torch.equal(out_a, full[lo:hi])
            ok_b = torch.equal(out_b[:lo], full[:lo]) and torch.equal(out_b[hi:], full[hi:])
            ok_z = bool((out_b[lo:hi] == 0).all())
            if not (ok_a and ok_b and ok_z) and same:
                da = (out_a.float() - full[lo:hi].float()).abs()
                rest = torch.cat([out_b[:lo], out_b[hi:]]).float() - torch.cat([full[:lo], full[hi:]]).float()
                print(f"window {wi} rank {rank}: own shard equal {ok_a} (rows differing {int((da.amax(1) > 0).sum())} of {S}, max abs {float(da.max()):.3e}, "
                      f"max |ref| {float(full.float().abs().max()):.2f}) | rest equal {ok_b} (rows differing {int((rest.abs().amax(1) > 0).sum())}, max abs "
                      f"{float(rest.abs().max()):.3e}) | masked rows zero {ok_z} (nonzero rows {int((out_b[lo:hi].float().abs().amax(1) > 0).sum())})", flush=True)
            same &= ok_a and ok_b and ok_z
print(f"one call {np.mean(one):.3f} ms | own shard {np.mean(a_t):.3f} ms + rest {np.mean(b_t):.3f} ms = {np.mean(a_t) + np.mean(b_t):.3f} ms "
      f"(split costs {np.mean(a_t) + np.mean(b_t) - np.mean(one):+.3f} ms) | slowest rank per window: one "
      f"{np.mean(np.max(np.array(one).reshape(-1, R), 1)):.3f}, split {np.mean(np.max((np.array(a_t) + np.array(b_t)).reshape(-1, R), 1)):.3f} ms | "
      f"every row bit-identical: {same}")
