"""Rig check for Batch 58's launch-step claim (GPU; NOT run by the scout): one rank's expert call, local rows swept
across the route-row build's launch boundaries (2 x 8,185 = 16,370 at T = 16,384; 8,185 at T = 8,192).

    cd /tmp && PYTHONPATH=/work/serving/wt-g/python python /work/serving/research/b58/launch_step_bench.py
Same setup as rig/bench/expert_cost_fit.py (same weights, x, w). For one recorded window (layer 30) and its busiest rank, the
rank's local routes are trimmed from the END of the token order (each trimmed route is re-pointed to the same local
expert index on rank 1, or 2, ..., whichever the row does not hold yet), so T, the kernel launches issued and the rest
of the routing stay the same and only the rank's local rows change. Prints time vs local rows.
Prediction: see research/b59/step_predict.log, which lists model S and model L for every point of this sweep
(corrected in Batch 59; the earlier "+250..400 us just past the boundary" was wrong for this trimming).
- The extra launch holds the LAST tokens, which touch few experts. At 16,380 rows it touches 3 experts; at 16,970,
  18.
- Model S (per-expert A cost + 41 us per launch) therefore predicts a step that grows: +80 us at 16,380, about +300 us
  by 16,970. The same at 8K.
- Model L (a flat 261 us per launch) predicts +260 us at once.
- The fit printed at the end gives about 106 / 82 us per launch under model S, and 261 under model L.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
FILL = 8192 - 7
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


def trimmed(win, rank, target):
    """win [T, 8] global ids; re-point the rank's local routes from the end of the token order until it holds
    `target` routes (no-op if it holds fewer)."""
    win = win.copy()
    local = np.argwhere(win // L == rank)  # (token, slot) in token order
    extra = len(local) - target
    for t, k in local[::-1][: max(extra, 0)]:
        e = win[t, k] % L
        for other in range(1, R):
            cand = ((rank + other) % R) * L + e
            if cand not in win[t]:
                win[t, k] = cand
                break
    return win


def bench(x, w, ids, rank):
    fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
        hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
        post_norm_weight=postw, local_start=L * rank)
    fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(7):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e6


with torch.inference_mode():
    for T, targets in ((16384, list(range(15770, 17000, 60)) + [16360, 16370, 16380, 16400]),
                       (8192, list(range(7600, 8800, 60)) + [8175, 8185, 8195, 8215])):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        s0 = {16384: 120000, 8192: 60000}[T]
        win = np.asarray(routes[s0 : s0 + T, 30, :]).astype(np.int64)
        # the busiest rank, so that every target is a trim
        rank = max(range(R), key=lambda r: int((win // L == r).sum()))
        print(f"T={T}: rank {rank} holds {int((win // L == rank).sum())} routes (targets above that are skipped)")
        out = []
        for target in sorted(set(targets)):
            ids_np = trimmed(win, rank, target)
            local = ids_np // L == rank
            n = int(local.sum())
            if n != target:
                continue
            per_tok = local.sum(1)
            first = np.cumsum(per_tok) - per_tok
            launches = int((first[per_tok > 0] // FILL).max()) + 1
            ids = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous()
            us = bench(x, w, ids, rank)
            out.append((n, launches, us))
            print(f"  local rows {n:6d}  launches {launches}  {us:8.1f} us")
        a = np.array(out, dtype=np.float64)
        X = np.column_stack([np.ones(len(a)), a[:, 0], a[:, 1]])
        c, *_ = np.linalg.lstsq(X, a[:, 2], rcond=None)
        print(f"  fit: {c[0]:.0f} us + {c[1] * 1e3:.1f} ns x rows + {c[2]:.0f} us per launch")
