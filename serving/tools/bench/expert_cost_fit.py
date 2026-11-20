"""What a rank's expert stage costs as a function of its routing (rig-only, single GPU): a least-squares fit.

    cd /tmp && PYTHONPATH=/work/serving/wt-g/python python /work/serving/rig/bench/expert_cost_fit.py
For windows of recorded routing (16,384 rows, and 8,192) and every rank of an 8-rank node, times the rank's expert
call and records its local routes, its passes (sum over its experts of ceil(routes / 128): the kernel runs an
expert in passes of up to 128 routes), its active experts and the rows with at least one local route. Fits
time = a + b routes + c passes (+ d rows), prints the coefficients and the residuals of each model, i.e. how well
"routes" alone, or routes + passes, predict the time the lending plan tries to balance.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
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
rng = np.random.default_rng(0)
samples = []
with torch.inference_mode():
    for T, windows in ((16384, 16), (8192, 12)):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        for _ in range(windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
            counts = np.bincount(win.reshape(-1), minlength=G).reshape(R, L)
            for rank in range(R):
                fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                    post_norm_weight=postw, local_start=L * rank)
                fn()
                torch.cuda.synchronize()
                best = 1e9
                for _ in range(5):
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - t0)
                c = counts[rank]
                local_rows = int(((win // L) == rank).any(1).sum())
                samples.append((T, best * 1e6, int(c.sum()), int(np.ceil(c / 128).sum()), int((c > 0).sum()), local_rows))
a = np.array(samples, dtype=np.float64)
t = a[:, 1]
print(f"{len(a)} samples; time {t.min():.0f}..{t.max():.0f} us; routes {a[:, 2].min():.0f}..{a[:, 2].max():.0f}; passes "
      f"{a[:, 3].min():.0f}..{a[:, 3].max():.0f}; active experts {a[:, 4].min():.0f}..{a[:, 4].max():.0f}")
for name, cols in (("routes", [2]), ("routes + passes", [2, 3]), ("routes + passes + rows", [2, 3, 5]),
                   ("routes + rows", [2, 5]), ("routes + passes + experts", [2, 3, 4])):
    X = np.column_stack([np.ones(len(a))] + [a[:, c] for c in cols])
    coef, *_ = np.linalg.lstsq(X, t, rcond=None)
    res = (X @ coef - t) / t
    print(f"{name:26s}: const {coef[0]:7.1f} us, " + ", ".join(f"{c * 1e3:8.1f} ns" for c in coef[1:])
          + f" | residual rms {100 * np.sqrt((res ** 2).mean()):.1f}%, worst {100 * np.abs(res).max():.1f}%"
          + (f" | a pass = {coef[2] / coef[1]:.0f} routes" if cols[:2] == [2, 3] else ""))
np.save("/work/serving/rig/logs/expert_cost_samples.npy", a)
