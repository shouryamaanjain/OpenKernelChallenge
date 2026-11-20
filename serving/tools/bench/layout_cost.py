"""The route-row layout's own cost (rig-only, single GPU): the expert op on calls whose launches are all empty.

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/layout_cost.py
A rank with no local route runs only the layout kernels (the launches exit at once); reported per call for
T = 16,384 / 8,192 / 2,048, next to a rank with real routing for reference.
"""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096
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
with torch.inference_mode():
    for T in (16384, 8192, 2048):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        win = np.asarray(routes[5000 : 5000 + T, 30, :]).astype(np.int64)
        ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
        res = []
        for name, start in (("no local route", 100000), ("rank 2", 64)):
            fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
                hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                post_norm_weight=postw, local_start=start)
            fn()
            torch.cuda.synchronize()
            best = 1e9
            for _ in range(20):
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                best = min(best, time.perf_counter() - t0)
            res.append(f"{name} {best * 1e6:.0f} us")
        print(f"T={T}: " + " | ".join(res), flush=True)
