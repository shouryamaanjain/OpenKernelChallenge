"""The route-row layout's cost with real routing (rig-only): a tree copy whose launcher issues no expert launch.

    cd /tmp && PYTHONPATH=/work/serving/scratch-layout/python python /work/serving/rig/bench/layout_cost_routes.py
Recorded windows, every rank: best time of the op (= the five layout kernels) per call.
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

dev = torch.device("cuda", 0)
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
scratch = E.muse_spark_nvfp4_experts_scratch(dev)
w13 = torch.zeros((32, 512, 32, 1152), dtype=torch.uint8, device=dev)
w2 = torch.zeros((32, 256, 32, 1152), dtype=torch.uint8, device=dev)
s = torch.ones(32, device=dev)
postw = torch.ones(H, device=dev)
rng = np.random.default_rng(0)
with torch.inference_mode():
    for T in (16384, 8192, 2048):
        x = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
        w = torch.rand((T, 8), device=dev)
        ts = []
        for _ in range(4):
            st = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[st : st + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            ids = torch.from_numpy(win).to(device=dev, dtype=torch.int32).contiguous()
            for rank in range(8):
                fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13, w2=w2, w13_scale=s, w2_scale=s,
                    post_norm_weight=postw, local_start=L * rank)
                fn()
                torch.cuda.synchronize()
                best = 1e9
                for _ in range(10):
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - t0)
                ts.append(best * 1e6)
        print(f"T={T}: layout with real routing, mean {np.mean(ts):.0f} us (min {np.min(ts):.0f}, max {np.max(ts):.0f})", flush=True)
