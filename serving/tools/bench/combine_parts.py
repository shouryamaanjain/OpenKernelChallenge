"""Inside the route-row combine (rig-only; tree: scratch-phase-new with accumulators in the combine).

    cd /tmp && PYTHONPATH=/work/serving/scratch-phase-new/python python /work/serving/rig/bench/combine_parts.py [--batch N]
CTA 0's first consumer warp sums, over its tokens of a launch: the requests + wait of each batch, and per token the
time up to the barrier (sentinel check + sums of squares), in the barrier, and after it (coefficient, weighted
sum, store). One-launch calls of recorded routing at 16,384 and 8,192 tokens.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=0)
args = ap.parse_args()
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

if args.batch:
    _variant = E._variant

    def variant_with_flags(num_tokens):
        name, flags = _variant(num_tokens)
        return name, (flags + (f"-DCOMBINE_BATCH_N={args.batch}",) if name == "route_rows" else flags)

    E._variant = variant_with_flags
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
scratch = E.muse_spark_nvfp4_experts_scratch(torch.device("cuda", 0))
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
with torch.inference_mode():
    for T in (16384, 8192):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        acc = []
        for wi in range(5):
            s = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
            counts = np.bincount(win.reshape(-1), minlength=G).reshape(R, L).sum(1)
            for rank in range(R):
                if counts[rank] > E._LAUNCH_FILL_ROWS:
                    continue
                fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                    post_norm_weight=postw, local_start=L * rank)
                fn()
                torch.cuda.synchronize()
                runs = []
                for _ in range(5):
                    fn()
                    torch.cuda.synchronize()
                    runs.append(scratch.ctrl[700:708].cpu().numpy().astype(np.float64))
                acc.append(np.median(np.array(runs), axis=0))
        a = np.array(acc)
        routed, bare = a[:, 4].mean(), a[:, 5].mean()
        print(f"T={T}: {len(a)} calls | CTA 0: {routed:.0f} tokens with routes, {bare:.0f} without | stage + wait {a[:, 0].mean() / routed:.0f} ns per routed token | "
              f"per routed token: to the barrier {a[:, 1].mean() / routed:.0f} ns, barrier {a[:, 2].mean() / routed:.0f} ns, after {a[:, 3].mean() / routed:.0f} ns | "
              f"per route-less token {a[:, 6].mean() / max(bare, 1):.0f} ns | sentinel retries per call {a[:, 7].mean():.1f} | sum {(a[:, 0] + a[:, 1] + a[:, 2] + a[:, 3] + a[:, 6]).mean() / 1e3:.1f} us", flush=True)
