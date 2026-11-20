"""What does each additional kernel launch of a route-row call cost? (rig-only, single GPU; one process per size)

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/launch_size_bench.py --maxm 8192|4096|2048
The route-row build's rows per launch (kernel MAXM) is patched before the first call (a JIT rebuild per size; the
scratch keeps the 8,192-row geometry, which smaller launches fit in; one size per process because the scratch's
two row copies sit at size-dependent offsets). The same windows of recorded prompt routing as expert_cost_fit.py
(seed 0), every rank: time per call, local rows, launches. Comparing sizes on identical routing gives the cost of
splitting the same rows over more launches (each launch re-streams a partial pass of every expert it touches).
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
ap = argparse.ArgumentParser()
ap.add_argument("--maxm", type=int, default=8192)
ap.add_argument("--windows", type=int, default=8)
ap.add_argument("--out", default="")
ap.add_argument("--cflag", action="append", default=[], help="extra build flag of the route-row variant")
args = ap.parse_args()
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

assert args.maxm <= E._MAX_ROWS_PER_LAUNCH
E._MAX_ROWS_PER_LAUNCH = args.maxm
E._LAUNCH_FILL_ROWS = args.maxm - (E.TOP_K - 1)
FILL = E._LAUNCH_FILL_ROWS
if args.cflag:
    _variant = E._variant

    def variant_with_flags(num_tokens):
        name, flags = _variant(num_tokens)
        return name, (flags + tuple(args.cflag) if name == "route_rows" else flags)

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
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
rows_out = []
with torch.inference_mode():
    for T in (16384, 8192):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        ts, ns, ls, slow, ref = [], [], [], [], None
        for wi in range(args.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
            counts = np.bincount(win.reshape(-1), minlength=G).reshape(R, L).sum(1)
            t_r = []
            for rank in range(R):
                fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                    post_norm_weight=postw, local_start=L * rank)
                out = fn()
                torch.cuda.synchronize()
                best = 1e9
                for _ in range(5):
                    t0 = time.perf_counter()
                    out = fn()
                    torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - t0)
                t_r.append(best * 1e6)
                ts.append(best * 1e6)
                ns.append(int(counts[rank]))
                ls.append(-(-int(counts[rank]) // FILL))
                rows_out.append((T, wi, rank, int(counts[rank]), best * 1e6, float(out.float().abs().sum())))
            slow.append(max(t_r))
        ts, ns, ls = np.array(ts), np.array(ns, float), np.array(ls, float)
        print(f"MAXM {args.maxm} T={T}: {len(ts)} calls | mean {ts.mean():.1f} us, slowest rank of a window {np.mean(slow):.1f} us | "
              f"rows mean {ns.mean():.0f}, launches mean {ls.mean():.2f} | ns per row {1e3 * ts.sum() / ns.sum():.1f}", flush=True)
if args.out:
    np.save(args.out, np.array(rows_out))
