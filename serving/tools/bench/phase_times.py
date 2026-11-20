"""Where a route-row launch spends its time (rig-only; trees instrumented by hand: scratch-phase-old / -new).

    cd /tmp && PYTHONPATH=/work/serving/scratch-phase-new/python python /work/serving/rig/bench/phase_times.py [--maxm N]
The instrumented kernel stamps the global timer of CTAs 0 and 66 at kernel entry, after the schedule, at the end of
the consumer loop and at the end of the combine (ctrl[768..]). For recorded windows and every rank whose call is ONE
launch of at most 8,185 rows: wall time and the three phase lengths, median of 7 runs, averaged over the calls.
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
ap.add_argument("--maxm", type=int, default=0)
ap.add_argument("--max-rows", type=int, default=8185)
ap.add_argument("--min-rows", type=int, default=3000)
args = ap.parse_args()
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

if args.maxm:
    E._MAX_ROWS_PER_LAUNCH = args.maxm
    E._LAUNCH_FILL_ROWS = args.maxm - (E.TOP_K - 1)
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
    for T in (8192, 16384):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        acc = []
        for wi in range(10):
            s = int(rng.integers(0, routes.shape[0] - T))
            win = np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
            ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
            counts = np.bincount(win.reshape(-1), minlength=G).reshape(R, L).sum(1)
            for rank in range(R):
                if counts[rank] > args.max_rows or counts[rank] < args.min_rows:
                    continue
                fn = lambda: E.muse_spark_nvfp4_experts(  # noqa: E731
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                    post_norm_weight=postw, local_start=L * rank)
                fn()
                torch.cuda.synchronize()
                runs = []
                for _ in range(7):
                    t0 = time.perf_counter()
                    fn()
                    torch.cuda.synchronize()
                    wall = (time.perf_counter() - t0) * 1e6
                    st = scratch.ctrl[768:784].cpu().numpy().astype(np.int64)
                    d = lambda a, b: float((st[b] - st[a]) % (1 << 32)) / 1e3  # noqa: E731
                    runs.append([wall, d(0, 1), d(1, 2), d(2, 3), d(8, 9), d(9, 10), d(10, 11)])
                acc.append([counts[rank]] + np.median(np.array(runs), axis=0).tolist())
        a = np.array(acc)
        print(f"T={T}: {len(a)} one-launch calls, rows mean {a[:, 0].mean():.0f} | wall {a[:, 1].mean():.1f} us | "
              f"CTA 0: schedule {a[:, 2].mean():.1f}, consumers {a[:, 3].mean():.1f}, combine {a[:, 4].mean():.1f} us | "
              f"CTA 66: schedule {a[:, 5].mean():.1f}, consumers {a[:, 6].mean():.1f}, combine {a[:, 7].mean():.1f} us", flush=True)
