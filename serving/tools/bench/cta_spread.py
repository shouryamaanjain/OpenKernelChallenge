"""Do the CTAs of a route-row launch finish their expert units together? (rig-only; tree: scratch-phase-new)

    cd /tmp && PYTHONPATH=/work/serving/scratch-phase-new/python python /work/serving/rig/bench/cta_spread.py
Every CTA stamps the global timer at the end of its consumer loop and at the end of its combine. For one-launch
calls of recorded routing: when the first, the median and the last CTA leave the consumer loop (after CTA 0's
kernel entry), how long a CTA's combine takes (median, max), and when the last combine ends.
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
scratch = E.muse_spark_nvfp4_experts_scratch(torch.device("cuda", 0))
nb = scratch.num_blocks
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
with torch.inference_mode():
    for T in (16384, 8192):
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        acc = []
        for wi in range(6):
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
                    c = scratch.ctrl.cpu().numpy().astype(np.int64)
                    t0 = c[636]
                    st = ((c[640 : 640 + 2 * nb].reshape(nb, 2) - t0) % (1 << 32)) / 1e3
                    cons, comb = st[:, 0], st[:, 1] - st[:, 0]
                    runs.append([cons.min(), np.median(cons), cons.max(), np.median(comb), comb.max(), st[:, 1].max(),
                                 st[:, 1].max() - cons.max()])
                acc.append([counts[rank]] + np.median(np.array(runs), axis=0).tolist())
        a = np.array(acc)
        print(f"T={T}: {len(a)} one-launch calls, rows mean {a[:, 0].mean():.0f} | consumer loop ends: first CTA {a[:, 1].mean():.0f}, "
              f"median {a[:, 2].mean():.0f}, last {a[:, 3].mean():.0f} us | a CTA's combine: median {a[:, 4].mean():.0f}, longest {a[:, 5].mean():.0f} us | "
              f"last combine ends at {a[:, 6].mean():.0f} us, {a[:, 7].mean():.0f} us after the last consumer loop", flush=True)
