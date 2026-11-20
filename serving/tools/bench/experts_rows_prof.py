"""Run the expert op on one recorded window N times (for nsys): PYTHONPATH=<tree>/python python experts_rows_prof.py"""
import sys, time
import numpy as np, torch
sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
from sglang.test import test_marlin_utils as TMU
L, G, H = 32, 256, 4096
raw = []; orig = TMU.make_nvfp4_weight_and_ref
def recording(n, k, dtype, *a, **kw):
    p, s, g, ref = orig(n, k, dtype, *a, **kw); raw.append((p.clone(), s.clone(), g.clone())); return p, s, g, ref
TMU.make_nvfp4_weight_and_ref = recording
dtype = torch.bfloat16
layer, post, pre = B.build_layer(L, G, H, H, dtype, 0)
TMU.make_nvfp4_weight_and_ref = orig
w13p, w2p = E.pack_muse_spark_nvfp4_experts(w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
    w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous(); s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
postw = post._get_effective_weight().float().contiguous()
del raw, layer
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0); T = 16384
with torch.inference_mode():
    s = int(rng.integers(0, routes.shape[0] - T)); li = int(rng.integers(1, 61))
    win = np.asarray(routes[s:s+T, li, :]).astype(np.int64)
    counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]; rk = int(np.argmax(counts)); g = (win - 32 * rk) % 256
    x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
    w = torch.rand((T, 8), device="cuda") + 0.1; w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32).contiguous()
    for i in range(40):
        E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)
        torch.cuda.synchronize()
        time.sleep(0.002)
print("routes", counts[rk])
