"""Dump the JIT NVFP4 expert kernel's output on recorded routing and on single-expert edge cases, to compare two
trees bit for bit (the uniform routing of experts_out_dump.py never gives an expert more than 64 routes in a launch).

    PYTHONPATH=<tree>/python python experts_out_dump_real.py OUT.pt [--routes ROUTES.npy]     (inside okc-serve, cwd /tmp)
    python experts_out_dump_real.py --diff A.pt B.pt
Cases: 3 windows of 16,384 recorded prompt tokens on their busiest rank; 1,024 tokens whose first n route to one
local expert for n in 65, 80, 96, 112, 128, 129, 200, 256, 1024 (the rest have no local route); 2,048 tokens with
two experts of 700 and 300 routes mixed with uniform routing.
"""
import sys

import numpy as np
import torch

if sys.argv[1] == "--diff":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    ok = True
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 0.0
    for k in a:
        same = torch.equal(a[k], b[k])
        if same:
            print(f"{k}: bit-identical")
            continue
        x, y = a[k].float(), b[k].float()
        rows = int((a[k] != b[k]).any(dim=1).sum())
        rel = float((x - y).norm() / x.norm())
        worst = float(((x - y).norm(dim=1) / x.norm(dim=1).clamp_min(1e-30)).max())
        ok &= rel <= tol and worst <= 100 * tol
        print(f"{k}: DIFFERENT in {rows} of {a[k].shape[0]} rows, rel L2 {rel:.2e}, worst row {worst:.2e}")
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

routes_path = sys.argv[sys.argv.index("--routes") + 1] if "--routes" in sys.argv else \
    "/work/serving/rig/real/analysis/routes_prompt_night1.npy"
L, G, H = 32, 256, 4096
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
torch.cuda.empty_cache()
gen = torch.Generator(device="cuda").manual_seed(7)
rng = np.random.default_rng(7)


def run(ids_np):
    T = ids_np.shape[0]
    ids = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous()
    x = pre(torch.randn((T, H), device="cuda", dtype=dtype, generator=gen)).contiguous()
    w = torch.rand((T, 8), device="cuda", generator=gen) + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    out = E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                     w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)
    torch.cuda.synchronize()
    return out.cpu()


cases = {}
with torch.inference_mode():
    routes = np.load(routes_path, mmap_mode="r")
    for wi in range(3):
        s = int(rng.integers(0, routes.shape[0] - 16384))
        li = int(rng.integers(1, 61))
        win = np.asarray(routes[s : s + 16384, li, :]).astype(np.int64)
        counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
        rk = int(np.argmax(counts))
        cases[f"recorded window {wi} (layer {li}, rank {rk}, {counts[rk]} local routes)"] = run((win - 32 * rk) % 256)
    for n in (65, 80, 96, 112, 128, 129, 200, 256, 1024):
        ids = np.full((1024, 8), 200, dtype=np.int64)
        ids[:n, 0] = 5
        cases[f"one expert, {n} routes"] = run(ids)
    ids = rng.integers(0, 256, size=(2048, 8))
    ids[:700, 0] = 3
    ids[700:1000, 1] = 17
    # a token keeps one route per expert
    for col in range(1, 8):
        dup = (ids[:, :col] == ids[:, col : col + 1]).any(axis=1)
        ids[dup, col] = 255
    cases["two hot experts in uniform routing"] = run(ids)
torch.save(cases, sys.argv[1])
print("saved", sys.argv[1], len(cases), "cases")
