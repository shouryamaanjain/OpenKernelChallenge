"""Small expert-kernel cases for compute-sanitizer (rig-only): every pass geometry once, short calls.

    cd /tmp && PYTHONPATH=<tree>/python compute-sanitizer --tool memcheck python /work/serving/rig/tests/experts_sanitize_cases.py
Cases: 8 tokens (small build), 24 tokens (multi-pass build), 1,024 tokens with experts of 3, 12, 40, 64, 70, 100, 128,
200 routes (A path, mma.sync, wgmma 48 / 64, wide 80 / 112 / 128 and two wide passes), 2,100 tokens (three launches,
the last one partial), and calls above 1,024 tokens that fill a launch to its last row, give one expert 64 passes,
have no local route, or only at the end. Prints OK when every output is finite.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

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
gen = torch.Generator(device="cuda").manual_seed(3)
rng = np.random.default_rng(3)


def run(name, ids_np):
    T = ids_np.shape[0]
    ids = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous()
    x = pre(torch.randn((T, H), device="cuda", dtype=dtype, generator=gen)).contiguous()
    w = torch.rand((T, 8), device="cuda", generator=gen) + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    out = E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                     w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)
    torch.cuda.synchronize()
    ok = bool(torch.isfinite(out.float()).all())
    print(f"{name}: tokens {T} finite {ok}", flush=True)
    return ok


def uniform(T):
    ids = rng.integers(0, 256, size=(T, 8))
    for col in range(1, 8):
        dup = (ids[:, :col] == ids[:, col : col + 1]).any(axis=1)
        ids[dup, col] = 255
    return ids


ok = True
with torch.inference_mode():
    ok &= run("small build", uniform(8))
    ok &= run("multi-pass build", uniform(24))
    ids = np.full((1024, 8), 200, dtype=np.int64)
    row = 0
    for e, n in enumerate((3, 12, 40, 64, 70, 100, 128, 200)):
        ids[row : row + n, 0] = e
        row += n
    ok &= run("every pass geometry", ids)
    big = uniform(2100)
    big[:150, 0] = 7
    ok &= run("three launches", big)
    # calls above 1,024 tokens: launches filled with routes (8,192 per launch in trees that have the route-row build)
    dense = (np.arange(8)[None, :] * 4 + rng.integers(0, 4, size=(1100, 8))) % 32
    ok &= run("every slot local: a full launch, then a short one", dense)
    one = np.full((9000, 8), 200, dtype=np.int64)
    one[:, 2] = 5
    ok &= run("one expert with 8,192 routes in a launch, then 808", one)
    ok &= run("no local route", np.full((1500, 8), 200, dtype=np.int64))
    tail = np.full((1500, 8), 200, dtype=np.int64)
    tail[1400:, :] = dense[:100]
    ok &= run("local routes only in the last tokens", tail)
    # trees whose route-row launch holds 20,480 rows: two launches, the first filled to its last row, and a
    # token without local routes at the start of the second
    dense2 = (np.arange(8)[None, :] * 4 + rng.integers(0, 4, size=(2700, 8))) % 32
    dense2[2560:2563, :] = 200
    ok &= run("every slot local, 21,576 routes", dense2)
print("RESULT:", "OK" if ok else "NOT FINITE")
