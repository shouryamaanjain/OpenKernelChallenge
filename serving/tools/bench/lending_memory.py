"""Allocator memory a rank's expert stage takes with and without lending (rig-only, single GPU).

    cd /tmp && PYTHONPATH=/work/serving/snap-S2/python python /work/serving/rig/bench/lending_memory.py
Runs the stage of every rank of an 8-rank node over windows of recorded routing (16,384 rows, different layers, so
the borrowed row counts vary as they do from layer to layer) first without lending, then with it, and prints the
growth of torch's reserved memory and the peak allocated memory in each phase. The lending scratch (0.9 GB) is
allocated before both phases and reported separately.
"""
import sys
import types

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R, T = 32, 256, 4096, 8, 16384
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.srt.layers.muse_spark import muse_spark_expert_lending as lending  # noqa: E402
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
state = {"rank": 0}
lending.get_parallel = lambda: types.SimpleNamespace(tp_group=types.SimpleNamespace(rank_in_group=state["rank"], world_size=R))


def experts_of(rank):
    return types.SimpleNamespace(
        experts_w13=w13p, experts_w2=w2p, experts_w13_scale=s13, experts_w2_scale=s2, local_expert_offset=L * rank,
        experts_w13_scale_all=s13.repeat(R), experts_w2_scale_all=s2.repeat(R), experts_w13_peers=[w13p] * R,
        experts_w2_peers=[w2p] * R)


torch.cuda.empty_cache()
before = torch.cuda.memory_reserved()
lending.scratch_for(experts_of(0))
print(f"lending scratch: {(torch.cuda.memory_reserved() - before) / 2**20:.0f} MiB reserved")
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
windows = []
for _ in range(24):
    s = int(rng.integers(0, routes.shape[0] - T))
    windows.append(np.asarray(routes[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64))
with torch.inference_mode():
    x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
    w = torch.rand((T, 8), device="cuda") + 0.1
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    for phase in ("without lending", "with lending"):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        r0, a0 = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
        for win in windows:
            ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
            counts = np.bincount(win.reshape(-1) * 8 + np.repeat(np.arange(T) % 8, 8), minlength=G * 8).reshape(G, 8)
            loans = lending.plan_loans(counts, num_ranks=R)
            for rank in range(R):
                state["rank"] = rank
                if phase == "without lending":
                    out = E.muse_spark_nvfp4_experts(
                        hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                        post_norm_weight=postw, local_start=L * rank)
                else:
                    out = lending.run_experts(
                        experts=experts_of(rank), hidden_states=x, topk_scores=w, topk_ids=ids, post_norm_weight=postw,
                        loans=loans)
                del out
        torch.cuda.synchronize()
        print(f"{phase}: reserved grew {(torch.cuda.memory_reserved() - r0) / 2**20:.0f} MiB, peak allocated above start "
              f"{(torch.cuda.max_memory_allocated() - a0) / 2**20:.0f} MiB", flush=True)
