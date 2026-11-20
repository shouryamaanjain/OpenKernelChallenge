"""Where the replica code's cost with an EMPTY table comes from (rig-only, single GPU; needs the kernel copy rig/bench/csrc/nvfp4_experts.rep_probe.cuh in place of the tree.s file: its REP_PROBE
switch): the same tree built with -DREP_PROBE=0 (as shipped), 1 (no table loads), 2 (no bank-row loads), 4 (no
replica code: the old path), interleaved in one process.

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/replica_offpath_probe.py [--requests 1,4,16,32]
Recorded decode routing, each rank in turn, the op captured --calls times per graph, best of --reps; mean and
slowest rank per build.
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
ap.add_argument("--requests", default="1,4,16,32")
ap.add_argument("--probes", default="0,4,1,2")
ap.add_argument("--windows", type=int, default=16)
ap.add_argument("--calls", type=int, default=16)
ap.add_argument("--reps", type=int, default=7)
args = ap.parse_args()
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

probe = [0]
_variant = E._variant


def variant_with_probe(num_tokens):
    name, flags = _variant(num_tokens)
    return name, flags + (f"-DREP_PROBE={probe[0]}",)


E._variant = variant_with_probe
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
dec = np.load("/work/serving/rig/real/analysis/routes_night1.npy", mmap_mode="r")
rng = np.random.default_rng(0)
probes = [int(v) for v in args.probes.split(",")]
with torch.inference_mode():
    for nreq in (int(t) for t in args.requests.split(",")):
        T = nreq * 8
        x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
        w = torch.rand((T, 8), device="cuda") + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        ids = (torch.arange(8, dtype=torch.int32, device="cuda")[None, :] + 40).repeat(T, 1).contiguous()
        graphs = {}
        for pr in probes:
            probe[0] = pr

            def call():
                return E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                                  w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

            call()
            torch.cuda.synchronize()
            graphs[pr] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[pr]):
                for _ in range(args.calls):
                    call()
        res = {pr: ([], []) for pr in probes}
        for _ in range(args.windows):
            starts = rng.integers(0, dec.shape[0] - 8, size=nreq)
            li = int(rng.integers(1, 61))
            rows = (starts[:, None] + np.arange(8)[None, :]).reshape(-1)
            win = np.asarray(dec[np.sort(rows), li, :]).astype(np.int64)
            per = {pr: [] for pr in probes}
            for rk in range(R):
                ids.copy_(torch.from_numpy((win - L * rk) % G).to(device="cuda", dtype=torch.int32))
                best = {pr: 1e9 for pr in probes}
                for rep in range(args.reps + 1):
                    for pr in probes:
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        graphs[pr].replay()
                        torch.cuda.synchronize()
                        if rep:
                            best[pr] = min(best[pr], (time.perf_counter() - t0) / args.calls * 1e6)
                for pr in probes:
                    per[pr].append(best[pr])
            for pr in probes:
                res[pr][0].append(max(per[pr]))
                res[pr][1].append(float(np.mean(per[pr])))
        base = np.mean(res[4][1]) if 4 in res else np.mean(res[probes[0]][1])
        print(f"B={nreq:2d}: " + " | ".join(
            f"probe {pr}: mean rank {np.mean(res[pr][1]):.2f} us ({np.mean(res[pr][1]) - base:+.2f}), slowest {np.mean(res[pr][0]):.2f}"
            for pr in probes), flush=True)
