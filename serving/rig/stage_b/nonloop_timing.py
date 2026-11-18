"""Fixed cost of the NVFP4 expert kernel without ncu: one op call per case, 20 timed reps, median.

Run inside okc-serve under the shared GPU lock (the caller's flock; this script does not lock):
    cd /tmp && PYTHONPATH=/work/serving/wt-next/python python /work/serving/rig/stage_b/nonloop_timing.py
Setup copied from rig/bench/experts_launch_model.py (ids >= 32 are non-local). Per case: the moe_kernel device time
per launch (CUPTI, torch.profiler), the other kernels of the op (token grouping), and the op's wall time.
"""

import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096
NONLOCAL = 200
REPS = 20


def main():
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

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

    def op(h, ids, w):
        return E.muse_spark_nvfp4_experts(hidden_states=h, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                          w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

    def case(T, fill):
        ids = np.full((T, 8), NONLOCAL, dtype=np.int64)
        fill(ids)
        return ids

    def one_route(ids):
        ids[0, 0] = 0

    def full_pass(ids):  # 64 routes of expert 0: one full 64-token pass
        ids[:64, 0] = 0

    def spread32(ids):  # every token one route, 32 experts x 32 tokens (one N32 pass each)
        ids[:, 0] = np.arange(ids.shape[0]) % 32

    def eight_local(ids):  # every token 8 local routes, 32 experts x 256 routes (4 full passes each)
        t = np.arange(ids.shape[0])[:, None]
        ids[:, :] = (t + 4 * np.arange(8)[None, :]) % 32

    cases = [
        ("T=1024, no local route", case(1024, lambda ids: None)),
        ("T=1024, 1 local route", case(1024, one_route)),
        ("T=1024, 64 routes of expert 0 (1 full pass)", case(1024, full_pass)),
        ("T=1024, 1 route each over 32 experts (32 N32 passes)", case(1024, spread32)),
        ("T=64, no local route", case(64, lambda ids: None)),
        ("T=64, 64 routes of expert 0 (1 full pass)", case(64, full_pass)),
        ("T=256, no local route", case(256, lambda ids: None)),
        ("T=2048, no local route (2 launches)", case(2048, lambda ids: None)),
        ("T=1024, 8 local routes each (128 full passes)", case(1024, eight_local)),
    ]
    if len(sys.argv) > 1 and sys.argv[1] == "real":
        # one 16,384-token prefill window as experts_prefill.py picks it (seed 0, busiest rank), and the same size
        # with no local route at all
        routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
        rng = np.random.default_rng(0)
        T = 16384
        s0 = int(rng.integers(0, routes.shape[0] - T))
        li = int(rng.integers(1, 61))
        win = np.asarray(routes[s0 : s0 + T, li, :]).astype(np.int64)
        counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
        rk = int(np.argmax(counts))
        g = (win - 32 * rk) % 256
        print(f"real window: start {s0}, layer {li}, rank {rk}, local routes {counts[rk]}")
        cases = [("T=16384, real routing (busiest rank)", g), ("T=16384, no local route", np.full((T, 8), NONLOCAL))]
    from torch.profiler import ProfilerActivity, profile

    print("case | moe_kernel us per launch: median [min-max] | launches | other kernels us per call | op wall us (median)")
    with torch.inference_mode():
        for name, ids in cases:
            T = ids.shape[0]
            ids_t = torch.from_numpy(ids).to("cuda", torch.int32).contiguous()
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            for _ in range(3):
                op(x, ids_t, w)
            torch.cuda.synchronize()
            walls = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                op(x, ids_t, w)
                torch.cuda.synchronize()
                walls.append((time.perf_counter() - t0) * 1e6)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(REPS):
                    op(x, ids_t, w)
                torch.cuda.synchronize()
            kern, other = [], 0.0
            for ev in prof.events():
                if ev.device_type == torch.autograd.DeviceType.CUDA:
                    d = ev.time_range.elapsed_us()
                    if "moe_kernel" in ev.name:
                        kern.append(d)
                    else:
                        other += d
            nl = len(kern) // REPS
            if nl > 1:  # per launch index (kernels of one call are in launch order)
                per = [sorted(kern[i::nl])[REPS // 2] for i in range(nl)]
                print(f"   per-launch median us: {' '.join(f'{v:.0f}' for v in per)}; sum {sum(per):.0f}")
            kern.sort()
            print(f"{name:55s} | {kern[len(kern) // 2]:7.1f} [{kern[0]:.1f}-{kern[-1]:.1f}] | {nl} | "
                  f"{other / REPS:6.1f} | {sorted(walls)[REPS // 2]:7.1f}", flush=True)


if __name__ == "__main__":
    main()
