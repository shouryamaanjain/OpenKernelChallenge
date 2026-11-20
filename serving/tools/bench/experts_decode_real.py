"""Expert op at decode sizes on recorded decode routing, GPU time only (rig-only).

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/bench/experts_decode_real.py [--tokens 8,32] [--windows 40]
For windows of T consecutive tokens of the recording (one layer) and every rank's slice of the routing: the op is captured
K times back to back in a CUDA graph and replayed, so the time per call has no host launch cost. Prints, per T, the
fit  time = a + b * distinct_local_experts  over all (window, rank) samples, the time of the busiest rank of each
window (what a layer waits for), and a read-bandwidth reference: one expert's packed weights are 28.3 MB.
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096
EXPERT_MB = 28.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="/work/serving/rig/real/analysis/routes_night1.npy")
    ap.add_argument("--tokens", default="8,32")
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--calls", type=int, default=16, help="op calls per captured graph")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--floor-us", type=float, default=9.06,
                    help="streaming time of one expert's weights (measured slope at 8 tokens on the H100)")
    args = ap.parse_args()
    B.hold_gpu_lock()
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
    layer, post, pre = B.build_layer(L, G, H, H, dtype, args.seed)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
        w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
    s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    weight_mb = (w13p.numel() * w13p.element_size() + w2p.numel() * w2p.element_size()) / L / 1e6
    del raw, layer
    torch.cuda.empty_cache()

    # Read-bandwidth reference: a reduction over 4 GB that no cache can hold.
    big = torch.zeros(1 << 30, dtype=torch.int32, device="cuda")
    big.sum()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        big.sum()
    torch.cuda.synchronize()
    bw = 5 * big.numel() * 4 / (time.perf_counter() - t0) / 1e12
    del big
    print(f"packed weights per expert {weight_mb:.1f} MB; torch int32 sum over 4 GB reads {bw:.2f} TB/s "
          f"(one expert at that rate: {weight_mb / bw / 1e6 * 1e6:.1f} us)")

    routes = np.load(args.routes, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    with torch.inference_mode():
        for T in (int(t) for t in args.tokens.split(",")):
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            # A valid routing for the capture: a token's 8 expert ids are distinct (the small builds size
            # their passes for at most one route per token and expert; repeated ids hang them).
            ids = (torch.arange(8, dtype=torch.int32, device="cuda")[None, :] + 40).repeat(T, 1).contiguous()
            ids[:, 0] = torch.arange(T, dtype=torch.int32, device="cuda") % L

            def call():
                return E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                                  w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

            call()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(args.calls):
                    out = call()
            ds, rs, ts, busiest = [], [], [], []
            for wi in range(args.windows):
                s = int(rng.integers(0, routes.shape[0] - T))
                li = int(rng.integers(1, 61))
                win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
                worst = 0.0
                for rk in range(8):
                    g = (win - 32 * rk) % 256
                    local = g[g < L]
                    ids.copy_(torch.from_numpy(g).to(device="cuda", dtype=torch.int32))
                    best = 1e9
                    for rep in range(args.reps + 1):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        graph.replay()
                        torch.cuda.synchronize()
                        if rep:
                            best = min(best, (time.perf_counter() - t0) / args.calls)
                    ds.append(len(np.unique(local)))
                    rs.append(local.size)
                    ts.append(best * 1e6)
                    worst = max(worst, best * 1e6)
                busiest.append(worst)
            ds, rs, ts = np.array(ds, float), np.array(rs, float), np.array(ts)
            A = np.stack([np.ones_like(ds), ds], axis=1)
            (a, b), *_ = np.linalg.lstsq(A, ts, rcond=None)
            resid = ts - A @ np.array([a, b])
            A3 = np.stack([np.ones_like(ds), ds, rs], axis=1)
            (a3, b3, c3), *_ = np.linalg.lstsq(A3, ts, rcond=None)
            print(f"T={T:3d}: {len(ts)} samples, distinct local experts mean {ds.mean():.1f} (max {ds.max():.0f}), routes mean {rs.mean():.1f} | "
                  f"time mean {ts.mean():.1f} us | fit {a:.1f} + {b:.2f} us per distinct expert (rms resid {np.sqrt((resid ** 2).mean()):.1f}); "
                  f"with routes: {a3:.1f} + {b3:.2f} per expert + {c3:.3f} per route | "
                  f"per expert vs the read reference: x{b / (weight_mb / bw):.2f} | busiest rank of a window: mean {np.mean(busiest):.1f} us | "
                  f"time over the streaming floor (distinct x {args.floor_us} us): mean x{np.mean(ts / np.maximum(ds * args.floor_us, 1e-9)):.2f}, "
                  f"ns per route {1e3 * ts.sum() / max(rs.sum(), 1):.0f}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
