"""Batch 31: a measured timeline of route-row launches (rig-only; needs research/b31/timeline.diff in the tree).

    cd /tmp && PYTHONPATH=<tree with timeline.diff>/python python /work/serving/research/b31/timeline_run.py \
        --out /tmp/tl.npz [--windows 3] [--reps 6] [--tokens 16384]
    python3 /work/serving/research/b31/timeline_report.py /tmp/tl.npz

Recorded routing (routes_prompt_night1.npy), busiest rank. Window 0 is rig/bench/experts_rows_prof.py's window
(rng seed 0: 22,310 routes, three real launches). Per window and repetition it runs the normal route-row build and the
-DTEST_TIMELINE build, alternately, on the same inputs. Both are timed with CUDA events (the instrumentation's own cost)
and their outputs must be bit-identical. The first repetition is discarded. The timeline buffer follows the route
table (TL_SLOTS int64 per CTA and launch) and is zeroed before every call.
"""
import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

NEXP, TOPK, HD = 32, 8, 4096
TL_SLOTS = 128  # kernel TL_SLOTS
TL_MAGIC = 0x544C31


def launch_routes(g, fill):
    """Per real launch: local routes and W routes (experts with >= 9 routes), as the layout kernels cut the call."""
    loc = g < NEXP
    n = loc.sum(1)
    lid = (np.cumsum(n) - n) // fill
    out = []
    for launch in sorted(set(lid[n > 0].tolist())):
        sel = (lid == launch) & (n > 0)
        c = np.bincount(g[sel][loc[sel]], minlength=NEXP)
        out.append((int(c.sum()), int(c[c >= 9].sum())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--routes", default="/work/serving/rig/real/analysis/routes_prompt_night1.npy")
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=16384)
    a = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *args, **kw):
        p, s, g, ref = orig(n, k, dtype, *args, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    layer, post, pre = B.build_layer(NEXP, 256, HD, HD, torch.bfloat16, 0)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:NEXP]]), w13_scale=torch.stack([r[1] for r in raw[:NEXP]]),
        w2=torch.stack([r[0] for r in raw[NEXP:]]), w2_scale=torch.stack([r[1] for r in raw[NEXP:]]))
    s13 = (torch.stack([r[2] for r in raw[:NEXP]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[NEXP:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    torch.cuda.empty_cache()
    scr = E.muse_spark_nvfp4_experts_scratch(torch.device("cuda", 0))
    G = scr.num_blocks
    normal = E._jit_module(*E._variant(E._MAX_TOKENS_PER_LAUNCH + 1))
    timeline = E.load_jit(
        "muse_spark_nvfp4_experts", "route_rows_timeline", cuda_files=["muse_spark/nvfp4_experts_launch.cuh"],
        extra_cuda_cflags=[*E.get_activation_cuda_cflags(), f"-DMAXM_N={E._MAX_ROWS_PER_LAUNCH}", "-DROW_SLOTS_N=1",
                           "-DTEST_TIMELINE"],
        cuda_wrappers=[("forward", "muse_spark_nvfp4_experts_route_rows_forward")])

    def call(mod, x, ids, w, table):
        out = torch.empty_like(x)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        mod.forward(x, ids, w, table, w13p, w2p, s13, s2, postw, scr.inter, scr.zbuf, scr.token_tiles, scr.inter_tiles,
                    scr.prev_routes, scr.ctrl, out, 0, G)
        e1.record()
        torch.cuda.synchronize()
        return out, e0.elapsed_time(e1)

    routes = np.load(a.routes, mmap_mode="r")
    rng = np.random.default_rng(0)
    T = a.tokens
    res = {"G": G, "tokens": T, "reps_kept": a.reps - 1, "clock_note": "globaltimer ns; sums in clock64 cycles"}
    with torch.inference_mode():
        for wi in range(a.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s:s + T, li, :]).astype(np.int64)
            counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
            rk = int(np.argmax(counts))
            g = (win - 32 * rk) % 256
            x = pre(torch.randn((T, HD), device="cuda", dtype=torch.bfloat16)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32).contiguous()
            ints = E._route_table_ints(T)
            nl = -(-T * TOPK // E._LAUNCH_FILL_ROWS)
            table_n = torch.empty(ints, dtype=torch.int32, device="cuda")
            table_t = torch.empty(ints + 2 + 2 * nl * G * TL_SLOTS, dtype=torch.int32, device="cuda")
            assert table_t.data_ptr() % 8 == 0
            start = ints + (ints & 1)  # the kernel rounds the route table's end up to 8 bytes
            tl = table_t[start:start + 2 * nl * G * TL_SLOTS].view(torch.int64).view(nl, G, TL_SLOTS)
            stamps, t_norm, t_tl, same = [], [], [], True
            for rep in range(a.reps):
                ref, dn = call(normal, x, ids, w, table_n)
                tl.zero_()
                out, dt = call(timeline, x, ids, w, table_t)
                same &= bool(torch.equal(ref, out))
                if rep == 0:
                    continue
                t_norm.append(dn)
                t_tl.append(dt)
                stamps.append(tl.cpu().numpy())
            st = np.stack(stamps)
            real = [int(((st[0, launch, :, 0] == TL_MAGIC) & (st[0, launch, :, 23] == 0)).any()) for launch in range(nl)]
            lr = launch_routes(g, E._LAUNCH_FILL_ROWS)
            print(f"window {wi}: start {s}, layer {li}, rank {rk}, {counts[rk]} local routes; launches {nl} "
                  f"({sum(real)} real: routes / W routes {lr}); normal {np.median(t_norm):.3f} ms, timeline "
                  f"{np.median(t_tl):.3f} ms per call (median of {len(t_tl)}); outputs bit-identical: {same}", flush=True)
            res[f"w{wi}_stamps"] = st
            res[f"w{wi}_meta"] = np.array([s, li, rk, counts[rk]], dtype=np.int64)
            res[f"w{wi}_launch_routes"] = np.array(lr, dtype=np.int64).reshape(-1, 2)
            res[f"w{wi}_ms"] = np.array([t_norm, t_tl], dtype=np.float64)
            res[f"w{wi}_identical"] = np.array(same)
    res["windows"] = a.windows
    np.savez_compressed(a.out, **res)
    print("saved", a.out)


if __name__ == "__main__":
    main()
