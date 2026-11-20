"""Per-pass expert lending on recorded routing, one GPU standing in for each rank in turn (rig-only).

    cd /tmp && PYTHONPATH=/work/serving/wt-g/python python /work/serving/rig/bench/lending_bench.py [--windows 6]
For windows of --tokens prompt tokens (one layer) the script runs, for every rank of an 8-rank node, what that rank's
expert stage would run: without lending (its 32 experts over all rows) and with lending (the tree's own
`plan_loans` + `run_experts`: routes lent away masked out, the borrowed expert's routes in a second kernel call).
The borrower's pull of the lent expert reads the same GPU's table (trees with the CUDA IPC pull, wt-g on), so the
copy is in the times at local memory speed, on its side stream (--serial-pull: on the main stream, before the
rank's own experts). A layer waits for its slowest rank, so the figure of merit is the max over ranks.
Also checks that the sum over ranks of the partial sums is unchanged up to bf16 rounding.
All ranks share one table of 32 dummy experts (rank r's expert k is table slot k): timing and arithmetic do not
depend on which weights a slot holds.
"""

import argparse
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="/work/serving/rig/real/analysis/routes_prompt_night1.npy")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detail", type=int, default=0, help="print every rank's routes and times for the first N windows")
    ap.add_argument("--serial-pull", action="store_true", help="copy the borrowed expert on the main stream")
    ap.add_argument("--charge", type=int, help="override the plan's _BORROWED_CALL_ROUTES")
    ap.add_argument("--max-loans", type=int, help="override the plan's _MAX_LOANS")
    ap.add_argument("--min-moved", type=int, help="override the plan's _MIN_MOVED_ROUTES")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.srt.layers.muse_spark import muse_spark_expert_lending as lending
    from sglang.test import test_marlin_utils as TMU

    for name, value in (("_BORROWED_CALL_ROUTES", args.charge), ("_MAX_LOANS", args.max_loans), ("_MIN_MOVED_ROUTES", args.min_moved)):
        if value is not None:
            setattr(lending, name, value)
    print(f"plan: loans <= {lending._MAX_LOANS}, per donor <= {lending._MAX_LENT_PER_RANK}, min moved {lending._MIN_MOVED_ROUTES}, "
          f"borrower charge {lending._BORROWED_CALL_ROUTES}", flush=True)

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
    del raw, layer
    torch.cuda.empty_cache()

    state = {"rank": 0}
    lending.get_parallel = lambda: types.SimpleNamespace(
        tp_group=types.SimpleNamespace(rank_in_group=state["rank"], world_size=R, device_group=None))

    def experts_of(rank):
        return types.SimpleNamespace(
            experts_w13=w13p, experts_w2=w2p, experts_w13_scale=s13, experts_w2_scale=s2,
            local_expert_offset=L * rank, experts_w13_scale_all=s13.repeat(R), experts_w2_scale_all=s2.repeat(R),
            experts_w13_peers=[w13p] * R, experts_w2_peers=[w2p] * R)

    if args.serial_pull:
        lending.scratch_for(experts_of(0)).pull = torch.cuda.current_stream()

    host = {"base": [], "lend": []}

    def timed(fn, kind):
        out = fn()
        torch.cuda.synchronize()
        best = issue = 1e9
        for _ in range(args.reps):
            t0 = time.perf_counter()
            out = fn()
            # host time to issue the stage (the GPU work is still running)
            issue = min(issue, time.perf_counter() - t0)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        host[kind].append(issue)
        return best, out

    routes = np.load(args.routes, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    T = args.tokens
    tot_base = tot_lend = 0.0
    with torch.inference_mode():
        for wi in range(args.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = torch.from_numpy(win).to(device="cuda", dtype=torch.int32).contiguous()
            # routes per (expert, row % 8), as the tree's count kernel gives them
            counts = np.bincount(win.reshape(-1) * 8 + np.repeat(np.arange(T) % 8, 8), minlength=G * 8).reshape(G, 8)
            t0 = time.perf_counter()
            loans = lending.plan_loans(counts, num_ranks=R)
            t_plan = time.perf_counter() - t0
            load = counts.reshape(R, L, 8).sum((1, 2))
            base_t, lend_t = [], []
            sum_base = torch.zeros((T, H), dtype=torch.float64, device="cuda")
            sum_lend = torch.zeros_like(sum_base)
            for rank in range(R):
                state["rank"] = rank
                ex = experts_of(rank)
                tb, ob = timed(lambda: E.muse_spark_nvfp4_experts(
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2,
                    post_norm_weight=postw, local_start=L * rank), "base")
                tl, ol = timed(lambda: lending.run_experts(
                    experts=ex, hidden_states=x, topk_scores=w, topk_ids=ids, post_norm_weight=postw, loans=loans), "lend")
                base_t.append(tb)
                lend_t.append(tl)
                sum_base += ob.double()
                sum_lend += ol.double()
            rel = float((sum_lend - sum_base).norm() / sum_base.norm())
            moved = {loan.donor: 0 for loan in loans}
            new_load = load.astype(np.int64).copy()
            for loan in loans:
                new_load[loan.donor] -= loan.routes
                new_load[loan.borrower] += loan.routes
            tot_base += max(base_t)
            tot_lend += max(lend_t)
            if wi < args.detail:
                for rank in range(R):
                    role = "".join(
                        ("D" if loan.donor == rank else "") + ("B" if loan.borrower == rank else "") for loan in loans) or "-"
                    print(f"    rank {rank} {role:3s} routes {load[rank]:6d} -> {new_load[rank]:6d} | {base_t[rank] * 1e3:.3f} -> "
                          f"{lend_t[rank] * 1e3:.3f} ms | ns per route {base_t[rank] / max(load[rank], 1) * 1e9:.0f} -> "
                          f"{lend_t[rank] / max(new_load[rank], 1) * 1e9:.0f}")
            print(f"{wi} layer {li:2d}: loans {[(l.expert, l.donor, l.borrower, l.split) for l in loans]} plan {t_plan * 1e6:.0f} us | "
                  f"busiest / mean routes {load.max() / load.mean():.3f} -> {new_load.max() / new_load.mean():.3f} | "
                  f"slowest rank {max(base_t) * 1e3:.3f} -> {max(lend_t) * 1e3:.3f} ms (x{max(lend_t) / max(base_t):.3f}) | "
                  f"mean rank {np.mean(base_t) * 1e3:.3f} -> {np.mean(lend_t) * 1e3:.3f} ms | sum over ranks rel diff {rel:.1e}", flush=True)
    print(f"host time to issue a rank's stage (mean over ranks and windows): {np.mean(host['base']) * 1e6:.0f} us without lending, "
          f"{np.mean(host['lend']) * 1e6:.0f} us with (plan not included)")
    print(f"total of the slowest ranks: {tot_base * 1e3:.2f} -> {tot_lend * 1e3:.2f} ms (x{tot_lend / tot_base:.3f}); "
          f"the borrower's copy is a local one, {'on the main stream' if args.serial_pull else 'on its side stream'}")


if __name__ == "__main__":
    main()
