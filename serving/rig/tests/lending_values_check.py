"""Per-row values of per-pass expert lending with DISTINCT weights on every rank (rig-only, single GPU).

    cd /tmp && PYTHONPATH=/work/serving/snap-S1/python python /work/serving/rig/tests/lending_values_check.py
One GPU stands in for each of R ranks in turn. Rank r's table is the 32 dummy experts rolled by 5 r + 1 slots (and
its scales with them), so a borrowed expert computed with the wrong table, slot or scale shows as a wrong value.
For random routing over R x 32 experts (and for recorded routing at 8 ranks) the tree's own `plan_loans` +
`run_experts` run with every loan allowed (smallest loan 1 route, no borrower charge), and the sum over ranks of
the partial sums is compared row by row with the sum without lending: rows may differ by bf16 rounding of the
partial sums only.
"""
import argparse
import sys
import types

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, H = 32, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--passes", type=int, default=6)
    ap.add_argument("--routes", default="", help="recorded routing (.npy, 8 ranks) instead of random routing")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-plan", action="store_true", help="the tree's plan constants (default: every loan allowed)")
    ap.add_argument("--break-scale", action="store_true",
                    help="negative control: borrowers look the scales up one expert off; the result must be WRONG VALUES")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.srt.layers.muse_spark import muse_spark_expert_lending as lending
    from sglang.test import test_marlin_utils as TMU

    R, T = args.ranks, args.tokens
    G = R * L
    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, 256, H, H, dtype, args.seed)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
        w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
    s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    torch.cuda.empty_cache()
    # distinct tables per rank
    shift = [5 * r + 1 for r in range(R)]
    t13 = [w13p.roll(shift[r], 0).contiguous() for r in range(R)]
    t2 = [w2p.roll(shift[r], 0).contiguous() for r in range(R)]
    # Per-expert factors down to 1 / 256 put SiLU in its nonlinear range for some experts: there the post-expert
    # norm does not cancel a global scale, so a wrong scale lookup changes the output (--break-scale shows it).
    spread = torch.tensor([1.0, 1 / 4, 1 / 16, 1 / 64, 1 / 256], device=s13.device)
    c13 = [(s13.roll(shift[r], 0) * spread[(torch.arange(L, device=s13.device) + r) % 5]).contiguous() for r in range(R)]
    c2 = [s2.roll(shift[r], 0).contiguous() for r in range(R)]
    if not args.keep_plan:
        lending._MIN_MOVED_ROUTES = 1
        lending._BORROWED_CALL_ROUTES = 0
    state = {"rank": 0}
    lending.get_parallel = lambda: types.SimpleNamespace(
        tp_group=types.SimpleNamespace(rank_in_group=state["rank"], world_size=R))

    def experts_of(rank):
        return types.SimpleNamespace(
            experts_w13=t13[rank], experts_w2=t2[rank], experts_w13_scale=c13[rank], experts_w2_scale=c2[rank],
            local_expert_offset=L * rank, experts_w13_scale_all=torch.cat(c13).roll(int(args.break_scale), 0),
            experts_w2_scale_all=torch.cat(c2),
            experts_w13_peers=t13, experts_w2_peers=t2)

    rng = np.random.default_rng(args.seed)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    routes = np.load(args.routes, mmap_mode="r") if args.routes else None
    worst = 0.0
    with torch.inference_mode():
        for pi in range(args.passes):
            if routes is None:
                # 8 distinct experts per row, skewed so that loans are large
                skew = torch.rand(G, generator=g) ** 3 + 0.02
                ids_cpu = torch.multinomial(skew.expand(T, G), 8, replacement=False, generator=g)
            else:
                s = int(rng.integers(0, routes.shape[0] - T))
                li = int(rng.integers(1, 61))
                ids_cpu = torch.from_numpy(np.asarray(routes[s : s + T, li, :]).astype(np.int64))
            ids = ids_cpu.to(device="cuda", dtype=torch.int32).contiguous()
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            win = ids_cpu.numpy()
            counts = np.bincount(win.reshape(-1) * 8 + np.repeat(np.arange(T) % 8, 8), minlength=G * 8).reshape(G, 8)
            loans = lending.plan_loans(counts, num_ranks=R)
            sum_base = torch.zeros((T, H), dtype=torch.float64, device="cuda")
            sum_lend = torch.zeros_like(sum_base)
            for rank in range(R):
                state["rank"] = rank
                ex = experts_of(rank)
                sum_base += E.muse_spark_nvfp4_experts(
                    hidden_states=x, topk_ids=ids, topk_weights=w, w13=t13[rank], w2=t2[rank], w13_scale=c13[rank],
                    w2_scale=c2[rank], post_norm_weight=postw, local_start=L * rank).double()
                sum_lend += lending.run_experts(
                    experts=ex, hidden_states=x, topk_scores=w, topk_ids=ids, post_norm_weight=postw, loans=loans).double()
            per_row = (sum_lend - sum_base).norm(dim=-1) / sum_base.norm(dim=-1).clamp(min=1e-30)
            bad = (per_row > 0.02).nonzero().flatten()
            worst = max(worst, float(per_row.max()))
            moved = [int(((ids_cpu == l.expert).any(1) & (torch.arange(T) % 8 < l.split)).sum()) for l in loans]
            assert moved == [l.routes for l in loans], (moved, [l.routes for l in loans])
            print(f"pass {pi}: loans {[(l.expert, l.donor, l.borrower, l.split) for l in loans]} rows moved {moved} | "
                  f"per-row error median {float(per_row.median()):.1e} max {float(per_row.max()):.1e} | rows > 0.02: {bad.numel()}"
                  + (f" (first {bad[:12].tolist()}, last {bad[-4:].tolist()})" if bad.numel() else ""), flush=True)
            if bad.numel():
                for l in loans:
                    rows_l = ((ids_cpu == l.expert).any(1) & (torch.arange(T) % 8 < l.split)).nonzero().flatten()
                    hit = np.intersect1d(rows_l.numpy(), bad.cpu().numpy()).size
                    print(f"    loan expert {l.expert} {l.donor} -> {l.borrower} split {l.split}: {hit} of {rows_l.numel()} moved rows bad")
    print(f"RESULT: worst per-row error {worst:.1e} ({'rounding only' if worst < 0.02 else 'WRONG VALUES'})")


if __name__ == "__main__":
    main()
