"""Step 1 of a route-major prefill path: time a build of the expert kernel with ONE routing slot per row and
8,192 rows per launch (-DTOPK_N=1 -DMAXM_N=8192; shared memory and scratch are sized by routes, so unchanged)
on one row per local route, sorted by expert.

Run inside okc-serve:
    cd /tmp && PYTHONPATH=/work/serving/wt-b/python python /work/serving/rig/bench/experts_route_major.py \
        --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy [--busiest] [--windows 6]
Per window of --tokens prompt tokens (one layer, one rank):
  base         the layer's call today: all tokens, grouped by the op, launches of 1024 tokens (8 slots per row)
  virt-major   the emulation of experts_expert_major.py: one 8-slot row per local route, sorted by expert
  route-major  the one-slot build on the same rows (sorted by expert), launches of 8,192 routes
  route-token  the one-slot build on rows in token order (what the sort itself is worth)
The row gather is excluded from every virtual arrangement; the per-route combine is included. Also checks that
the one-slot build's rows are bit-identical to the 8-slot emulation's (same route, same arithmetic).
"""

import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096
NONLOCAL = 200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows", type=int, default=8192, help="rows per launch of the one-slot build")
    ap.add_argument("--busiest", action="store_true")
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.ops.activation.activation import get_activation_cuda_cflags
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
    del raw, layer
    torch.cuda.empty_cache()
    scratch = E.muse_spark_nvfp4_experts_scratch(torch.device("cuda", 0))
    one_slot = load_jit(
        "muse_spark_nvfp4_experts", f"route1x{args.rows}", cuda_files=["muse_spark/nvfp4_experts.cuh"],
        extra_cuda_cflags=[*get_activation_cuda_cflags(), f"-DMAXM_N={args.rows}", "-DTOPK_N=1"],
        cuda_wrappers=[("forward", "muse_spark_nvfp4_experts_forward")])

    def op(h, ids, w):
        return E.muse_spark_nvfp4_experts(hidden_states=h, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                          w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

    def op1(h, ids, w):
        out = torch.empty_like(h)
        one_slot.forward(h, ids, w, w13p, w2p, s13, s2, postw, scratch.inter, scratch.zbuf, scratch.token_tiles,
                         scratch.inter_tiles, scratch.prev_routes, scratch.ctrl, out, 0, scratch.num_blocks)
        return out

    def no_group(topk_ids, local_start):
        return torch.arange(topk_ids.shape[0], device=topk_ids.device)

    stock_group = E._group_tokens_by_local_experts

    def timed(fn, h, ids, w, grouped=True):
        E._group_tokens_by_local_experts = stock_group if grouped else no_group
        out = fn(h, ids, w)
        torch.cuda.synchronize()
        best = 1e9
        for _ in range(args.reps):
            t0 = time.perf_counter()
            fn(h, ids, w)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
        E._group_tokens_by_local_experts = stock_group
        return best, out

    routes = np.load(args.routes, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    T = args.tokens
    names = ["base", "virt-major", "route-major", "route-token", "route-group"]
    tot = {n: 0.0 for n in names}
    tot_routes = 0
    same_all = True
    with torch.inference_mode():
        print("window layer rank | local routes | " + " | ".join(f"{n} ms (ns/route)" for n in names) + " | rows identical")
        for wi in range(args.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
            rk = int(np.argmax(counts)) if args.busiest else int(rng.integers(8))
            g = (win - 32 * rk) % 256
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32).contiguous()
            nloc = counts[rk]
            tot_routes += nloc
            w_np = w.cpu().numpy()
            tok, slot = np.nonzero(g < L)
            experts = g[tok, slot]
            res = {"base": timed(op, x, ids, w)[0]}
            outs = {}
            # tokens in the op's grouping order (tokens that share local experts adjacent), slots in order
            grp = stock_group(ids, 0).cpu().numpy()
            pos = np.empty(T, dtype=np.int64)
            pos[grp] = np.arange(T)
            for name, order in (("major", np.argsort(experts, kind="stable")), ("token", np.arange(len(tok))),
                                ("group", np.argsort(pos[tok], kind="stable"))):
                t_o, s_o = tok[order], slot[order]
                xv = x.index_select(0, torch.from_numpy(t_o).cuda()).contiguous()
                ids1 = torch.from_numpy(g[t_o, s_o][:, None]).to("cuda", torch.int32).contiguous()
                w1 = torch.from_numpy(w_np[t_o, s_o][:, None]).cuda().contiguous()
                res[f"route-{name}"], outs[name] = timed(op1, xv, ids1, w1)
                if name == "major":
                    ids8 = torch.full((len(t_o), 8), NONLOCAL, dtype=torch.int32, device="cuda")
                    ids8[:, 0] = ids1[:, 0]
                    w8 = torch.zeros((len(t_o), 8), dtype=torch.float32, device="cuda")
                    w8[:, 0] = w1[:, 0]
                    res["virt-major"], ref = timed(op, xv, ids8.contiguous(), w8.contiguous(), grouped=False)
                    same = bool(torch.equal(ref, outs["major"]))
                    same_all &= same
                    if not same:
                        bad = (ref != outs["major"]).any(dim=1).nonzero().flatten().cpu().numpy()
                        e_sorted = experts[order]
                        rel = float((ref.float() - outs["major"].float()).norm() / ref.float().norm())
                        print(f"   {len(bad)} rows differ (rel L2 of all rows {rel:.2e}); expert, routes of it in "
                              f"its 1024-row launch, in its {args.rows}-row launch:")
                        seen = set()
                        for r in bad:
                            e = int(e_sorted[r])
                            n8 = int((e_sorted[r // 1024 * 1024 : r // 1024 * 1024 + 1024] == e).sum())
                            n1 = int((e_sorted[r // args.rows * args.rows : (r // args.rows + 1) * args.rows] == e).sum())
                            if (e, n8, n1) not in seen:
                                seen.add((e, n8, n1))
                                print(f"     expert {e}: {n8} / {n1}")
            for n in names:
                tot[n] += res[n]
            print(f"{wi:5d} {li:5d} {rk:4d} | {nloc:6d} | " +
                  " | ".join(f"{res[n] * 1e3:7.3f} ({res[n] / nloc * 1e9:5.1f})" for n in names) + f" | {same}")
            sys.stdout.flush()
    print("total: " + "  ".join(f"{n} {tot[n] * 1e3:.2f} ms ({tot[n] / tot_routes * 1e9:.1f} ns/route, "
                                f"x{tot[n] / tot['base']:.3f})" for n in names))
    print("RESULT rows identical:", same_all)


if __name__ == "__main__":
    main()
