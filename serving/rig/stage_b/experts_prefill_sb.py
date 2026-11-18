"""(stage_b copy of rig/bench/experts_prefill.py: the --variants hook concatenates a tuple, fixed here.)
Prefill-sized timing of the JIT NVFP4 expert kernel for one EP8 rank, with real prompt routing.

Run inside okc-serve with the tree under test first on PYTHONPATH:
    cd /tmp && PYTHONPATH=/work/serving/wt-kern/python python /work/serving/rig/bench/experts_prefill.py \
        --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy [--variants base,-DWPL2]
For windows of --tokens consecutive prompt tokens (one layer, one rank per window) it times the op as
the layer calls it (grouping + launches of 1024 tokens) and prints ms per call and ns per local route.
Each entry of --variants after `base` is a list of extra cflags (joined by '+') for the `full` build;
all variants run on the same inputs and their outputs are compared bit for bit with `base`.
"""

import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", default="base")
    ap.add_argument("--busiest", action="store_true", help="per window use the rank with the most local routes")
    ap.add_argument("--groupings", default="", help="extra token orders to time with the stock build: coldest,hottest,none")
    ap.add_argument("--maxm", type=int, default=0, help="tokens per kernel launch for every build of this process (tree default 1024)")
    ap.add_argument("--collapse", type=int, default=0,
                    help="map every local expert id to id %% N (a token keeps one route per expert): N=1 keeps one expert's "
                         "28 MB in L2, so the time left is the kernel without DRAM re-streaming of weights")
    args = ap.parse_args()
    B.hold_gpu_lock()
    import sglang
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

    print("sglang from", sglang.__file__)
    if args.maxm:
        # must precede the first op call: the scratch buffers and the kernel build both take the launch size
        E._MAX_TOKENS_PER_LAUNCH = args.maxm
        E._MAX_PAIRS = args.maxm * E.TOP_K
        E._TILE_SCRATCH_BYTES = (E._MAX_PAIRS + 128 * 160) * 2 * E.HIDDEN_SIZE
        print("tokens per launch:", args.maxm)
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

    variants = []
    for v in args.variants.split(","):
        variants.append((v, [] if v == "base" else v.split("+")))
    stock_variant = E._variant

    def use(extra):
        def variant(num_tokens):
            name, flags = stock_variant(num_tokens)
            if name == "full" and extra:
                return name + "_" + "_".join(f.strip("-").replace("=", "") for f in extra), tuple(flags) + tuple(extra)
            return name, flags

        E._variant = variant

    def op(h, ids, w):
        return E.muse_spark_nvfp4_experts(hidden_states=h, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p,
                                          w13_scale=s13, w2_scale=s2, post_norm_weight=postw, local_start=0)

    stock_group = E._group_tokens_by_local_experts

    def by_count(coldest_first):
        def group(topk_ids, local_start):
            local_ids = topk_ids.to(torch.int64) - local_start
            is_local = (local_ids >= 0) & (local_ids < L)
            slot = torch.where(is_local, local_ids, L).reshape(-1)
            counts = torch.zeros(L + 1, dtype=torch.int64, device=topk_ids.device).scatter_add_(0, slot, torch.ones_like(slot))[:L]
            rank = torch.argsort(torch.argsort(counts, stable=True), stable=True)  # 0 = fewest routes
            bit = (L - 1 - rank) if coldest_first else rank
            bits = torch.where(is_local, torch.ones_like(local_ids) << bit[local_ids.clamp(0, L - 1)], 0)
            return torch.argsort(bits.sum(dim=1), descending=True, stable=True)

        return group

    def no_group(topk_ids, local_start):
        return torch.arange(topk_ids.shape[0], device=topk_ids.device)

    groupers = {"coldest": by_count(True), "hottest": by_count(False), "none": no_group}
    for gname in [g for g in args.groupings.split(",") if g]:
        variants.append(("group:" + gname, None))

    routes = np.load(args.routes, mmap_mode="r")
    rng = np.random.default_rng(args.seed)
    T = args.tokens
    tot = {v: 0.0 for v, _ in variants}
    tot_routes = 0
    with torch.inference_mode():
        print("window layer rank | local routes | " + " | ".join(f"{v} ms (ns/route)" for v, _ in variants) + " | bits equal")
        for wi in range(args.windows):
            s = int(rng.integers(0, routes.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(routes[s : s + T, li, :]).astype(np.int64)
            counts = [int((((win - 32 * rk) % 256) < 32).sum()) for rk in range(8)]
            rk = int(np.argmax(counts)) if args.busiest else int(rng.integers(8))
            g = (win - 32 * rk) % 256
            if args.collapse:
                loc = g < 32
                g = np.where(loc, g % args.collapse, g)
                for col in range(1, g.shape[1]):  # a later route to an expert the token already has becomes non-local
                    dup = loc[:, col] & (g[:, :col] == g[:, col : col + 1]).any(axis=1)
                    g[dup, col] = 200
                    loc[dup, col] = False
                counts[rk] = int(loc.sum())
            ids = torch.from_numpy(g).to(device="cuda", dtype=torch.int32).contiguous()
            x = pre(torch.randn((T, H), device="cuda", dtype=dtype)).contiguous()
            w = torch.rand((T, 8), device="cuda") + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            nloc = counts[rk]
            tot_routes += nloc
            outs, cells = {}, []
            for v, extra in variants:
                if extra is None:
                    use([])
                    E._group_tokens_by_local_experts = groupers[v.split(":")[1]]
                else:
                    use(extra)
                    E._group_tokens_by_local_experts = stock_group
                op(x, ids, w)  # build / warm
                torch.cuda.synchronize()
                best = 1e9
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    o = op(x, ids, w)
                    torch.cuda.synchronize()
                    best = min(best, time.perf_counter() - t0)
                outs[v] = o
                tot[v] += best
                cells.append(f"{best * 1e3:7.3f} ({best * 1e9 / max(nloc, 1):5.1f})")
            eq = all(torch.equal(outs[v], outs[variants[0][0]]) for v, _ in variants)
            print(f"{wi:5d} {li:5d} {rk:4d} | {nloc:6d} | " + " | ".join(cells) + f" | {eq}")
            sys.stdout.flush()
    base = tot[variants[0][0]]
    print("total: " + "  ".join(f"{v} {tot[v] * 1e3:.2f} ms ({tot[v] * 1e9 / tot_routes:.1f} ns/route, x{tot[v] / base:.3f})" for v, _ in variants))
    E._variant = stock_variant
    E._group_tokens_by_local_experts = stock_group


if __name__ == "__main__":
    main()
