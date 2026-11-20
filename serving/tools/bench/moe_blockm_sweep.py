"""Sweep Marlin moe_block_size for the Muse NVFP4 MoE at one EP8 rank's shapes.

Run inside the okc-serve container:
    python /work/serving/rig/bench/moe_blockm_sweep.py [--reps 120] [--skews 0,0.7,1.2]
Prints, per token count and routing skew, the cold-L2 graph-replay time (us) of the whole
`_forward_marlin` for the stock heuristic and for each forced block size.
"""

import argparse
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def stock_choice(tokens, topk, local_experts, candidates):
    for bm in candidates:
        if tokens * topk / local_experts / bm < 0.9:
            break
    return bm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8,16,24,32,48,64,96,128,160,192,224,256")
    ap.add_argument("--blocks", default="8,16,32")
    ap.add_argument("--skews", default="0,0.7,1.2")
    ap.add_argument("--reps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--local-experts", type=int, default=32)
    ap.add_argument("--global-experts", type=int, default=256)
    args = ap.parse_args()
    B.hold_gpu_lock()
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

    stock = M._MARLIN_BLOCK_SIZE_M_CANDIDATES
    blocks = [int(b) for b in args.blocks.split(",")]
    dtype = torch.bfloat16
    L, G = args.local_experts, args.global_experts
    layer, post, pre = B.build_layer(L, G, 4096, 4096, dtype, args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    with B.gpu_lock(), torch.inference_mode():
        fixed = B.fixed_cost(args.reps)
        hdr = "  ".join(f"bm{b:>2d}" for b in blocks)
        print(f"skew    T routes distinct maxper | stock(bm)      | {hdr}")
        for skew in [float(s) for s in args.skews.split(",")]:
            for tokens in [int(t) for t in args.tokens.split(",")]:
                x = torch.randn((tokens, 4096), device="cuda", dtype=dtype) / 20
                ids = B.make_routes(tokens, 8, G, skew, gen)
                weights = torch.rand((tokens, 8), device="cuda") + 0.1
                local = ids[ids < L].long()
                per = torch.bincount(local.cpu(), minlength=L)

                def full():
                    return layer._forward_marlin(x, weights, ids, post, pre_expert_norm=pre)

                graphs = []
                for cand in [stock] + [(b,) for b in blocks]:
                    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = cand
                    g, _ = B.capture(full)
                    graphs.append(g)
                M._MARLIN_BLOCK_SIZE_M_CANDIDATES = stock
                t = B.time_graphs(graphs, args.reps, fixed)
                sb = stock_choice(tokens, 8, L, stock)
                cells = "  ".join(f"{v:5.0f}" for v in t[1:])
                print(
                    f"{skew:4.1f} {tokens:4d} {int(local.numel()):6d} {int((per > 0).sum()):8d} "
                    f"{int(per.max()):6d} | {t[0]:6.0f} (bm{sb:2d}) | {cells}"
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
