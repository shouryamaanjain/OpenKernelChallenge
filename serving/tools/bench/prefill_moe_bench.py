"""How far is the stock Marlin NVFP4 MoE from a dense BF16 GEMM at prefill-sized token counts?

Run inside the okc-serve container:
    python /work/serving/rig/bench/prefill_moe_bench.py [--tokens 2048,4096,8192,16384] [--tree-note stock]
One EP8 rank's shapes (32 local experts of 256, 4096 wide). Times, as CUDA graphs with a cold L2:
  marlin   the real `_forward_marlin` (pre-norm, align, two Marlin GEMMs, SiLU, finalize);
  gemms    only the two Marlin GEMMs + SiLU (stage graphs from moe_bench);
  dense    the same routed GEMMs on dequantized BF16 weights with cuBLAS, expert by expert
           (index rows of one expert, x @ W13^T, SiLU*up, @ W2^T) - the compute a large-M kernel
           would need, without the cost of dequantizing the weights;
  dequant  a stand-in for dequantizing one rank's 32 experts each call: writing 32 x 100 MB.
Routing: uniform, or recorded prompt routing with --routes (windows inside 4096-row slabs, tiled).
"""

import argparse
import sys

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="2048,4096,8192,16384")
    ap.add_argument("--routes", default="")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    B.hold_gpu_lock()
    import sglang

    print("sglang from", sglang.__file__)
    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, args.seed, keep_refs=True)
    w13 = torch.stack(layer._ref_w13)  # [32, 8192, 4096] bf16
    w2 = torch.stack(layer._ref_w2)    # [32, 4096, 4096] bf16
    del layer._ref_w13, layer._ref_w2
    routes = np.load(args.routes).astype(np.int64) if args.routes else None
    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    scratch = torch.empty((L, 3 * H, H), dtype=dtype, device="cuda")
    with torch.inference_mode():
        fixed = B.fixed_cost(args.reps)
        for tokens in [int(t) for t in args.tokens.split(",")]:
            if routes is None:
                ids = B.make_routes(tokens, 8, G, 0.0, gen)
            else:
                parts, left = [], tokens
                while left > 0:
                    n = min(left, 4096)
                    slab = int(rng.integers(routes.shape[0] // 4096)) * 4096
                    start = slab + int(rng.integers(0, 4096 - n + 1))
                    parts.append(routes[start : start + n, 30, :])
                    left -= n
                ids = torch.from_numpy(np.concatenate(parts, 0)).to(device="cuda", dtype=torch.int32)
            x = torch.randn((tokens, H), device="cuda", dtype=dtype)
            wts = torch.rand((tokens, 8), device="cuda") + 0.1
            h = pre(x)
            local_rows = [(ids == e).any(dim=1).nonzero(as_tuple=True)[0] for e in range(L)]
            counts = [int(r.numel()) for r in local_rows]

            def marlin():
                return layer._forward_marlin(x, wts, ids, post, pre_expert_norm=pre)

            st, stages = B.stage_fns(layer, x, wts, ids, post, pre)
            named = dict(stages)
            # stage graphs need their predecessors' outputs to exist
            named["prenorm"](); named["align"](); named["gemm1"](); named["silu"](); named["gemm2"]()

            def gemms():
                named["gemm1"]()
                named["silu"]()
                return named["gemm2"]()

            def dense():
                out = []
                for e in range(L):
                    rows = local_rows[e]
                    if rows.numel() == 0:
                        continue
                    xe = h.index_select(0, rows)
                    gu = torch.matmul(xe, w13[e].t())
                    gate, up = gu.chunk(2, dim=-1)
                    out.append(torch.matmul(torch.nn.functional.silu(gate) * up, w2[e].t()))
                return out

            def dequant():
                scratch.copy_(scratch.flip(0))  # read + write ~3.2 GB each
                return scratch

            graphs = [B.capture(f)[0] for f in (marlin, gemms, dense, dequant)]
            t = B.time_graphs(graphs, args.reps, fixed)
            print(
                f"T={tokens:6d} local routes {sum(counts):6d} (max/expert {max(counts)}) | marlin {t[0]:8.0f} us | "
                f"marlin gemms {t[1]:8.0f} | dense cuBLAS {t[2]:8.0f} | dequant stand-in {t[3]:6.0f} | "
                f"dense+dequant vs marlin gemms {(t[2] + t[3]) / t[1] - 1:+.0%}"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
