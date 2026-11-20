"""Time the Muse Spark router logits (FP32 [experts, hidden] weight) at small token counts.

Run inside the okc-serve container:  python /work/serving/rig/bench/router_bench.py
Compares, under CUDA graphs with a cold L2: F.linear on FP32 (what the model runs on Hopper for
2-8 tokens; TF32 is enabled like the server does for Muse), the in-tree skinny FP32 JIT kernel
`muse_spark_router_gemm.router_gemm` (T <= 8, needs a [hidden, experts] weight), and the
BF16 hi+lo split the model uses above 8 tokens.
"""

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402


def main():
    B.hold_gpu_lock()
    from sglang.kernels.ops.gemm.muse_spark_router_gemm import (
        router_gemm,
        router_gemm_supported,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(0)
    E, H = 256, 8192
    w = torch.randn((E, H), device="cuda", dtype=torch.float32) / 90
    wt = w.t().contiguous()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    hi_t, lo_t = hi.t().contiguous(), lo.t().contiguous()
    with torch.inference_mode():
        fixed = B.fixed_cost(200)
        for tokens in (1, 2, 4, 8, 16, 32, 128, 256):
            x = torch.randn((tokens, H), device="cuda", dtype=torch.float32)
            xb = x.to(torch.bfloat16)
            fns = {"F.linear fp32(tf32)": lambda: F.linear(x, w)}
            if router_gemm_supported(x, wt):
                fns["jit router_gemm fp32"] = lambda: router_gemm(x, wt)

            def split2():
                acc = torch.mm(xb, hi_t, out_dtype=torch.float32)
                acc += torch.mm(xb, lo_t, out_dtype=torch.float32)
                return acc

            fns["bf16 hi+lo split"] = split2
            graphs, outs = [], []
            for fn in fns.values():
                g, out = B.capture(fn)
                graphs.append(g)
                outs.append(out)
            t = B.time_graphs(graphs, 200, fixed)
            ref = (x.double() @ w.double().t())
            cells = "  ".join(
                f"{n} {v:6.1f} us (max err {float((o.double() - ref).abs().max()):.2e})"
                for n, v, o in zip(fns, t, outs)
            )
            print(f"T={tokens:4d} | {cells}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
