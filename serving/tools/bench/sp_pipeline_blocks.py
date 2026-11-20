"""GEMM-side cost of the pipelined SP attention collectives in the block-cyclic layout (rig-only, single GPU).

    cd /tmp && python /work/serving/rig/bench/sp_pipeline_blocks.py
Sub-blocks are contiguous token ranges, so the split only adds the per-call cost of P GEMMs and, for qkv, the copy
of each result into its output range (linear.quant_method.apply returns a new tensor). Shapes of one TP8 rank.
"""
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
dev = torch.device("cuda", 0)
M = 16384


def timed(fn, reps=40):
    fn()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


with torch.inference_mode():
    wq = torch.randn(2304, 8192, device=dev, dtype=torch.bfloat16)
    wo = torch.randn(8192, 1024, device=dev, dtype=torch.bfloat16)
    gathered = torch.randn(M, 8192, device=dev, dtype=torch.bfloat16)
    xo = torch.randn(M, 1024, device=dev, dtype=torch.bfloat16)
    ref_q, ref_o = F.linear(gathered, wq), F.linear(xo, wo)
    print(f"unsplit: qkv GEMM {timed(lambda: F.linear(gathered, wq)):.3f} ms, o_proj GEMM {timed(lambda: F.linear(xo, wo)):.3f} ms")
    for parts in (2, 4):
        block = M // parts
        out_q = torch.empty_like(ref_q)
        partials = [None] * parts

        def qkv_copy():
            for p in range(parts):
                span = slice(p * block, (p + 1) * block)
                out_q[span] = F.linear(gathered[span], wq)

        def qkv_mm_out():
            for p in range(parts):
                span = slice(p * block, (p + 1) * block)
                torch.mm(gathered[span], wq.t(), out=out_q[span])

        def o_proj():
            for p in range(parts):
                partials[p] = F.linear(xo[p * block : (p + 1) * block], wo)

        t_c = timed(qkv_copy)
        same_c = bool(torch.equal(out_q, ref_q))
        out_q.zero_()
        t_m = timed(qkv_mm_out)
        same_m = bool(torch.equal(out_q, ref_q))
        t_o = timed(o_proj)
        same_o = bool(torch.equal(torch.cat(partials), ref_o))
        print(f"parts {parts}: qkv apply + copy {t_c:.3f} ms ({same_c}) | qkv mm(out=) {t_m:.3f} ms ({same_m}) | o_proj {t_o:.3f} ms ({same_o})")
