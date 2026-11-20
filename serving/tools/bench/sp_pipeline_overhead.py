"""Compute-side cost of the pipelined SP attention collectives on one rank of TP8 (rig-only, single GPU, no NCCL).

    cd /tmp && python /work/serving/rig/bench/sp_pipeline_overhead.py
qkv:    one [16384, 8192] x [8192, 2304] GEMM  vs  P GEMMs of row sub-blocks, each copied into the rank-major output.
o_proj: one [16384, 1024] x [1024, 8192] GEMM  vs  P GEMMs on sub-block rows gathered from the rank-major input.
The collectives themselves are not here: this is what the split adds to the GEMM side.
"""
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
dev = torch.device("cuda", 0)
TP, ROWS = 8, 2048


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


def bounds(parts):
    return [ROWS * b // parts for b in range(parts + 1)]


with torch.inference_mode():
    wq = torch.randn(2304, 8192, device=dev, dtype=torch.bfloat16)
    wo = torch.randn(8192, 1024, device=dev, dtype=torch.bfloat16)
    gathered = torch.randn(TP * ROWS, 8192, device=dev, dtype=torch.bfloat16)
    xo = torch.randn(TP * ROWS, 1024, device=dev, dtype=torch.bfloat16)
    ref_q, ref_o = F.linear(gathered, wq), F.linear(xo, wo)
    whole_q = timed(lambda: F.linear(gathered, wq))
    whole_o = timed(lambda: F.linear(xo, wo))
    print(f"unsplit: qkv GEMM {whole_q:.3f} ms, o_proj GEMM {whole_o:.3f} ms")
    for parts in (2, 4, 8):
        cuts = bounds(parts)
        # What NCCL would deliver: sub-block b holds rows [lo, hi) of every rank, rank-major.
        blocks = [gathered.view(TP, ROWS, -1)[:, lo:hi].reshape(TP * (hi - lo), -1).contiguous() for lo, hi in zip(cuts, cuts[1:])]
        out_q = torch.empty_like(ref_q)

        def qkv():
            out = out_q.view(TP, ROWS, -1)
            for lo, hi, block in zip(cuts, cuts[1:], blocks):
                out[:, lo:hi] = F.linear(block, wq).view(TP, hi - lo, -1)

        def qkv_gemms():
            for block in blocks:
                F.linear(block, wq)

        partials = [None] * parts

        def o_proj():
            xs = xo.view(TP, ROWS, -1)
            for b, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
                partials[b] = F.linear(xs[:, lo:hi].reshape(TP * (hi - lo), -1), wo)

        t_q, t_qg, t_o = timed(qkv), timed(qkv_gemms), timed(o_proj)
        same_q = bool(torch.equal(out_q, ref_q))
        same_o = bool(torch.equal(torch.cat([p.view(TP, -1, 8192) for p in partials], dim=1).reshape(TP * ROWS, -1), ref_o))
        print(f"parts {parts}: qkv {t_q:.3f} ms (x{t_q / whole_q:.3f}; GEMMs alone {t_qg:.3f}, copies {t_q - t_qg:.3f}) identical {same_q} | "
              f"o_proj {t_o:.3f} ms (x{t_o / whole_o:.3f}) identical {same_o}")
