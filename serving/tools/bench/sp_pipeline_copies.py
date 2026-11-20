"""Variants of the row reordering the pipelined SP attention collectives need (rig-only, single GPU, no NCCL).

    cd /tmp && python /work/serving/rig/bench/sp_pipeline_copies.py
qkv output: sub-block GEMM result [TP * n, 2304] (rank-major within the sub-block) -> rank-major output rows.
o_proj input: rank-major input rows of one sub-block -> contiguous [TP * n, 1024].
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


with torch.inference_mode():
    wq = torch.randn(2304, 8192, device=dev, dtype=torch.bfloat16)
    wqt = wq.t()
    wo = torch.randn(8192, 1024, device=dev, dtype=torch.bfloat16)
    gathered = torch.randn(TP * ROWS, 8192, device=dev, dtype=torch.bfloat16)
    xo = torch.randn(TP * ROWS, 1024, device=dev, dtype=torch.bfloat16)
    ref_q, ref_o = F.linear(gathered, wq), F.linear(xo, wo)
    print(f"unsplit: qkv GEMM {timed(lambda: F.linear(gathered, wq)):.3f} ms, o_proj GEMM {timed(lambda: F.linear(xo, wo)):.3f} ms")
    for parts in (2, 4):
        cuts = [ROWS * b // parts for b in range(parts + 1)]
        spans = list(zip(cuts, cuts[1:]))
        blocks = [gathered.view(TP, ROWS, -1)[:, lo:hi].reshape(TP * (hi - lo), -1).contiguous() for lo, hi in spans]
        out_q = torch.empty_like(ref_q)

        def q_strided():
            out = out_q.view(TP, ROWS, -1)
            for (lo, hi), block in zip(spans, blocks):
                out[:, lo:hi] = F.linear(block, wq).view(TP, hi - lo, -1)

        def q_rank_copies():
            for (lo, hi), block in zip(spans, blocks):
                y = F.linear(block, wq)
                n = hi - lo
                for r in range(TP):
                    out_q[r * ROWS + lo : r * ROWS + hi].copy_(y[r * n : (r + 1) * n])

        def q_rank_gemms():
            for (lo, hi), block in zip(spans, blocks):
                n = hi - lo
                for r in range(TP):
                    torch.mm(block[r * n : (r + 1) * n], wqt, out=out_q[r * ROWS + lo : r * ROWS + hi])

        idx = [torch.cat([torch.arange(r * ROWS + lo, r * ROWS + hi, device=dev) for r in range(TP)]) for lo, hi in spans]

        def q_index_copy():
            for i, block in zip(idx, blocks):
                out_q.index_copy_(0, i, F.linear(block, wq))

        res = []
        for name, fn in (("strided assign", q_strided), ("8 row copies per block", q_rank_copies),
                         ("GEMM per rank into place", q_rank_gemms), ("index_copy_", q_index_copy)):
            out_q.zero_()
            t = timed(fn)
            res.append(f"{name} {t:.3f} ({bool(torch.equal(out_q, ref_q))})")
        print(f"parts {parts} qkv ms: " + " | ".join(res))

        partials = [None] * parts

        def o_strided():
            xs = xo.view(TP, ROWS, -1)
            for b, (lo, hi) in enumerate(spans):
                partials[b] = F.linear(xs[:, lo:hi].reshape(TP * (hi - lo), -1), wo)

        def o_cat():
            for b, (lo, hi) in enumerate(spans):
                partials[b] = F.linear(torch.cat([xo[r * ROWS + lo : r * ROWS + hi] for r in range(TP)]), wo)

        def o_index():
            for b, i in enumerate(idx):
                partials[b] = F.linear(xo.index_select(0, i), wo)

        def o_gemms_only():
            for b, (lo, hi) in enumerate(spans):
                partials[b] = F.linear(xo[: TP * (hi - lo)], wo)

        res = []
        for name, fn in (("strided reshape", o_strided), ("cat of row slices", o_cat), ("index_select", o_index),
                         ("GEMMs alone", o_gemms_only)):
            t = timed(fn)
            same = bool(torch.equal(torch.cat([p.view(TP, -1, 8192) for p in partials], dim=1).reshape(TP * ROWS, -1), ref_o))
            res.append(f"{name} {t:.3f} ({same})")
        print(f"parts {parts} o_proj ms: " + " | ".join(res))
