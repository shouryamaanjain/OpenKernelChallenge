"""What chunking costs the two SP attention GEMMs of one TP8 rank (rig-only, single GPU).

    cd /tmp && python /work/serving/rig/bench/sp_chunked_gemm.py
torch's fused all-gather + matmul / matmul + reduce-scatter run a 16,384-row SP chunk as 8 GEMMs of 2,048 rows
(one per peer), alternating two streams. This times the GEMM work only: qkv [rows, 8192] x [8192, 2304] and
o_proj [rows, 1024] x [1024, 8192], bf16, as one 16,384-row GEMM against 8 of 2,048 rows (serial on one stream).
"""
import sys
import time

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
dev = torch.device("cuda", 0)
ROWS, PARTS = 16384, 8


def timed(fn, reps=30):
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
    for name, k, n in (("qkv  [16384, 8192] x [8192, 2304]", 8192, 2304), ("o_proj [16384, 1024] x [1024, 8192]", 1024, 8192)):
        x = torch.randn(ROWS, k, device=dev, dtype=torch.bfloat16)
        w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        wt = w.t().contiguous()
        out = torch.empty(ROWS, n, device=dev, dtype=torch.bfloat16)
        whole = timed(lambda: torch.mm(x, wt, out=out))
        chunks = x.chunk(PARTS)
        outs = out.chunk(PARTS)
        parts = timed(lambda: [torch.mm(c, wt, out=o) for c, o in zip(chunks, outs)])
        linear = timed(lambda: torch.nn.functional.linear(x, w))
        ref = torch.mm(x, wt)
        same = bool(torch.equal(torch.cat([torch.mm(c, wt) for c in chunks]), ref))
        print(f"{name}: one GEMM {whole:.3f} ms (F.linear {linear:.3f}) | {PARTS} x {ROWS // PARTS} rows {parts:.3f} ms "
              f"(x{parts / whole:.3f}) | chunked == whole bit for bit: {same}")
