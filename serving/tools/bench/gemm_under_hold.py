"""How much the SP attention GEMMs slow while another stream's kernel holds some SMs (rig-only, single GPU).

    cd /tmp && PYTHONPATH=/work/serving/wt-b/python python /work/serving/rig/bench/gemm_under_hold.py
A stand-in for a collective (bench/csrc/sm_hold.cuh: K blocks of 640 threads copying inside a buffer) runs on a
side stream, optionally at high priority, for longer than the GEMM; the GEMM runs on the main stream. Shapes of one
TP8 rank: qkv [rows, 8192] x [8192, 2304] and o_proj [rows, 1024] x [1024, 8192], for the unsplit 16,384 rows and
the sub-block sizes of the pipelined collectives. Prints GEMM time alone and under K held blocks.
"""
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

B.hold_gpu_lock()
from sglang.kernels.jit.utils import load_jit  # noqa: E402

mod = load_jit("rig_sm_hold", cuda_files=["/work/serving/rig/bench/csrc/sm_hold.cuh"], cuda_wrappers=[("sm_hold", "sm_hold")])
dev = torch.device("cuda", 0)
buf = torch.zeros(64 * 4096 * 16, dtype=torch.int32, device=dev)


def hold_ms(blocks, iters):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    mod.sm_hold(buf, blocks, iters)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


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
    # iterations for a ~6 ms hold (longer than any GEMM here)
    base = hold_ms(16, 200)
    iters = max(1, int(200 * 6.0 / base))
    print(f"hold kernel: 16 blocks x 200 rounds = {base:.2f} ms; using {iters} rounds (~6 ms)")
    wq = torch.randn(2304, 8192, device=dev, dtype=torch.bfloat16)
    wo = torch.randn(8192, 1024, device=dev, dtype=torch.bfloat16)
    main = torch.cuda.current_stream()
    for name, w, k in (("qkv", wq, 8192), ("o_proj", wo, 1024)):
        for rows in (16384, 8192, 4096, 2048):
            x = torch.randn(rows, k, device=dev, dtype=torch.bfloat16)
            alone = timed(lambda: F.linear(x, w))
            cells = []
            for prio in (0, -1):
                side = torch.cuda.Stream(priority=prio)
                for blocks in (8, 16, 24, 32):
                    best = 1e9
                    for _ in range(12):
                        torch.cuda.synchronize()
                        with torch.cuda.stream(side):
                            mod.sm_hold(buf, blocks, iters)
                        time.sleep(0.0005)  # let the held blocks start
                        t0 = time.perf_counter()
                        F.linear(x, w)
                        main.synchronize()
                        best = min(best, time.perf_counter() - t0)
                        torch.cuda.synchronize()
                    cells.append(f"{blocks}@{'hi' if prio else 'lo'} x{best * 1e3 / alone:.2f}")
            print(f"{name} rows {rows:5d}: alone {alone:.3f} ms | under held blocks: " + "  ".join(cells), flush=True)
