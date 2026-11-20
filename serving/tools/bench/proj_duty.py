"""Stock vs new per kernel at decode sizes, timed in a decode-like duty cycle on the H100.

  flock /home/ubuntu/okc-work/.gpu.lock docker exec -e PYTHONPATH=/work/serving/wt-proj/python okc-serve \
      python /work/serving/rig/bench/proj_duty.py
Each timed call is one CUDA-graph replay preceded by a 96 MB read (evicts the 50 MB L2) and a ~150 us
near-idle gap (torch.cuda._sleep, one spinning thread), so the card is far below its power cap, as inside a decode
step; median of REPS, minus the same sequence's cost for a 1-element graph.
router: shipped kernel (wt-proj). qkv_gate / o_proj: the generic BF16 kernel of research/b88/generic_v3 (NOT
shipped), best configs of sweep3.
"""
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
from proj_kernels import make_inputs, stock_router  # noqa: E402

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args  # noqa: E402
from sglang.kernels.ops.gemm import muse_spark_router_logits as R  # noqa: E402

REPS = int(os.environ.get("REPS", "200"))
GEN = "/work/serving/research/b88/generic_v3/dense_proj.cuh"
QKV = {8: (16, 2, 4, 8, 4), 32: (16, 2, 4, 8, 8)}
OPJ = {8: (16, 2, 4, 1, 4), 32: (8, 4, 4, 1, 4)}
FLUSH = torch.empty(24 << 20, dtype=torch.float32, device="cuda")


def capture(fn):
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    torch.cuda.synchronize()
    return g, out


def time_graphs(graphs):
    ev = [[] for _ in graphs]
    for r in range(REPS):
        for i in (range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))):
            FLUSH.sum()
            torch.cuda._sleep(250_000)  # ~150 us at 1.8 GHz
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graphs[i].replay()
            b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def main():
    torch.set_float32_matmul_precision("high")
    pdl = is_arch_support_pdl()
    wraps = []
    for m, c in QKV.items():
        wraps.append((f"qkv{m}", f"MuseSparkSkinnyGemm<{make_cpp_args(torch.bfloat16, torch.bfloat16, m, *c, pdl)}>::run"))
    for m, c in OPJ.items():
        wraps.append((f"o{m}", f"MuseSparkSkinnyGemm<{make_cpp_args(torch.bfloat16, torch.bfloat16, m, *c, pdl)}>::run"))
    gen = load_jit("proj_generic_duty", cuda_files=[GEN], cuda_wrappers=wraps)
    zero = torch.zeros(1, device="cuda")
    fixed = time_graphs([capture(lambda: zero.add_(1))[0]])[0]
    print(f"fixed cost (flush + gap + 1-element graph) {fixed:.2f} us subtracted; reps {REPS}")
    wr = torch.randn(256, 8192, device="cuda") * 0.01
    wq = torch.randn(2304, 8192, device="cuda", dtype=torch.bfloat16) * 0.02
    wo = torch.randn(8192, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    with torch.inference_mode():
        for m in (1, 2, 8, 16, 32, 128, 256):
            xr = torch.randn(m, 8192, device="cuda", dtype=torch.float32 if m <= 8 else torch.bfloat16)
            fns = [stock_router(xr, wr)]
            key = R.router_logits_key(xr, wr)
            if key is not None:
                fns.append(lambda: R.router_logits(xr, wr, key))
            t = [v - fixed for v in time_graphs([capture(f)[0] for f in fns])]
            line = f"m={m:3d} router {t[0]:6.2f}" + (f" -> {t[1]:6.2f}" if key else " (stock kept)")
            for name, w, cfgs in (("qkv_gate", wq, QKV), ("o_proj", wo, OPJ)):
                x = torch.randn(m, w.shape[1], device="cuda", dtype=torch.bfloat16)
                fns = [lambda x=x, w=w: F.linear(x, w)]
                bucket = 8 if m <= 8 else 32 if m <= 32 else None
                if bucket is not None:
                    fn = getattr(gen, f"{'qkv' if name == 'qkv_gate' else 'o'}{bucket}")

                    def run(fn=fn, x=x, w=w):
                        out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device="cuda")
                        fn(x, w, out)
                        return out

                    fns.append(run)
                t = [v - fixed for v in time_graphs([capture(f)[0] for f in fns])]
                line += f" | {name} {t[0]:6.2f}" + (f" -> {t[1]:6.2f} (generic, not shipped)" if len(t) > 1 else "")
            print(line)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
