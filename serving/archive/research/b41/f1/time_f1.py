"""Batch 41 F1: GPU time of rms_norm_torch_order against F.rms_norm inside captured CUDA graphs (rig).

    docker exec okc-serve bash -c 'cd /tmp && PYTHONPATH=/work/serving/wt-b/python \
        python /work/serving/research/b41/f1/time_f1.py [--calls 32] [--no-pdl]'

Two modes per (H, rows, weight):
  solo:       K calls of the op back to back in one graph (as rig/bench/experts_decode_real.py does); the time per
              call has no host launch cost. With PDL on, back-to-back calls of our op overlap launch with the
              previous call's tail, so solo slightly flatters it: read "after_gemm" for the saving per layer.
  after_gemm: K x [bf16 GEMM x[M, 8192] @ W[H, 8192]^T -> y (cuBLAS, like the rig's pooler), norm(y)]; prints the
              GEMM alone, GEMM + torch norm and GEMM + our norm, and the difference = what one layer saves
              (kernel time + launch gap, including any PDL overlap with the GEMM's tail).
Inputs stay L2-resident across calls, as at decode, where the norm reads rows the previous kernel just wrote.
--no-pdl builds the op without PDL (separate process: the build is cached per specialisation).
"""
import argparse
import fcntl
import importlib.util
import os

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH_WRAPPER = os.path.join(HERE, "tree/python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py")
RESEARCH_CUH = os.path.join(HERE, "tree/python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh")


def load_op(no_pdl):
    try:
        from sglang.kernels.ops.layernorm import muse_spark_rms_norm as mod
    except ImportError:
        spec = importlib.util.spec_from_file_location("f1_muse_spark_rms_norm", RESEARCH_WRAPPER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._CUDA_FILE = RESEARCH_CUH
    if no_pdl:
        mod.is_arch_support_pdl = lambda: False
    return mod


def graph_time_us(body, calls, reps):
    """Mean GPU time per body() call over `reps` replays of a graph holding `calls` bodies."""
    body()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            body()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = float("inf")
    for _ in range(5):
        start.record()
        for _ in range(reps):
            g.replay()
        stop.record()
        stop.synchronize()
        best = min(best, start.elapsed_time(stop) * 1e3 / (reps * calls))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=32)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--rows", default="1,8,32,64,128,256,512,2048,16384")
    ap.add_argument("--no-pdl", action="store_true")
    args = ap.parse_args()
    lock = open("/work/.gpu.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    mod = load_op(args.no_pdl)
    rows = [int(r) for r in args.rows.split(",")]
    print(f"device {torch.cuda.get_device_name()}, torch {torch.__version__}, PDL {'off' if args.no_pdl else 'on'}, "
          f"{args.calls} calls per graph")
    print(f"{'H':>5} {'weight':>6} {'rows':>6} | {'solo torch':>10} {'solo ours':>10} {'saved':>7} | "
          f"{'gemm':>8} {'+torch':>8} {'+ours':>8} {'saved':>7}  (us per call)")
    for h, has_w in ((4096, True), (8192, True), (8192, False)):
        w = (torch.randn(h, device="cuda") * 0.05).to(torch.bfloat16) + 1.0 if has_w else None
        wg = (torch.randn(h, 8192, device="cuda") * 0.01).to(torch.bfloat16)
        for m in rows:
            print(time_case(mod, h=h, w=w, wg=wg, m=m, calls=args.calls, reps=args.reps), flush=True)


def time_case(mod, *, h, w, wg, m, calls, reps):
    x = torch.randn(m, h, device="cuda").to(torch.bfloat16)
    out = torch.empty_like(x)
    solo_t = graph_time_us(lambda: F.rms_norm(x, (h,), w, 1e-5), calls, reps)
    solo_o = graph_time_us(lambda: mod.rms_norm_torch_order(x, weight=w, eps=1e-5, out=out), calls, reps)
    a = torch.randn(m, 8192, device="cuda").to(torch.bfloat16)
    y = torch.empty(m, h, device="cuda", dtype=torch.bfloat16)

    def gemm():
        torch.mm(a, wg.t(), out=y)

    def gemm_torch():
        gemm()
        F.rms_norm(y, (h,), w, 1e-5)

    def gemm_ours():
        gemm()
        mod.rms_norm_torch_order(y, weight=w, eps=1e-5, out=out)

    reps = max(5, reps // 5) if m >= 2048 else reps
    g0 = graph_time_us(gemm, calls, reps)
    gt = graph_time_us(gemm_torch, calls, reps)
    go = graph_time_us(gemm_ours, calls, reps)
    return (f"{h:5d} {'yes' if w is not None else 'no':>6} {m:6d} | {solo_t:10.2f} {solo_o:10.2f} "
            f"{solo_t - solo_o:7.2f} | {g0:8.2f} {gt:8.2f} {go:8.2f} {gt - go:7.2f}")


if __name__ == "__main__":
    main()
