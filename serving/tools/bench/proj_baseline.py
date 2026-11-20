"""Baseline: what the PL9p tree runs today for one TP8 rank's qkv_gate / o_proj / router in decode.

Run under the GPU lock, in the okc-serve container, with the worktree on PYTHONPATH:
  flock /home/ubuntu/okc-work/.gpu.lock docker exec -e PYTHONPATH=/work/serving/wt-proj/python okc-serve \
    python /work/serving/rig/bench/proj_baseline.py
  (or inside the container: PYTHONPATH=/work/serving/wt-proj/python python /work/serving/rig/bench/proj_baseline.py
Each op is one CUDA graph (captured call), replayed with a cold L2 (256 MB flush before each replay),
median of REPS replays, the graph's fixed cost (a 1-element add graph) subtracted; also prints the kernels
each op launches (torch profiler, one eager call).
  qkv_gate / o_proj: F.linear (UnquantizedLinearMethod.apply on Hopper with --bf16-gemm-backend auto)
  router: PL9p's MuseSpark1xRouter.forward on FP32 input at m <= 8 (F.linear, TF32 allowed as the server sets
          for Muse), its forward_split2 on BF16 input above 8 (what _forward_experts calls on SM90); replicated
          explicitly (stock_router in proj_kernels.py) because wt-proj's router class now dispatches to the new kernel
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

REPS = int(os.environ.get("REPS", "300"))
MS = [int(v) for v in os.environ.get("MS", "8,16,24,32,64,128,256").split(",")]


def kernels_of(fn):
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if e.device_type.name == "CUDA"]
    return " + ".join(n[:60] for n in names)


def main():
    sys.path.insert(0, "/work/serving/rig/bench")
    from proj_kernels import stock_router  # the router math of PL9p, explicit (the class now dispatches)

    torch.set_float32_matmul_precision("high")  # the Muse override (enable_tf32_matmul)
    torch.manual_seed(0)
    dev = "cuda"
    w_qkv = torch.randn(2304, 8192, device=dev, dtype=torch.bfloat16) * 0.02
    w_o = torch.randn(8192, 1024, device=dev, dtype=torch.bfloat16) * 0.02
    w_router = torch.randn(256, 8192, device=dev) * 0.01
    with torch.inference_mode():
        fixed = B.fixed_cost(200)
        print(f"graph fixed cost {fixed:.2f} us (subtracted); reps {REPS}")
        for m in MS:
            xq = torch.randn(m, 8192, device=dev, dtype=torch.bfloat16)
            xo = torch.randn(m, 1024, device=dev, dtype=torch.bfloat16)
            xr = torch.randn(m, 8192, device=dev, dtype=torch.float32)
            fns = {
                "qkv_gate": lambda: F.linear(xq, w_qkv),
                "o_proj": lambda: F.linear(xo, w_o),
                "router": stock_router(xr if m <= 8 else xq, w_router),
            }
            graphs = [B.capture(fn)[0] for fn in fns.values()]
            t = B.time_graphs(graphs, REPS, fixed)
            print(f"m={m:4d} " + "  ".join(f"{n} {v:7.2f} us" for n, v in zip(fns, t)))
            if os.environ.get("KERNELS", "1") == "1":
                for n, fn in fns.items():
                    print(f"         {n}: {kernels_of(fn)}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
