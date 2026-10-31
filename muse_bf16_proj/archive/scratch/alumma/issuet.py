import os, sys, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "issuet.cu")).read()
mod = load_inline("issuet_" + hashlib.md5(SRC.encode()).hexdigest()[:10],
                  "void runi(torch::Tensor out, int64_t N, int64_t ng, int64_t busy, int64_t iters);",
                  cuda_sources=SRC, functions=["runi"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 64, dtype=torch.int64, device="cuda")
for (N, ng, busy) in [(128, 4, 0), (128, 8, 0), (64, 8, 0), (256, 4, 0), (128, 4, 1), (128, 8, 1)]:
    out.zero_(); mod.runi(out, N, ng, busy, 6); torch.cuda.synchronize()
    o = out.view(132, 64)[:, :2 * ng + 1].double().median(dim=0).values
    s = " ".join(f"[{o[2*k]:.0f},{o[2*k+1]:.0f}]" for k in range(ng))
    print(f"N={N} NG={ng} busy={busy}: issue [before,after] clk: {s} | group done {o[2*ng]:.0f} (ideal {ng * N // 2})", flush=True)
