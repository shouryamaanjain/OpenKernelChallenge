import os, sys, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "alumma.cu")).read()
mod = load_inline("alumma_" + hashlib.md5(SRC.encode()).hexdigest()[:10],
                  "void runa(torch::Tensor out, int64_t N, int64_t mode, int64_t aluk, int64_t iters, int64_t aiters);",
                  cuda_sources=SRC, functions=["runa"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 16, dtype=torch.int64, device="cuda")
NM = {0: "SS", 1: "RS", 2: "none"}
AI = 3000
for (N, mode) in [(128, 2), (128, 1), (128, 0), (64, 1), (64, 0), (256, 1), (256, 0)]:
    iters = int(AI * 8 * 5 / (4 * N / 2) * 1.5) + 50   # MMA busy for longer than the ALU loop
    for rep in range(2):
        out.zero_(); mod.runa(out, N, mode, 8, iters, AI); torch.cuda.synchronize()
    o = out.view(132, 16).double()
    mclk = o[:, 0].median().item(); aclk = o[:, 1].median().item()
    ninst = AI * 8 * 5   # per warp
    # per SMSP: one ALU warp (WG1 warp w sits on SMSP w)
    print(f"MMA {NM[mode]:4s} N={N:3d}: ALU warp {aclk / ninst:5.2f} clk/instr ({ninst / aclk:5.3f} instr/clk/SMSP) | MMA {mclk / max(1, iters * 4):6.1f} clk/wgmma (ideal {N / 2})", flush=True)
