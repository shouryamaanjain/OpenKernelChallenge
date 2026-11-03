import os, sys, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wgbench4.cu")).read()
mod = load_inline("wgb4_" + hashlib.md5(SRC.encode()).hexdigest()[:10],
                  "void run4(torch::Tensor out, int64_t mode, int64_t lw, int64_t iters, int64_t blocks);",
                  cuda_sources=SRC, functions=["run4"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 16, dtype=torch.int64, device="cuda")
iters = 8000
NM = {0: "same B", 1: "two B", 2: "no wgmma", 3: "K64B", 4: "K32B", 5: "Knosw", 6: "MN128B", 7: "MN64B"}
for lw in (8,):
    for mode in (0, 1, 2, 3, 4, 5, 6, 7):
        mod.run4(out, mode, lw, 100, 132); torch.cuda.synchronize()
        out.zero_()
        mod.run4(out, mode, lw, iters, 132); torch.cuda.synchronize()
        o = out.view(132, 16).double()
        wg = o[:, 0].median().item()
        per = wg / (iters * 8) if mode != 2 else 0.0      # clk per m64n128k16 (64 at 100%)
        ldsb = o[:, 8:8 + lw].sum(dim=1).median().item(); ldsc = o[:, 4].median().item()
        print(f"LDS warps {lw} {NM[mode]:9s}: wgmma {per:5.1f} clk each ({64 / per * 100 if per else 0:5.1f}%) | LDS {ldsb / ldsc:6.1f} B/clk", flush=True)
