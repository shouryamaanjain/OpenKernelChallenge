import os, sys, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wgbench.cu")).read()
mod = load_inline("wgb_" + hashlib.md5(SRC.encode()).hexdigest()[:10], "void run(torch::Tensor out, int64_t N, int64_t rs, int64_t nwg, int64_t iters, int64_t blocks);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 8, dtype=torch.int64, device="cuda")
iters = 2000
print("N   NWG  SS clk/wgmma (eff)   RS clk/wgmma (eff)   [ideal = N/2 clk per m64nNk16 at 4096 FLOP/clk/SM]")
for nwg in (1, 2, 3):
    for N in (64, 72, 80, 96, 128, 256):
        res = []
        for rs in (0, 1):
            mod.run(out, N, rs, nwg, 50, 132); torch.cuda.synchronize()
            mod.run(out, N, rs, nwg, iters, 132); torch.cuda.synchronize()
            cyc = out.view(132, 8)[:, :nwg].double().max(dim=1).values.median().item()
            per = cyc / (iters * 4 * nwg)   # clocks per wgmma on the SM (all WGs share the tensor pipe)
            res.append((per, (N / 2) / per))
        print(f"{N:3d}  {nwg}   {res[0][0]:6.1f} ({res[0][1]*100:5.1f}%)      {res[1][0]:6.1f} ({res[1][1]*100:5.1f}%)")
