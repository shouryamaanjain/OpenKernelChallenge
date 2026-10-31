import os, sys, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wgbench2.cu")).read()
mod = load_inline("wgb2_" + hashlib.md5(SRC.encode()).hexdigest()[:10],
                  "void run2(torch::Tensor out, torch::Tensor src, int64_t N, int64_t mode, int64_t nwg, int64_t xw, int64_t iters, int64_t xmode, int64_t chunk, int64_t blocks);",
                  cuda_sources=SRC, functions=["run2"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"], verbose=False)
if os.environ.get("BUILD_ONLY"): sys.exit(0)
out = torch.zeros(132 * 16, dtype=torch.int64, device="cuda")
src = torch.randint(0, 255, (1 << 20,), dtype=torch.uint8, device="cuda")
iters = 4000
NM = {0: "SS", 1: "RS", 2: "RSdec"}
XM = {0: "-", 1: "TMA", 2: "STS", 3: "LDS"}
# (N, mode, nwg) -> smem reads per wgmma-clock at 100%: SS = (64*16*2 + N*16*2) / (N/2); RS = N*16*2/(N/2) = 64
for (N, mode, nwg) in [(64, 0, 2), (128, 0, 2), (128, 0, 1), (256, 0, 1), (128, 1, 2), (128, 2, 2), (128, 2, 3), (128, 2, 4)]:
    for (xw, xmode, chunk) in [(0, 0, 0), (1, 1, 8192), (1, 1, 16384), (4, 2, 0), (4, 3, 0)]:
        out.zero_()
        mod.run2(out, src, N, mode, nwg, xw, 100, xmode, chunk, 132); torch.cuda.synchronize()
        out.zero_()
        mod.run2(out, src, N, mode, nwg, xw, iters, xmode, chunk, 132); torch.cuda.synchronize()
        o = out.view(132, 16).double()
        cyc = o[:, :nwg].max(dim=1).values.median().item()
        per = cyc / (iters * 4 * nwg)
        eff = (N / 2) / per
        rd = ((64 * 32 if mode == 0 else 0) + N * 32) / (N / 2) * eff
        xb = o[:, 8:8 + max(xw, 1)].sum(dim=1).median().item(); xc = o[:, 12].median().item()
        xr = xb / xc if xc > 0 else 0.0
        print(f"N={N:3d} {NM[mode]:5s} nwg={nwg}  extra={XM[xmode]:3s} xw={xw} chunk={chunk:5d}: {per:6.1f} clk/wgmma  eff {eff*100:5.1f}%  wgmma reads {rd:5.1f} B/clk  extra {xr:6.1f} B/clk", flush=True)
