import os, sys, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline
SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wgbench3.cu")).read()
mod = load_inline("wgb3_" + hashlib.md5(SRC.encode()).hexdigest()[:10],
                  "void run3(torch::Tensor out, int64_t N, int64_t mode, int64_t nwg, int64_t p, int64_t iters, int64_t blocks);",
                  cuda_sources=SRC, functions=["run3"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"], verbose=False)
if os.environ.get("BUILD_ONLY"): sys.exit(0)
out = torch.zeros(132 * 8, dtype=torch.int64, device="cuda")
iters = 4096
NM = {0: "interleaved", 1: "decode-only", 2: "wgmma-only", 3: "phased", 4: "phased+align"}
for N in (16, 32, 64):
    for nwg in ((1, 2, 3, 4) if N < 64 else (2, 3)):
        for mode, p in ((0, 1), (1, 1), (2, 1), (3, 2), (3, 4), (4, 2), (4, 4)):
            mod.run3(out, N, mode, nwg, p, 64, 132); torch.cuda.synchronize()
            out.zero_()
            mod.run3(out, N, mode, nwg, p, iters, 132); torch.cuda.synchronize()
            o = out.view(132, 8).double()
            cyc = o[:, :nwg].max(dim=1).values.median().item()
            per = cyc / (iters * nwg)            # SM clocks per k-block (64 rows x 64 k x N tokens)
            tens = 2 * N                         # tensor clocks per k-block at 100% (4 x m64nNk16 at N/2 each)
            print(f"N={N:2d} nwg={nwg} {NM[mode]:12s} P={p}: {per:6.1f} clk/k-block  (tensor-bound {tens:3d}, eff {tens / per * 100:5.1f}%)", flush=True)
