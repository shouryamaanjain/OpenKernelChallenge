
import torch, os, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("wgd3", cpp_sources="void wgd_run(torch::Tensor out, torch::Tensor clk, int64_t NT, int64_t NWG, int64_t DEPTH, int64_t CH, int64_t iters, int64_t grid);",
                  cuda_sources=open('/work/muse_bf16_proj/scratch/wgb/wgd.cu').read(), functions=["wgd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 512, device='cuda'); clk = torch.zeros(132, dtype=torch.int64, device='cuda')
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for nt, nwg, d in [(128,2,2),(128,4,1),(128,1,2),(256,2,2)]:
        row = []
        for ch in [0, 1032, 1064, 1128, 1256]:
            iters = 1200
            for _ in range(2): ext.wgd_run(out, clk, nt, nwg, d, ch, iters, 132)
            torch.cuda.synchronize()
            c = clk.float().median().item()
            ideal = nt * 64 * 16 / 2048 * 4 * nwg     # clk per iteration with the tensor pipe saturated
            row.append(f"ch{ch}: {c / iters:6.1f} ({100 * ideal * iters / c:3.0f}%)")
        print(f"NT={nt} NWG={nwg} DEPTH={d}: " + " | ".join(row), flush=True)
