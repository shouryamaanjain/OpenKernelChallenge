import torch, os, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("wgb5", cpp_sources="void wgb_run(torch::Tensor out, torch::Tensor clk, int64_t NT, int64_t NWG, int64_t MODE, int64_t GS, int64_t iters, int64_t grid);",
                  cuda_sources=open('/work/muse_bf16_proj/scratch/wgb/wgb.cu').read(), functions=["wgb_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 512, device='cuda'); clk = torch.zeros(264, dtype=torch.int64, device='cuda')
cfgs = [(128,2,4,4),(128,2,8,4),(128,2,9,4),(128,2,10,4),(128,1,9,4),(64,2,9,4),(256,2,9,4)] or [(128,1,0,4),(128,1,1,4),(128,1,2,4),(128,1,3,4),(128,2,0,4),(128,2,1,4),(128,2,2,4),(128,2,3,4),(128,1,1,8),(128,2,1,8),(128,1,1,2),(128,2,1,2),(256,1,1,4),(256,2,1,4),(64,2,1,4),(64,1,1,4),(32,2,1,4),(32,1,1,4)]
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for nt, nwg, mode, gs in cfgs:
        iters = 2000
        for _ in range(2): ext.wgb_run(out, clk, nt, nwg, mode, gs, iters, 132)
        torch.cuda.synchronize()
        c = clk[:132].float().median().item(); ns = clk[132:].float().median().item(); print(f'  SM clock {c / ns * 1e3:.0f} MHz')
        mmas = iters * gs * nwg
        ideal = nt * 64 * 16 / 2048   # clk per wgmma per SM at 2048 FMA/clk/SM (64 x nt x 16)
        print(f"NT={nt} NWG={nwg} mode={mode} GS={gs}: {c / iters:.1f} clk/iter, {c / mmas:.1f} clk per wgmma (ideal {ideal:.0f}) -> {100 * ideal * mmas / c:.0f}% of peak")
