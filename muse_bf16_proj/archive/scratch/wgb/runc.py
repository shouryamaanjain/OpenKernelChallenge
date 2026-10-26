import torch, os, fcntl
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("wgc1", cpp_sources="void wgc_run(torch::Tensor out, torch::Tensor clk, int64_t NT, int64_t NWG, int64_t DEPTH, int64_t NSLOT, int64_t iters, int64_t grid);",
                  cuda_sources=open('/work/muse_bf16_proj/scratch/wgb/wgc.cu').read(), functions=["wgc_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 512, device='cuda'); clk = torch.zeros(132, dtype=torch.int64, device='cuda')
cfgs = [(128,2,2,1),(128,2,2,5),(128,2,3,5),(128,2,4,5),(128,2,3,3),(128,2,4,4),(128,1,2,5),(128,1,3,5),(128,1,4,5),(32,1,2,5),(32,1,3,5),(32,1,4,5),(32,2,2,5),(32,2,4,5),(256,2,2,5),(256,2,3,5)]
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for nt, nwg, d, ns in cfgs:
        iters = 2400
        for _ in range(2): ext.wgc_run(out, clk, nt, nwg, d, ns, iters, 132)
        torch.cuda.synchronize()
        c = clk.float().median().item()
        mmas = iters * 4 * nwg
        ideal = nt * 64 * 16 / 2048
        print(f"NT={nt} NWG={nwg} depth={d} slots={ns}: {c / iters:.1f} clk/iter -> {100 * ideal * mmas / c:.0f}% of peak", flush=True)
