"""H200 per-SM bandwidth emulation for wgemmc on the H100: run the layer's main CUDA module (test copy, its wgemmc launch
grid settable) at grid 92 (3.35 TB/s / 92 ~ the H200's 4.8 TB/s / 132 per SM) vs 132, wgmma vs mma.sync consumers.
usage: python dev/mb/wg_h200emu.py layer.py"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
src = L.CUDA_SRC
old = "launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);"
assert src.count(old) == 1, src.count(old)
src = src.replace(old, old.replace("dim3(132)", "dim3(g_wg_grid)"))
src = "int g_wg_grid = 132;\n" + src + "\nvoid wg_set_grid(int64_t g) { g_wg_grid = (int)g; }\n"
cpp = L.CPP_SRC + "\nvoid wg_set_grid(int64_t g);\n"
ext = load_inline("wg_h200emu_v1", cpp_sources=cpp, cuda_sources=src, functions=["wgemmc", "wg_set_grid"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"], verbose=False)
print("compiled", flush=True)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
pr_c = L._ct_compress(prw)
N = prw.shape[0]
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nozero = torch.zeros(0, device=dev); nozi = torch.zeros(4, device=dev, dtype=torch.int32)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
for grid in (132, 92):
    ext.wg_set_grid(grid)
    for T in (1, 16, 32):
        x = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
        ref_ = x.float() @ prw.float().t()
        row = []
        for ms in ((0, 1) if T > 8 else (0,)):
            p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 512), device=dev)
            def run():
                p.zero_(); lg.zero_()
                ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, (ms << 20), nozi)
            run(); torch.cuda.synchronize()
            err = ((torch.cat([p, lg], 1) - ref_).norm() / ref_.norm()).item()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run()
            ts = []
            for _ in range(60):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3)
            row.append(f"ms={ms} {statistics.median(ts):.2f} us (err {err:.0e})")
        print(f"grid {grid} T={T}: " + "  ".join(row), flush=True)
