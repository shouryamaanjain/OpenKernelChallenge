import os, torch
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l2in.cu")).read()
m = load_inline("l2in_b5", cpp_sources="void l2in_run(torch::Tensor src, torch::Tensor out, int64_t ctas, int64_t total, int64_t chunk, int64_t ns, int64_t nis, int64_t lockstep);",
                cuda_sources=src, functions=["l2in_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
buf = torch.randint(0, 255, (1 << 30,), dtype=torch.uint8, device="cuda")     # 1 GB: every CTA streams its own region from DRAM
fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
total = 384 << 10   # per CTA (like a 50 MB / 132 weight stream)
for chunk, ns, nis in ((24576, 4, 1), (24576, 2, 2), (12288, 4, 2), (12288, 2, 4), (49152, 2, 1), (49152, 1, 2), (8192, 4, 4), (6144, 8, 1), (6144, 4, 2), (6144, 2, 4)):
    out = torch.zeros(132, dtype=torch.int64, device="cuda")
    res = []
    for _ in range(4):
        fl.sum(); torch.cuda.synchronize()
        m.l2in_run(buf, out, 132, total, chunk, ns, nis, 0); torch.cuda.synchronize()
        res.append(out.double().median().item())
    c = sorted(res)[1]
    print(f"DRAM 132 CTAs issuers {nis} x ({chunk >> 10:2d} KB x {ns}) = {nis * ns * chunk >> 10:3d} KB in flight: {total / c:5.1f} B/clk per SM = {total * 132 / c * 1.755:5.2f} TB/s at 1.755 GHz", flush=True)
