import os, torch
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "l2in.cu")).read()
m = load_inline("l2in_b5", cpp_sources="void l2in_run(torch::Tensor src, torch::Tensor out, int64_t ctas, int64_t total, int64_t chunk, int64_t ns, int64_t nis, int64_t lockstep);",
                cuda_sources=src, functions=["l2in_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
buf = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device="cuda")   # 4 MB: L2-resident
total = 4 << 20
b = buf[: 4 << 20]
for ctas in (1, 132):
    for chunk, ns, nis in ((16384, 4, 1), (32768, 3, 1), (16384, 2, 2), (8192, 8, 1), (4096, 16, 1), (16384, 4, 4)):
        out = torch.zeros(ctas, dtype=torch.int64, device="cuda")
        for _ in range(3):
            m.l2in_run(b, out, ctas, total, chunk, ns, nis, 1 if ctas == 132 else 0); torch.cuda.synchronize()
        c = out.double().median().item()
        print(f"L2  CTAs {ctas:3d} issuers {nis} x ({chunk >> 10:2d} KB x {ns:2d}): {total / c:6.1f} B/clk per SM, aggregate {total * ctas / c:7.0f} B/clk", flush=True)
