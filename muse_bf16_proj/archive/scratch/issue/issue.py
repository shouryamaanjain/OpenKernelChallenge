import os, torch
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "issue.cu")).read()
m = load_inline("issue_b1", cpp_sources="void issue_run(torch::Tensor src, torch::Tensor x, torch::Tensor out, int64_t ctas, int64_t nc, int64_t bytes, int64_t mode);",
                cuda_sources=src, functions=["issue_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
buf = torch.randint(0, 255, (256 << 20,), dtype=torch.uint8, device="cuda")
x = torch.randn(32, 8192, device="cuda").to(torch.bfloat16)
fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
for ctas in (1, 132):
    for mode, nc, bytes_ in ((0, 32, 4096), (1, 32, 4096), (2, 32, 4096), (0, 16, 12288), (1, 16, 12288), (1, 8, 24576)):
        out = torch.zeros(ctas * 2, dtype=torch.int64, device="cuda")
        for warm in range(3):
            fl.sum(); torch.cuda.synchronize()
            m.issue_run(buf, x, out, ctas, nc, bytes_, mode); torch.cuda.synchronize()
        o = out.view(ctas, 2).double()
        iss, tot = o[:, 0].median().item(), o[:, 1].median().item()
        name = ["bulk+expect each", "bulk, 1 expect", "tma_2d 4KB, 1 expect"][mode]
        print(f"CTAs {ctas:3d} {name:22s} {nc:2d} x {bytes_ >> 10:2d} KB: issue {iss / nc:6.1f} clk/copy, all landed after {tot:7.0f} clk", flush=True)
