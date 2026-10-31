import os, torch, statistics
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsm.cu")).read()
m = load_inline("dsm_b1", cpp_sources="void dsm_run(torch::Tensor out, int64_t cl, int64_t mode, int64_t chunk, int64_t clusters);",
                cuda_sources=src, functions=["dsm_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
for cl, clusters in ((2, 64), (4, 30), (3, 39)):
    for chunk in (8192, 16384, 32768):
        for mode in (0, 1):
            out = torch.zeros(cl * clusters, dtype=torch.int64, device="cuda")
            for _ in range(3):
                m.dsm_run(out, cl, mode, chunk, clusters); torch.cuda.synchronize()
            v = out.double()
            sent = (cl - 1) * chunk
            med = float(v.median())
            print(f"cluster {cl} x {clusters}: {'st.async' if mode == 0 else 'bulk    '} {chunk >> 10:2d} KB per peer ({sent >> 10} KB out/in per CTA): "
                  f"median {med:6.0f} clk max {float(v.max()):6.0f}  -> {sent / med:5.1f} B/clk per SM", flush=True)
