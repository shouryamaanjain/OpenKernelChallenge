import os, torch
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsm2.cu")).read()
m = load_inline("dsm2_b1", cpp_sources="void dsm_run(torch::Tensor out, torch::Tensor sink, int64_t cl, int64_t mode, int64_t chunk, int64_t clusters);",
                cuda_sources=src, functions=["dsm_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
sink = torch.zeros(1024, device="cuda")
for cl, cls in ((2, (1, 4, 16, 66)), (4, (1, 4, 30))):
    for clusters in cls:
        for mode in (1, 3):
            chunk = 32768
            out = torch.zeros(cl * clusters, dtype=torch.int64, device="cuda")
            meds = []
            for _ in range(7):
                m.dsm_run(out, sink, cl, mode, chunk, clusters); torch.cuda.synchronize()
                meds.append(float(out.double().median()))
            med = sorted(meds)[3]
            sent = (cl - 1) * chunk
            print(f"cluster {cl} x {clusters:2d}: mode {mode} 32 KB per peer: median {med:6.0f} clk -> {sent / med:5.1f} B/clk per SM", flush=True)
