import os, torch
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsm2.cu")).read()
m = load_inline("dsm2_b1", cpp_sources="void dsm_run(torch::Tensor out, torch::Tensor sink, int64_t cl, int64_t mode, int64_t chunk, int64_t clusters);",
                cuda_sources=src, functions=["dsm_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
NAMES = {0: 'push st.async   ', 1: 'push bulk       ', 2: 'pull 256t ILP4  ', 3: 'pull 256t ILP8  ', 4: 'pull 384t ILP8  '}
sink = torch.zeros(1024, device="cuda")
for cl, clusters in ((2, 66), (4, 30)):
    for chunk in (16384, 32768):
        for mode in range(5):
            out = torch.zeros(cl * clusters, dtype=torch.int64, device="cuda")
            meds = []
            for _ in range(7):
                m.dsm_run(out, sink, cl, mode, chunk, clusters); torch.cuda.synchronize()
                meds.append(float(out.double().median()))
            med = sorted(meds)[3]
            sent = (cl - 1) * chunk
            print(f"cluster {cl} x {clusters}: {NAMES[mode]} {chunk >> 10:2d} KB per peer ({sent >> 10} KB per CTA): median {med:6.0f} clk -> {sent / med:5.1f} B/clk per SM", flush=True)
