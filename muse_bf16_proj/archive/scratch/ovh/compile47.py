import re, sys, os, time
src = open('/work/muse_bf16_proj/probe/probe47.py').read()
cu = src.split('SP_CUDA = r"""', 1)[1].split('"""', 1)[0]
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
from torch.utils.cpp_extension import load_inline
t0 = time.time()
ext = load_inline("sp_probe47c", cpp_sources="void sp_run(torch::Tensor w, torch::Tensor rec, torch::Tensor out, int64_t U, int64_t MODE, int64_t NW, int64_t ctas, int64_t CL);\nvoid rp_run(torch::Tensor w, torch::Tensor out, int64_t kind, int64_t A, int64_t B, int64_t C, int64_t ctas, int64_t nper, int64_t so);",
                  cuda_sources=cu, functions=["sp_run", "rp_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
print("compiled", round(time.time() - t0), "s")
