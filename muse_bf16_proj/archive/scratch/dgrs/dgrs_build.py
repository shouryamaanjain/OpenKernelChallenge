import os, hashlib
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "dg_rs.cu")).read()
CPP = "void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg, int64_t mode);"
mod = load_inline("dgrs2_" + hashlib.md5(SRC.encode()).hexdigest()[:10], CPP, cuda_sources=SRC, functions=["dg_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], extra_ldflags=["-lcuda"], verbose=True)
print("built")
