import os, sys, time
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
from torch.utils.cpp_extension import load_inline
src = open(os.path.join(os.path.dirname(__file__), "proj_src.cu")).read()
cpp = open(os.path.join(os.path.dirname(__file__), "proj_cpp.txt")).read()
t0 = time.time()
m = load_inline("pj_test2", cpp_sources=cpp, cuda_sources=src, functions=["sk16_run", "mk_run", "sk18_run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DD9_LAYOUT"],
                extra_ldflags=["-lcuda"], verbose=False)
print("built in", time.time() - t0)
