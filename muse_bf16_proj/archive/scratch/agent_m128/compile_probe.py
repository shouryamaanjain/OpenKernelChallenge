# compile-only timing of the probe's two extension modules (no GPU work beyond module load)
import sys, time, importlib.util, os
spec = importlib.util.spec_from_file_location("pm", sys.argv[1]); pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
t0 = time.time()
load_inline("wqg_cc_" + str(abs(hash(pm.CUDA_WQG)) % 10**8), cpp_sources=pm.CPP_WQG, cuda_sources=pm.CUDA_WQG, functions=["wqg_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)
t1 = time.time()
load_inline("wqgb_cc_" + str(abs(hash(pm.CUDA_BASE)) % 10**8), cpp_sources=pm.CPP_BASE, cuda_sources=pm.CUDA_BASE, functions=["wq_run", "dg_run", "lts_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
print(f"wqg {t1 - t0:.0f}s base {time.time() - t1:.0f}s", flush=True)
