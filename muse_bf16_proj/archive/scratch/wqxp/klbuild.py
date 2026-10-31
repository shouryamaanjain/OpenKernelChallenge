# compile-only build of src/wqkl.cu (no GPU): python scratch/wqxp/klbuild.py "X(4, 4, 1, 4096) ..."
import os, sys, time
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
from torch.utils.cpp_extension import load_inline
pre = "#define WQKL_LIST(X) " + sys.argv[1] + "\n"
src = open('/work/muse_bf16_proj/src/wqkl.cu').read()
t0 = time.time()
ext = load_inline("klb_" + str(abs(hash(pre + src)) % 10**10), cpp_sources="void wqkl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t XS, int64_t PW, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);",
                  cuda_sources=pre + src, functions=["wqkl_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-Xptxas=-v"], extra_ldflags=["-lcuda"], verbose=True)
print("built in", round(time.time() - t0), "s:", ext.__file__)
