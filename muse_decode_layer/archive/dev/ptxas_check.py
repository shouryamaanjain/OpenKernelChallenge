import torch, sys
sys.path.insert(0, "/work/muse_decode_layer/dev")
import gemv_mma
from torch.utils.cpp_extension import load_inline
load_inline("gemv_mma_ptxas", cpp_sources=gemv_mma.CPP_SRC, cuda_sources=gemv_mma.CUDA_SRC, functions=["gemv_mma"],
            extra_cuda_cflags=["-O3", "-arch=sm_90a", "-Xptxas", "-v"], verbose=True)
