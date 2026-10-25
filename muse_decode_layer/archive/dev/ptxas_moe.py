import sys
sys.path.insert(0, "/work/muse_decode_layer/dev")
import moe_dev
from torch.utils.cpp_extension import load_inline
load_inline("moe_dev_ptxas", cpp_sources=moe_dev.CPP_SRC, cuda_sources=moe_dev.CUDA_SRC,
            functions=["moe_up"], extra_cuda_cflags=["-O3", "-arch=sm_90a", "-Xptxas", "-v"], verbose=True)
