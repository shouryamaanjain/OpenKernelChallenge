import sys, os, importlib.util
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("s8", "/work/muse_decode_layer/sub_v8.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
load_inline("v8_ptxas", cpp_sources=m.CPP_SRC, cuda_sources=m.CUDA_SRC, functions=["routing"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=True)
