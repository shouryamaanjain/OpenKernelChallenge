import os, sys
sys.path.insert(0, "/work/muse_decode_layer/dev")
import importlib
from torch.utils.cpp_extension import load_inline
mod = importlib.import_module(sys.argv[1])
hdr = "#define M8_NCW 16\n#define M8_NSLOT 3\n#define M8_NOFUSED\n"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
m = load_inline("m8ptx_" + sys.argv[1], cpp_sources=mod.MOE8_CPP, cuda_sources=hdr + mod.MOE8_SRC, functions=["moe8_run", "moe8c_run"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=True)
