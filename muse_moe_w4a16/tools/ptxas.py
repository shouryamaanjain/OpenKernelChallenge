import sys, importlib.util
from torch.utils.cpp_extension import load_inline
path, name = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
load_inline(name + "_ptxas", cpp_sources=m.CPP_SRC, cuda_sources=m.CUDA_SRC, functions=[], verbose=True,
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-Xptxas=-v", "-lineinfo"] + sys.argv[3:])
