import sys, importlib.util
from torch.utils.cpp_extension import load_inline
path, name = sys.argv[1], sys.argv[2]
flags = sys.argv[3].split(',') if len(sys.argv) > 3 and sys.argv[3] else []
spec = importlib.util.spec_from_file_location("m", path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
base = getattr(m, 'BASE_FLAGS', [])
load_inline(name + "_ptxas", cpp_sources=m.CPP_SRC, cuda_sources=m.CUDA_SRC, functions=[], verbose=True,
            extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-Xptxas=-v", "-lineinfo", "-keep", "-keep-dir=/tmp/" + name] + base + flags)
