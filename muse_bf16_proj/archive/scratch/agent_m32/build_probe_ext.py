# pre-build a probe's extension (no GPU lock needed): python build_probe_ext.py <probe.py>
import importlib.util, sys, time, os
spec = importlib.util.spec_from_file_location('probe', sys.argv[1]); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
t = time.time()
load_inline("m32_probe_o3", cpp_sources=P.CPP_SRC, cuda_sources=P.CUDA_SRC, functions=["ogp_run", "lts_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", ], extra_ldflags=["-lcuda", "-lcublasLt"], verbose=False)
print(f"built in {time.time() - t:.0f}s")
