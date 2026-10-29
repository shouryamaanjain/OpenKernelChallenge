# pre-build probe_qb.py's extension (no GPU lock needed): python build_probe_qb.py [probe.py]
import importlib.util, sys, time, os
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe_qb.py')
spec = importlib.util.spec_from_file_location('probe', path); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
t = time.time()
load_inline("qb_probe_v1", cpp_sources=P.CPP_SRC, cuda_sources=P.CUDA_SRC, functions=["qb3_run", "rd_run"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DRD_NO_LEGACY", "-DRD_ER4", "-DRD_ESR=16"],
            extra_ldflags=["-lcuda"], verbose=False)
print(f"built in {time.time() - t:.0f}s")
