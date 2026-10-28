# compile-only check of a built submission's extension (CUDA_SRC + CPP_SRC with the submission's flags); prints the time
import importlib.util, sys, time, os
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
spec = importlib.util.spec_from_file_location('s', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
t0 = time.time()
M._get_ext()
print("compiled", sys.argv[1], f"{time.time() - t0:.0f}s", flush=True)
