# compile a submission's extension without touching the GPU's timing (CPU-only nvcc; run outside the GPU lock)
import importlib.util, sys
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M._get_ext()
print('compiled', sys.argv[1])
