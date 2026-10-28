# compile a built submission's extension only (no GPU work): python scratch/pp/build_ext.py <module.py>
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
t0 = time.time(); M._get_ext(); print(f"built in {time.time() - t0:.0f}s", flush=True)
