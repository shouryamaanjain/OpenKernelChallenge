# Time the extension build (load_inline compile) of a submission module: python scratch/runs31/ctime_build.py <sub.py>
import importlib.util, sys, time
t = time.time()
spec = importlib.util.spec_from_file_location("m", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m._get_ext()
print("compile s", round(time.time() - t, 1), flush=True)
