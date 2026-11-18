# Build a submission's load_inline extension without touching the GPU: python precompile.py final.py|tierA.py
import importlib.util, os, sys, time
f = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1])
spec = importlib.util.spec_from_file_location("m", f); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
t = time.time(); m._module(); print(sys.argv[1], "built in", round(time.time() - t, 1), "s", flush=True)
