import sys, importlib.util
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sfx = ("-DOKC_PRMTSC=1",)
base = tuple(m._X__main_defines(sfx)) + sfx
for extra in sys.argv[2:]:
    d = base + tuple(f for f in extra.split(",") if f)
    ext = m._X__ext(d)
    print("built", extra, flush=True)
