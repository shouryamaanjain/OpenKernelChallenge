"""Precompile v312's external-MoE builds for cost-table variants (no GPU lock; compile only)."""
import sys, importlib.util, threading
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
VARS = {"base": (), "steepA": ("-DOKC_WGSV=1",), "flatA": ("-DOKC_WGSV=2",), "steepB": ("-DOKC_WGSV=3",)}
sfx = ("-DOKC_PRMTSC=1",)
def build(name, extra):
    d = tuple(L._X_MAIN_DEFINES) + ("-DOKC_V312=1",) + extra + sfx   # no shared global (thread-safe)
    L._X__ext(d)
    print("built", name, d, flush=True)
ths = [threading.Thread(target=build, args=(k, v)) for k, v in VARS.items()]
for t in ths: t.start()
for t in ths: t.join()
