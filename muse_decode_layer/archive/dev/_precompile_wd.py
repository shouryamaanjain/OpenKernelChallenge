import sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
import threading
base = ("-DOKC_PRMTSC=1", "-DOKC_WDYN=1")
vs = [(16, 218), (16, 240), (8, 240)]
def go(d, f):
    sfx = base + (f"-DOKC_WDYND={d}", f"-DOKC_WDYNF={f}")
    L._X__ext(tuple(L._X__main_defines(sfx)) + sfx); print("built", d, f, flush=True)
ths = [threading.Thread(target=go, args=v) for v in vs]
[t.start() for t in ths]; [t.join() for t in ths]
