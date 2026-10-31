"""precompile both XMOE builds of a v313-style file (CSC and plain) and report whether prepare engaged CSC"""
import sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import run as H
import dev.run_judge  # noqa  (judge-like router seed)
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
xs = st["xmoe"]
print("xmoe sfx", xs["sfx"], "nw", len(xs["w"]), flush=True)
plain = tuple(d for d in xs["sfx"] if d not in ("-DOKC_CSC=1", "-DOKC_WDYN=1", "-DOKC_LFSS=1"))
L._X__ext(tuple(L._X__main_defines(plain)) + plain)
print("plain build ready", flush=True)
