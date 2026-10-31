import sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import run as H
import dev.run_judge  # noqa  (judge-like router seed)
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
L._xs_probe = lambda st: print("xs probe skipped (precompile)", flush=True)
L.prepare(w)
print("precompiled", flush=True)
