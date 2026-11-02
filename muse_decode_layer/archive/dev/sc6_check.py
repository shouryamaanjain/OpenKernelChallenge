import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch, fcntl
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("sub", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    st = m.prepare(w)
print("SC6ON", getattr(m, "_SC6ON", None), "mw1", tuple(st["mw1"].shape), "mw2", tuple(st["mw2"].shape), "mw2q", tuple(st["mw2q"].shape))
