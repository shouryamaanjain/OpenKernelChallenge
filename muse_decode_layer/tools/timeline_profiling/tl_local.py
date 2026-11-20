"""Local timeline: python tl_local.py instrumented_sub.py  (env TL_SHAPES=d1s,d32s,... ; MUSE_* knobs)"""
import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("tlsub", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import fcntl
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    m.prepare(w)
