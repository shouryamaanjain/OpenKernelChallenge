import os, sys, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
for spec_ in sys.argv[2].split(";"):
    B, Lq, layer, ctx = spec_.split(",")
    case = {"batch": int(B), "ctx": int(ctx), "layer": layer, "q_len": int(Lq), "page": 1, "spread": "agentic", "dist": "soft"}
    try:
        data = H.gen(ref, {**case, "seed": 1234}, w, 1234)
        out = L.kernel_fn(data, st); torch.cuda.synchronize()
        print(spec_, H.check(ref, data, out, w)[0], flush=True)
    except Exception as e:
        print(spec_, "ERROR", type(e).__name__, str(e)[:120], flush=True)
