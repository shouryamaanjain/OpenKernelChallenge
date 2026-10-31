"""One nearby shape, eager kernel_fn (env CUDA_LAUNCH_BLOCKING=1 to find the faulting kernel).
usage: python dev/_one_nearby.py layer.py bs layer q_len [ctx] [knobs as K=V,...]"""
import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
bs, layer, ql = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
ctx = int(sys.argv[5]) if len(sys.argv) > 5 else 80000
if len(sys.argv) > 6:
    for kv in sys.argv[6].split(","):
        k, v = kv.split("="); setattr(L, k, type(getattr(L, k))(v)); print("knob", k, getattr(L, k))
st = L.prepare(w)
case = {"batch": bs, "ctx": ctx, "layer": layer, "page": 1, "dist": "soft", "q_len": ql}
if bs > 1:
    case["spread"] = "agentic"
data = H.gen(ref, case, w, 12345)
o = L.kernel_fn(data, st)
torch.cuda.synchronize()
print("eager ok", H.check(ref, data, o, w), flush=True)
g, o2 = H.capture(lambda d: L.kernel_fn(d, st), data)
g.replay(); torch.cuda.synchronize()
print("graph ok", H.check(ref, data, o2, w), flush=True)
