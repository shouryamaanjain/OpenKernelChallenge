"""Eager run then graph capture of one shape, with CUDA_LAUNCH_BLOCKING-friendly error reporting.
python cap_debug.py layer.py batch layer q_len"""
import os, sys, importlib.util, fcntl, traceback
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
import dev.run_judge  # noqa: F401
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
bs, layer, ql = int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
case = {"batch": bs, "ctx": 80000, "layer": layer, "page": 1, "dist": "soft", "q_len": ql}
if bs > 1:
    case["spread"] = "agentic"
data = H.gen(ref, case, w, 12345)
o = L.kernel_fn(data, st); torch.cuda.synchronize()
print("eager ok", H.check(ref, data, o, w), flush=True)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    L.kernel_fn(data, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        L.kernel_fn(data, st)
    print("capture ok", flush=True)
except Exception:
    traceback.print_exc()
