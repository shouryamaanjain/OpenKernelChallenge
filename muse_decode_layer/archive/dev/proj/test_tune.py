import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_v117.py"); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
import reference as R
dev = "cuda"
W = R.generate_weights(0, device=dev)
w = W["qkv_gate"].contiguous()
st = {}
lay._pj_prepare(st, w)
lay._proj_mod()
# order variants
x = torch.randn(1, 8192, device=dev).to(torch.bfloat16)
ref = x.double() @ w.double().t()
def run(ch):
    out = torch.empty(1, 2304, device=dev, dtype=torch.bfloat16)
    lay._pj_run(st, ch, x, out); torch.cuda.synchronize()
    return float((out.double() - ref).norm() / ref.norm())
print("sk16 first:", run(("sk16", 8, 2, 4, 16)))
print("sk18:", run(("sk18", 4)))
print("sk16 after sk18:", run(("sk16", 8, 2, 4, 16)))
out = torch.empty(1, 2304, device=dev, dtype=torch.bfloat16)
g = torch.cuda.CUDAGraph()
s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s_):
    lay._pj_run(st, ("sk18", 4), x, out)
torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
with torch.cuda.graph(g):
    lay._pj_run(st, ("sk18", 4), x, out)
print("sk16 after sk18 graph:", run(("sk16", 8, 2, 4, 16)))
g.replay(); torch.cuda.synchronize()
print("sk16 after sk18 replay:", run(("sk16", 8, 2, 4, 16)))
