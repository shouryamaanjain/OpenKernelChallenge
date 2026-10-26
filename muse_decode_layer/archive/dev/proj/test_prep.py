import sys, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_decode_layer/sub_v117.py"); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
import reference as R
dev = "cuda"
W = R.generate_weights(0, device=dev)
orig = lay._pj_tune
def dbg_tune(st, w):
    x = torch.randn(1, 8192, device=dev).to(torch.bfloat16)
    ref = x.double() @ w.double().t()
    for ch in (("sk16", 8, 2, 4, 16), ("sk18", 4)):
        out = torch.empty(1, 2304, device=dev, dtype=torch.bfloat16)
        import ctypes
        cudart = ctypes.CDLL("libcudart.so")
        cudart.cudaGetLastError.restype = ctypes.c_int
        e0 = cudart.cudaGetLastError()
        lay._pj_run(st, ch, x, out)
        e1 = cudart.cudaGetLastError()
        torch.cuda.synchronize()
        print("launch err", e0, e1, flush=True)
        print("dbg", ch, float((out.double() - ref).norm() / ref.norm()), out.float().abs().max().item(), flush=True)
    print("units", st["pj_units"].shape, st["pj_units"].dtype, st["pj_units"].is_contiguous(), "base", st["pj_base"], flush=True)
    return orig(st, w)
lay._pj_tune = dbg_tune
st = lay.prepare(W)
print("choice", st["pj_choice"])
