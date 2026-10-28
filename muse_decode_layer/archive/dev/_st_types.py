import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch, fcntl
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("L", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
tot = 0
for k, v in st.items():
    if torch.is_tensor(v):
        tot += v.numel() * v.element_size()
    else:
        print(k, type(v).__name__, (str(v)[:80] if not isinstance(v, (list, tuple, dict)) else f"len {len(v)} first {type(v[0]).__name__ if isinstance(v,(list,tuple)) and len(v) else ''}"))
print("tensor bytes", tot / 1e9, "GB")
