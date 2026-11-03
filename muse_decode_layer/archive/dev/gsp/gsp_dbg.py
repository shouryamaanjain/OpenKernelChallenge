import os, sys, importlib.util, torch, ctypes
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("gs", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
ptr = m._uk_mod().uk_sig_ptr()
cud = ctypes.CDLL("libcudart.so")
def rd():
    buf = torch.zeros(4, dtype=torch.int32)
    torch.cuda.synchronize()
    cud.cudaMemcpy(ctypes.c_void_p(buf.data_ptr()), ctypes.c_void_p(ptr), ctypes.c_size_t(16), ctypes.c_int(2))
    return buf.tolist()
print("sig before", rd(), flush=True)
d = ref.generate_input(batch=1, ctx=80000, layer="sliding", seed=5, q_len=1, spread="fixed", dist="soft", page=1)
for i in range(3):
    out = m.kernel_fn(d, st)
    print("call", i, "sig [count, timeouts, last seen, -]", rd(), flush=True)
m._GSP = 0
out0 = m.kernel_fn(d, st); torch.cuda.synchronize()
m._GSP = 1
for i, nm in enumerate(("hid", "s2", "ids")):
    a, b = out[i].float(), out0[i].float()
    print(f"  {nm}: rel diff GSP vs off {((a - b).norm() / (b.norm() + 1e-12)).item():.3e}", flush=True)
