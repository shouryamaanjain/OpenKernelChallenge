import os, sys, importlib.util, torch, ctypes
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("gs", sys.argv[1])
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import fcntl
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = m.prepare(w)
uk = m._uk_mod()
ptr = uk.uk_sig_ptr()
sig = torch.cuda.IntTensor(1)
def read_sig():
    import ctypes
    buf = torch.zeros(1, dtype=torch.int32)
    torch.cuda.synchronize()
    cud = ctypes.CDLL("libcudart.so")
    cud.cudaMemcpy(ctypes.c_void_p(buf.data_ptr()), ctypes.c_void_p(ptr), ctypes.c_size_t(4), ctypes.c_int(2))
    return int(buf.item())
x = torch.randn(1, 8192, device="cuda").to(torch.bfloat16)
qkv = torch.zeros(1, 2304, device="cuda", dtype=torch.bfloat16)
MT, ST, WK, CS, code = m._QRD_CFG[8]
code |= 1 << 53
print("sig before", read_sig(), flush=True)
for flags in (0x2, 0xB):
    uk.uk_set_carve(m._QCARVE)
    uk.rd_run(st["uk_qg8_units"], x, qkv[:, 1280:], st["uk_qg8_esc"], st["uk_qg_KB"], st["uk_qg_base"] | (flags << 32), MT, ST, WK, CS, 1, code)
    uk.uk_set_carve(-1)
    torch.cuda.synchronize()
    print("flags", hex(flags), "sig after", read_sig(), flush=True)
ref_g = (x.float() @ w["qkv_gate"][1280:].float().T)
print("g rel err", ((qkv[:, 1280:].float() - ref_g).norm() / ref_g.norm()).item())
