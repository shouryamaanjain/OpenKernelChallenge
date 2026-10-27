"""qkv rd (VE) vs the sk/mk path vs an fp32 reference, T = 1..16 (and 32): python qrd_eq.py layer.py"""
import os, sys, importlib.util, fcntl, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
t0 = time.time()
st = L.prepare(w)
print(f"prepare {time.time() - t0:.1f} s", flush=True)
W = w["qkv_gate"].float()
gen = torch.Generator(device=dev).manual_seed(11)
worst = 0.0
for T in (1, 2, 3, 5, 7, 8, 9, 12, 15, 16, 32):
    x = torch.randn((T, 8192), generator=gen, device=dev)
    x[:, :8] *= 30.0   # a few outlier channels
    x = x.to(torch.bfloat16)
    refo = x.float() @ W.t()
    o_pj = torch.empty((T, 2304), device=dev, dtype=torch.bfloat16)
    L._pj_qkv(st, x, o_pj)
    if T <= 16:
        o_rd = torch.empty((T, 2304), device=dev, dtype=torch.bfloat16)
        L._uk_qkv(st, x, o_rd)
    else:
        o_rd = o_pj
    torch.cuda.synchronize()
    def rel(a):
        return ((a.float() - refo).norm() / refo.norm()).item()
    d = (o_rd.float() - o_pj.float()).abs().max().item()
    same = torch.equal(o_rd, o_pj)
    worst = max(worst, rel(o_rd))
    print(f"T={T:3d} rel_err rd {rel(o_rd):.3e} pj {rel(o_pj):.3e} | max|rd-pj| {d:.3e} bitequal {same}", flush=True)
print("worst rd rel err", worst)
