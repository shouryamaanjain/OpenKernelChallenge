"""moe8 per-stage clock64 trace of one consumer warp (M8F slots, unit M8_TRK): python m8_stage.py layer.py CASE MOD "FLAGS"
prints, per traced slot pair, median cycles over CTAs: W13 stage i wait / compute, W2 xch wait, W2 stage wait / compute."""
import os, sys, importlib.util, importlib, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
case, modn, fl = sys.argv[2], sys.argv[3], sys.argv[4].split()
mod = importlib.import_module(modn)
dev = "cuda"
tag = "stg_" + modn + "".join(ch for ch in "".join(fl) if ch.isalnum())
src_ = mod.MOE8_SRC.replace("if (kk < 16) M8T(32 + kk);", "")   # those M8T slots would overwrite the M8F ones
assert src_ != mod.MOE8_SRC
m = load_inline(tag, cpp_sources=mod.MOE8_CPP, cuda_sources=src_, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE"] + fl, verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = mod.w2_quads(st["mw2"])
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev); E0i = torch.zeros(4, device=dev, dtype=torch.int32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
allcases = {"d1e2": (1, [[3, 17]]), "d1e3": (1, [[3, 17, 25]]),
            "v1e7": (8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]])}
T, sets = allcases[case]
ids = torch.empty((T, 8), dtype=torch.int32)
for t in range(T):
    loc = list(sets[t])
    rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
    ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
ids = ids.to(dev)
x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
def run8():
    m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts, E0i)
    m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)
s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s_):
    run8(); run8()
torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    run8()
tr = torch.zeros(264 * 64, dtype=torch.int64)
m.moe8_trace(tr)
pairs = [("W13 s0 wait", 0, 1), ("W13 s0 comp", 1, 2), ("W13 s1 wait", 2, 3), ("W13 s1 comp", 3, 4), ("W13 s2 wait", 4, 5),
         ("W13 s2 comp", 5, 6), ("W13 s3 wait", 6, 7), ("W13 s3 comp", 7, 8), ("W13->W2", 8, 13), ("W2 xch wait", 13, 14),
         ("W2 pre", 14, 15), ("W2 h0 wait", 15, 16), ("W2 h0 comp", 16, 17), ("W2 gap", 17, 18), ("W2 h1 wait", 18, 19),
         ("W2 h1 comp", 19, 20), ("W2 -> end", 20, 21)]
acc = {p[0]: [] for p in pairs}
tot = []
for r in range(20):
    flush.sum(); torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    m.moe8_trace(tr)
    v = tr.view(264, 64)[:G, 32:56].double()
    for nm, a, b in pairs:
        ok = (v[:, a] > 0) & (v[:, b] > 0)
        if ok.any():
            acc[nm].append((v[ok, b] - v[ok, a]).median().item())
    ok = (v[:, 0] > 0) & (v[:, 21] > 0)
    if ok.any():
        tot.append((v[ok, 21] - v[ok, 0]).median().item())
print(f"{case} {modn} {' '.join(fl)}: unit total {statistics.median(tot):.0f} cyc" if tot else "no unit total")
for nm, _, _ in pairs:
    if acc[nm]:
        print(f"  {nm:12s} {statistics.median(acc[nm]):8.0f}")
