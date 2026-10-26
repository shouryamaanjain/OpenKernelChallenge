"""moe8 stress: many launches over random routings (T = 1..8), plain and NOLOAD builds; checks for hangs and that z
returns to zero after the combine. python moe8_stress.py layer.py N"""
import os, sys, importlib.util, fcntl, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
import importlib as _il; _m8m = _il.import_module(os.environ.get("M8_MOD", "moe8_src")); MOE8_SRC, MOE8_CPP, w2_quads = _m8m.MOE8_SRC, _m8m.MOE8_CPP, _m8m.w2_quads

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
N = int(sys.argv[2])
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
mods = {name: load_inline("muse_moe8s_" + name, cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + fl, verbose=False)
        for name, fl in (("plain", []), ("noload", ["-DM8_NOLOAD"]))}
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
g = torch.Generator().manual_seed(1)
t0 = time.time()
for it in range(N):
    T = int(torch.randint(1, 33, (1,), generator=g)) if it % 2 else int(torch.randint(1, 9, (1,), generator=g))
    ids = torch.stack([torch.randperm(256, generator=g)[:8] for _ in range(T)]).to(torch.int32)
    # bias toward local experts (0..31) so units vary: replace some slots with hot local experts
    hot = torch.randint(0, 32, (4,), generator=g)
    for t in range(T):
        k = int(torch.randint(0, 5, (1,), generator=g))
        cand = [int(v) for v in hot[:k]]
        row = [v for v in ids[t].tolist() if v not in cand][: 8 - len(cand)] + cand
        ids[t] = torch.tensor(row, dtype=torch.int32)
    ids = ids.to(dev)
    x = torch.randn((T, 4096), device=dev).to(torch.bfloat16)
    wts = torch.rand((T, 8), device=dev)
    out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    for name, m in mods.items():
        m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts)
        m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out, E0, E0, st["mgs2"])
    if it % 200 == 0:
        torch.cuda.synchronize()
        print(f"it {it} ok, z max {z.abs().max().item():.3g}, {time.time() - t0:.0f}s", flush=True)
torch.cuda.synchronize()
print("done", N, "z max", z.abs().max().item())
