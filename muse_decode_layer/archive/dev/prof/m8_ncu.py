"""moe8 alone, eager launches (for ncu): python m8_ncu.py layer.py CASE "FLAGS"  (module moe8_src; M8_MOD env)"""
import os, sys, importlib.util, importlib
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
mod = importlib.import_module(os.environ.get("M8_MOD", "moe8_src"))
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
case, fl = sys.argv[2], sys.argv[3].split()
dev = "cuda"
tag = "ncu_" + "".join(ch for ch in "".join(fl) if ch.isalnum())
m = load_inline(tag, cpp_sources=mod.MOE8_CPP, cuda_sources=mod.MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8c_slices"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + fl, verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
st = L.prepare(w)
w2q = mod.w2_quads(st["mw2"])
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
E0i = torch.zeros(4, device=dev, dtype=torch.int32)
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
torch.cuda.synchronize()
for i in range(4):
    m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts, E0i)
    m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)
torch.cuda.synchronize()
print("done")
