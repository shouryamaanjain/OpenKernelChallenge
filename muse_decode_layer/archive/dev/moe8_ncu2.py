"""one moe8 config for ncu (current moe8_run signature): python moe8_ncu2.py layer.py CASE FLAGS...   (CASE d1|d1e3|v1)
env M8_MOD (source module, default moe8_src), DYN (dynamic tail %)"""
import os, sys, importlib.util, importlib
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
_m = importlib.import_module(os.environ.get("M8_MOD", "moe8_src")); MOE8_SRC, MOE8_CPP, w2_quads = _m.MOE8_SRC, _m.MOE8_CPP, _m.w2_quads

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
case = sys.argv[2]
fl = sys.argv[3:]
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
tag = "".join(c for c in "_".join(fl) if c.isalnum() or c == "_")[:60] + os.environ.get("M8_MOD", "moe8_src")
m = load_inline("muse_moe8n2_" + tag, cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + fl, verbose=False)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
z = torch.zeros((2048, 4096), dtype=torch.float32, device=dev)
amask = torch.zeros((4,), dtype=torch.int32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
E0 = torch.empty(0, device=dev)
sets = {"d1": [[3, 17]], "d1e3": [[3, 17, 25]], "v1": [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]]}[case]
T = len(sets)
ids = torch.empty((T, 8), dtype=torch.int32)
for t in range(T):
    loc = list(sets[t])
    rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
    ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
ids = ids.to(dev)
x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
torch.cuda.synchronize()
for i in range(3):
    m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (int(os.environ.get("DYN", "0")) << 32), E0, E0, E0, E0, wts, amask)
torch.cuda.synchronize()
print("done")
