"""moe8 hang hunt: eager pairs, graph capture, replays, step by step."""
import os, sys, importlib.util, fcntl, time
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
from moe8_src import MOE8_SRC, MOE8_CPP, w2_quads
LAYER = sys.argv[1]
spec = importlib.util.spec_from_file_location("lay", LAYER)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
m8 = load_inline("muse_moe8_dev", cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
z = torch.zeros((64, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
x = torch.randn((1, 4096), device=dev).to(torch.bfloat16)
ids = torch.tensor([[3, 17, 40, 50, 60, 70, 80, 90]], dtype=torch.int32, device=dev)
wts = torch.rand((1, 8), device=dev) + 0.1
out8 = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
def step(msg, f):
    t0 = time.time(); f(); torch.cuda.synchronize(); print(f"{msg}: ok {time.time() - t0:.3f}s", flush=True)
step("moe8 alone", lambda: m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G))
step("moe8c alone", lambda: m8.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8))
step("moe8 + c", lambda: (m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G), m8.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8)))
step("moe8 x2 (no c)", lambda: (m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G), m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G)))
step("zero z", lambda: z.zero_())
def pair():
    m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G)
    m8.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8)
step("(moe8 + c) x2", lambda: (pair(), pair()))
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    pair()
print("captured", flush=True)
for i in range(3):
    step(f"replay {i}", g.replay)
