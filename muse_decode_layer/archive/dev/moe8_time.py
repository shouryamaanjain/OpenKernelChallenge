"""moe8 A/B timing (CUDA graph replays, L2 flushed before each): python moe8_time.py layer.py "MOD|FLAGS" "MOD|FLAGS" ...
MOD = source module (moe8_src, moe8_src_pre_ovh, ...), FLAGS = space-separated nvcc flags. env CASES (comma-separated
names from the list below), ROUNDS (interleaved rounds, default 5), REPS (replays per round, default 20), DYN."""
import os, sys, importlib.util, importlib, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
cfgs = []
for a in sys.argv[2:]:
    mod, fl = a.split("|")
    src = importlib.import_module(mod)
    fls = fl.split()
    tag = "t_" + mod + "".join(ch for ch in "".join(fls) if ch.isalnum())
    sl = None
    if fls and fls[-1].startswith("SLICES="):   # trailing pseudo-flag: moe8c_slices(n) for this config
        sl = int(fls.pop()[7:])
    m = load_inline(tag.split("SLICES")[0], cpp_sources=src.MOE8_CPP, cuda_sources=src.MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8c_slices"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + fls, verbose=False)
    cfgs.append((a, m, src.w2_quads, sl))
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = cfgs[0][2](st["mw2"])
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
E0i = torch.zeros(4, device=dev, dtype=torch.int32)
DYN = int(os.environ.get("DYN", "0"))
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
allcases = {"d1e2": (1, [[3, 17]]), "d1e3": (1, [[3, 17, 25]]), "d1e1": (1, [[9]]),
            "v1e7": (8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]]),
            "v1e5": (8, [[1, 4], [4], [7], [1], [12], [4], [7], [12, 1]]),
            "d8hot": (8, [[5, 1], [5], [5, 2, 3], [5], [5, 9], [5], [5, 30, 31], [5, 0, 1, 2, 3, 4, 6, 7]])}
names = os.environ.get("CASES", "d1e2,d1e3,v1e7").split(",")
ROUNDS, REPS = int(os.environ.get("ROUNDS", "5")), int(os.environ.get("REPS", "20"))
def routing(T, local_sets):
    ids = torch.empty((T, 8), dtype=torch.int32)
    for t in range(T):
        loc = list(local_sets[t])
        rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
        ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
    return ids.to(dev)
res = {}
for nm in names:
    T, sets = allcases[nm]
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    ids = routing(T, sets)
    wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    graphs = []
    for a, m, _, sl in cfgs:
        def run8(m=m, sl=sl):
            m.moe8c_slices(sl if sl is not None else 1)
            m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (DYN << 32), E0, E0, E0, E0, wts, E0i)
            m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            run8(); run8()
        torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run8()
        graphs.append(g)
    ts = [[] for _ in cfgs]
    for r in range(ROUNDS):
        for ci, g in enumerate(graphs):
            for i in range(REPS):
                flush.sum()
                a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
                ts[ci].append(a_.elapsed_time(b_) * 1e3)
    meds = [statistics.median(t) for t in ts]
    print(f"{nm:6s} " + " | ".join(f"{md:7.2f} us ({md / meds[0]:.3f})" for md in meds), flush=True)
print("configs:", " || ".join(a for a, _, _, _ in cfgs))
