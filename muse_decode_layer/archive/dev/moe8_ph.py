"""moe8 per-call phase profile (globaltimer per CTA; M8_TRACE slots, see moe8_src.py M8T): python moe8_ph.py layer.py CASE
FLAGS...   env REPS (default 30), M8_MOD. Times in us after the earliest moe8 CTA entry of each launch (graph replay of
moe8 + moe8c, L2 flushed before each); per slot: median over launches of the median / max over the CTAs that wrote it."""
import os, sys, importlib.util, importlib, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
_m = importlib.import_module(os.environ.get("M8_MOD", "moe8_src"))
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
case, fl = sys.argv[2], sys.argv[3:]
dev = "cuda"
tag = "ph_" + os.environ.get("M8_MOD", "moe8_src") + "".join(ch for ch in "".join(fl) if ch.isalnum())
m = load_inline(tag, cpp_sources=_m.MOE8_CPP, cuda_sources=_m.MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"] + fl, verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = _m.w2_quads(st["mw2"])
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
E0i = torch.zeros(4, device=dev, dtype=torch.int32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
allcases = {"d1e2": (1, [[3, 17]]), "d1e3": (1, [[3, 17, 25]]), "d1e1": (1, [[9]]),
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
DYN = int(os.environ.get("DYN", "0"))
def run8():
    m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (DYN << 32), E0, E0, E0, E0, wts, E0i)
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
names = {0: "entry", 1: "after PDL wait", 2: "tables ready", 53: "cluster arrive done", 54: "P: after bar 6", 55: "P: policies made",
         51: "C: B loads issued", 52: "C: cluster wait done",
         49: "P: first TMA issued", 48: "C: first stage data", 59: "C: loop end", 60: "exit (cluster_sync)",
         61: "moe8c entry", 62: "moe8c after wait", 63: "moe8c end"}
for k in range(14):
    names[3 + 2 * k] = f"W13({k}) end"
    names[4 + 2 * k] = f"W2({k}) start"
for k in range(16):
    names[32 + k] = f"W2({k}) end"
order = [0, 1, 2, 53, 51, 52, 54, 55, 49, 48] + sum([[3 + 2 * k, 4 + 2 * k, 32 + k] for k in range(12)], []) + [59, 60, 61, 62, 63]
acc = {s: ([], []) for s in order}
evs, spans = [], []
for r in range(int(os.environ.get("REPS", "30"))):
    flush.sum(); torch.cuda.synchronize()
    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
    evs.append(a_.elapsed_time(b_) * 1e3)
    m.moe8_trace(tr)
    v = tr.view(264, 64).double()
    e0 = v[:G, 0]
    t0 = e0[e0 > 0].min()
    for sl in order:
        col = v[:T, sl] if sl >= 61 else v[:G, sl]
        col = col[col > 0]
        if len(col) == 0:
            continue
        d = (col - t0) / 1000.0
        acc[sl][0].append(d.median().item()); acc[sl][1].append(d.max().item())
    c63 = v[:T, 63]; spans.append(((c63[c63 > 0].max() - t0) / 1000.0).item() if (c63 > 0).any() else float("nan"))
print(f"{case} {' '.join(fl)}: event {statistics.median(evs):.2f} us, first moe8 entry -> last moe8c end {statistics.median(spans):.2f} us")
for sl in order:
    md, mx = acc[sl]
    if len(md) == 0:
        continue
    print(f"  {names[sl]:22s} med {statistics.median(md):6.2f}  max {statistics.median(mx):6.2f}  (n launches {len(md)})")
