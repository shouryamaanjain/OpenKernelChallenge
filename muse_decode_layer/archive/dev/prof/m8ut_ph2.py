"""phase stamps of moe8 with the fused T = 1 tail (dev/moe8_src_ut.py, -DM8_TRACE): python m8ut_ph.py layer.py CASE
slots: 0 entry, 1 PDL wait, 48 first data, 59 loop end, 60 after cluster_sync, 56 after the grid barrier, 57 after the
unpooler tiles, 58 boundary done (last CTA)."""
import os, sys, importlib.util, importlib, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
mod = importlib.import_module("moe8_src_ut")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
case = sys.argv[2]
dev = "cuda"
hdr = "#define M8_NCW 16\n#define M8_NSLOT 3\n#define M8_NOFUSED\n"
m = load_inline("m8ut_ph" + os.environ.get("XT", ""), cpp_sources=mod.MOE8_CPP, cuda_sources=hdr + mod.MOE8_SRC, functions=["moe8_run", "moe8_run_t", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"] + os.environ.get("XF", "").split(), verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev); E0i = torch.zeros(4, device=dev, dtype=torch.int32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
sets = {"d1e2": [3, 17], "d1e3": [3, 17, 25]}[case]
rest = torch.randperm(224, generator=torch.Generator().manual_seed(0)).tolist()[: 8 - len(sets)]
ids = torch.tensor([sets + [32 + v for v in rest]], dtype=torch.int32, device=dev)
x = torch.randn((1, 4096), generator=gen, device=dev).to(torch.bfloat16)
wts = torch.rand((1, 8), generator=gen, device=dev) + 0.1
z = st["m8z"]; z.zero_()
s1 = torch.randn((1, 8192), generator=gen, device=dev)
s2 = torch.empty((1, 8192), device=dev); hid = torch.empty((1, 8192), device=dev, dtype=torch.bfloat16)
zb = torch.zeros(64, device=dev)
ut = [st["unpooler_t"], st["ucY"], st["ucss"], st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, zb, st["m8ubar"], wts]
def run8():
    m.moe8_run_t(x, ids, ls_t, st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts, E0i, ut, st["post_w32"])
s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s_):
    run8(); run8()
torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    run8()
tr = torch.zeros(264 * 64, dtype=torch.int64)
m.moe8_trace(tr)
names = {0: "entry", 1: "after PDL wait", 48: "C: first stage data", 59: "C: loop end", 60: "after cluster_sync", 50: "last CTA known",
         56: "after grid barrier", 57: "after unpooler tiles", 58: "boundary done (last CTA)"}
acc = {k: ([], []) for k in names}
accb = []
evs = []
for r in range(20):
    (flush[:1024].sum() if os.environ.get("NOFL") else flush.sum()); torch.cuda.synchronize()
    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
    evs.append(a_.elapsed_time(b_) * 1e3)
    m.moe8_trace(tr)
    v = tr.view(264, 64).double()
    e0 = v[:G, 0]; t0 = e0[e0 > 0].min()
    for sl in names:
        col = v[:G, sl]; col = col[col > 0]
        if len(col) == 0: continue
        d = (col - t0) / 1000.0
        acc[sl][0].append(d.median().item()); acc[sl][1].append(d.max().item())
    bs = v[263, :5]
    if (bs > 0).all():
        accb.append([((bs[i] - t0) / 1000.0).item() for i in range(5)])
print(f"{case}: event {statistics.median(evs):.2f} us")
for sl in [0, 1, 48, 59, 60, 56, 57, 50, 58]:
    md, mx = acc[sl]
    if md: print(f"  {names[sl]:26s} med {statistics.median(md):6.2f}  max {statistics.median(mx):6.2f}")
if accb:
    import statistics as S2
    print("  boundary stamps (last CTA):", " ".join(f"{S2.median([a[i] for a in accb]):.2f}" for i in range(5)))
