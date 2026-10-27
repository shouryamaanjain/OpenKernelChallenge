"""phase stamps of moe8 pmode (dev/moe8_src_p.py or _p8, -DM8_TRACE): python m8p_ph.py layer.py [module] [T]
slots (us after the first CTA entry): 0 entry, 1 PDL wait, 40 first pooler stage data, 41 last router tile (group 0),
42 last pooler stage data, 50 reducer: router partials out, 58 reducer: router counter complete, 47 tables done,
43 producer: pooler stages issued, 44 producer: tables seen, 45 first MoE stage issued, 46 producer past bar 11,
56 consumers + reducer done (bar 8), 57 after the grid barrier, 48 first MoE stage data, 59 loop end, 60 exit sync."""
import os, sys, importlib.util, importlib, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
modname = sys.argv[2] if len(sys.argv) > 2 else "moe8_src_p"
T = int(sys.argv[3]) if len(sys.argv) > 3 else 1
mod = importlib.import_module(modname)
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
hdr = "#define M8_NCW 16\n#define M8_NSLOT 3\n#define M8_NOFUSED\n"
xf = os.environ.get("XF", "").split()
m = load_inline("m8p_ph_" + modname + "".join(x.replace("-D", "_").replace("=", "") for x in xf), cpp_sources=mod.MOE8_CPP, cuda_sources=hdr + mod.MOE8_SRC,
                functions=["moe8_run_p", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", "-DM8_TRK=99"] + xf, verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
h = (torch.randn((T, 8192), generator=gen, device=dev) * 0.5).to(torch.bfloat16)
ids = torch.zeros((T, 8), dtype=torch.int32, device=dev); wts = torch.zeros((T, 8), dtype=torch.float32, device=dev)
pp = torch.zeros(2 * 8 * 4096, device=dev); lg = torch.zeros(2 * 8 * 256, device=dev)
pbar = torch.zeros(8, dtype=torch.int32, device=dev); ps = torch.zeros(16, device=dev)
p8 = "p8" in modname
def run8():
    a = [ids, wts, ls_t, st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], G, *st["pr_c"], h, pp, lg, st["router_bias"], st["g_preexp"], pbar]
    if p8: a.append(ps)
    a.append(int(os.environ.get("NEARLY", "2")))
    m.moe8_run_p(*a)
s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s_):
    run8(); run8()
torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    run8()
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
tr = torch.zeros(264 * 64, dtype=torch.int64)
m.moe8_trace(tr)
names = {0: "entry", 1: "after PDL wait", 40: "C: first pooler stage", 41: "C: last router tile (g0)", 50: "R: router partials out",
         58: "R: router counter done", 38: "R: logits loaded", 39: "R: routing done", 47: "R: tables done", 42: "C: last pooler stage", 43: "P: pooler stages issued",
         44: "P: tables seen", 45: "P: first MoE stage issued", 56: "C: bar 8 (pooler done)", 57: "C: after grid barrier",
         46: "P: past bar 11", 48: "C: first MoE stage data", 59: "C: loop end", 60: "exit sync"}
acc = {k: [] for k in names}
evs = []
for r in range(20):
    flush.sum(); torch.cuda.synchronize()
    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
    evs.append(a_.elapsed_time(b_) * 1e3)
    m.moe8_trace(tr)
    v = tr.view(264, 64).double()
    e0 = v[:G, 0]; t0 = e0[e0 > 0].min()
    for sl in names:
        col = v[:G, sl]; col = col[col > 0]
        if col.numel():
            acc[sl].append(((col - t0) / 1e3).tolist())
import statistics
print(f"T={T} {modname}: event med {statistics.median(evs):.2f} us; ids {ids[0].tolist()}")
for sl, nm in sorted(names.items(), key=lambda kv: statistics.median([statistics.median(x) for x in acc[kv[0]]]) if acc[kv[0]] else 1e9):
    if not acc[sl]: continue
    med = statistics.median([statistics.median(x) for x in acc[sl]]); mx = statistics.median([max(x) for x in acc[sl]])
    mn = statistics.median([min(x) for x in acc[sl]])
    print(f"  {nm:28s} min {mn:6.2f}  med {med:6.2f}  max {mx:6.2f}")
