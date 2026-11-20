"""moe8 per-stage cycle profile (the LAYER's moe8 source): python m8stage.py layer.py CASE [TRK] [extra nvcc flags]
Builds the layer's MOE8_SRC with -DM8_TRACE and the M8F stamps redirected to their own array (clock64 per CTA), for the
consumer warp 0, a consumer warp on SMSP 1 (5), the producer (16) and the reducer (17); env NOLOAD=1 adds -DM8_NOLOAD
(no weight traffic: pure compute + sync). Prints, for unit TRK (default 3) of every CTA, the median / p90 over CTAs and
replays of each segment in cycles: W13 stage i = (full wait, compute), W2 = XCH wait, per half (full wait, compute)."""
import os, sys, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
case = sys.argv[2]
trk = int(sys.argv[3]) if len(sys.argv) > 3 else 3
extra = sys.argv[4:]
dev = "cuda"
src = L.MOE8_SRC
old = "g_m8tr[blockIdx.x * 64 + 32 + (slot)] = (unsigned long long)clock64();"
assert src.count(old) == 1
src = src.replace(old, "g_m8f[blockIdx.x * 64 + (slot)] = (unsigned long long)clock64();")
anchor = "__device__ unsigned long long g_m8tr[264 * 64];"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "\n__device__ unsigned long long g_m8f[264 * 64];")
src += r"""
void moe8_ftrace(torch::Tensor out) {
  cudaMemcpyFromSymbol(out.data_ptr(), m8::g_m8f, sizeof(unsigned long long) * 264 * 64);
  static unsigned long long zeros[264 * 64];
  cudaMemcpyToSymbol(m8::g_m8f, zeros, sizeof(zeros));
}
"""
cpp = L.MOE8_CPP + "\nvoid moe8_ftrace(torch::Tensor out);\n"
nol = ["-DM8_NOLOAD"] if os.environ.get("NOLOAD") else []
WARPS = [int(v) for v in os.environ.get("WARPS", "0,5,16,17").split(",")]
mods = {}
for w_ in WARPS:
    tag = f"m8stg_{case}_{trk}_{w_}_{'nl' if nol else 'ld'}_" + "".join(ch for ch in "".join(extra) if ch.isalnum())
    mods[w_] = load_inline(tag, cpp_sources=cpp, cuda_sources=src, functions=["moe8_run", "moe8c_run", "moe8_ftrace", "moe8_trace"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE", f"-DM8_TRK={trk}",
                                              f"-DM8_TRW={w_}"] + nol + extra, verbose=False)
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = st["mw2q"]
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
E0i = torch.zeros(4, device=dev, dtype=torch.int32)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
allcases = {"d1e2": (1, [[3, 17]]), "d1e3": (1, [[3, 17, 25]]),
            "v1e7": (8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]]),
            "v1h": (8, [[1, 4], [1, 9], [1, 12], [1], [1, 20], [1, 30], [7], [3, 1]])}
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
tr = torch.zeros(264 * 64, dtype=torch.int64)
for w_, m in mods.items():
    def run8():
        m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (int(os.environ.get("WARM", "0")) << 40), E0, E0, E0, E0, wts, E0i)
        m.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        run8(); run8()
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run8()
    segs = {}
    evs = []
    for r in range(int(os.environ.get("REPS", "12"))):
        flush.sum(); torch.cuda.synchronize()
        a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
        evs.append(a_.elapsed_time(b_) * 1e3)
        m.moe8_ftrace(tr)
        v = tr.view(264, 64)[:G].tolist()
        for row in v:
            def d(a, b):
                return row[b] - row[a] if row[a] > 0 and row[b] > 0 else None
            if w_ < 16:
                pairs = {f"W13 s{i} wait": (2 * i, 2 * i + 1) for i in range(4)}
                pairs.update({f"W13 s{i} comp": (2 * i + 1, 2 * i + 2) for i in range(3)})
                pairs["W13 s3 comp+st"] = (7, 8)
                pairs["gap W13->W2"] = (8, 13)
                pairs["W2 XCH wait"] = (13, 14)
                pairs["W2 B load"] = (14, 15)
                for h in range(2):
                    pairs[f"W2 h{h} wait"] = (15 + 3 * h, 16 + 3 * h)
                    pairs[f"W2 h{h} comp"] = (16 + 3 * h, 17 + 3 * h)
                pairs["W2 end->iter end"] = (20, 21)
                pairs["iteration total"] = (0, 21)
            elif w_ == 17:
                pairs = {"R: PKB wait": (0, 22), "R: sums": (22, 23), "R: swiglu+IFR/FRE": (23, 24), "R: swap": (24, 25),
                         "R: total": (0, 25)}
            else:
                pairs = {}
            for nm, (a, b) in pairs.items():
                dv = d(a, b)
                if dv is not None:
                    segs.setdefault(nm, []).append(dv)
    print(f"== {case} unit {trk} warp {w_} {'NOLOAD' if nol else 'real'} warm {os.environ.get('WARM','0')} {' '.join(extra)}: event {statistics.median(evs):.2f} us")
    for nm, vals in segs.items():
        vals.sort()
        print(f"  {nm:20s} n {len(vals):4d}  med {vals[len(vals) // 2]:7d}  p90 {vals[int(len(vals) * 0.9)]:7d} cycles")
