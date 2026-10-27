"""moe8 repeated-launch correctness (races): python moe8_rep.py layer.py FLAGS...; env REPS (default 30), CASES (names, comma-separated substrings)"""
import os, sys, importlib.util, fcntl, time, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
import nvfp4
from torch.utils.cpp_extension import load_inline
import importlib as _il; _m8m = _il.import_module(os.environ.get("M8_MOD", "moe8_src")); MOE8_SRC, MOE8_CPP, w2_quads = _m8m.MOE8_SRC, _m8m.MOE8_CPP, _m8m.w2_quads

LAYER = sys.argv[1] if len(sys.argv) > 1 else "/work/muse_decode_layer/sub_v155.py"
spec = importlib.util.spec_from_file_location("lay", LAYER)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
m8 = load_inline("muse_moe8_rep" + os.environ.get("M8_MOD", "") + "".join(ch for ch in "".join(sys.argv[2:]) if ch.isalnum()), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8c_slices"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"] + sys.argv[2:], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
if os.environ.get("SLICES") is not None:
    m8.moe8c_slices(int(os.environ["SLICES"]))
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
print("w2q", tuple(w2q.shape), flush=True)
z = torch.zeros((64, 4096), dtype=torch.float32, device=dev)
cnt = torch.zeros((4,), dtype=torch.int32, device=dev)
G = torch.cuda.get_device_properties(dev).multi_processor_count
gen = torch.Generator(device=dev).manual_seed(5)


def ref_moe(x, ids, wts, ls):
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float64, device=dev)
    for t in range(x.shape[0]):
        for s in range(8):
            e = int(ids[t, s]) - ls
            if not 0 <= e < 32:
                continue
            W13 = nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).double()
            W2 = nvfp4.dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).double()
            h = W13 @ x[t].double()
            inter = (torch.nn.functional.silu(h[:4096]) * h[4096:]).to(torch.bfloat16).double()
            y = W2 @ inter
            y = y * (1.0 + w["post_expert_norm"].double())
            y = y * torch.rsqrt(y.pow(2).mean() + 1e-8)
            out[t] += float(wts[t, s]) * y
    return out


ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
E0i = torch.zeros(4, device=dev, dtype=torch.int32)   # amask / dynamic-tail pool counters (zero at rest)
DYN = int(os.environ.get("DYN", "0"))
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)


def timeit(fn, reps=20):
    g = torch.cuda.CUDAGraph()
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for i in range(reps):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)


def routing(T, local_sets):
    """ids [T, 8]: token t's local experts local_sets[t] (< 32), the rest non-local (>= 32), all distinct per token"""
    ids = torch.empty((T, 8), dtype=torch.int32)
    for t in range(T):
        loc = list(local_sets[t])
        rest = [v for v in torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()][: 8 - len(loc)]
        ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
    return ids.to(dev)


cases = [("d1 E=2", 1, [[3, 17]]), ("d1 E=3", 1, [[3, 17, 25]]), ("d1 E=1", 1, [[9]]),
         ("v1 E=7", 8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]]),
         ("d8 hot", 8, [[5, 1], [5], [5, 2, 3], [5], [5, 9], [5], [5, 30, 31], [5, 0, 1, 2, 3, 4, 6, 7]]),
         ("d16 like", 16, "12,4,4,3,2,2,1"), ("d32 like", 32, "23,7,5,4,4,3,2,1,1,1"), ("d32 max", 32, "32,32,9,3")]


def sets_from_counts(T, counts, seed=3):
    """per-token local expert lists with the given per-expert token counts (experts 0, 3, 6, ...)"""
    import random
    rnd = random.Random(seed)
    sets = [[] for _ in range(T)]
    for i, n in enumerate(counts):
        e = (3 * i) % 32
        toks = sorted(range(T), key=lambda t: (len(sets[t]), rnd.random()))[:n]
        for t in toks:
            sets[t].append(e)
    return sets
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
for name, T, sets in cases:
    if isinstance(sets, str):
        sets = sets_from_counts(T, [int(v) for v in sets.split(",")])
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    ids = routing(T, sets)
    wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    outs = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)

    def run8():
        m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (int(os.environ.get("CAP", "0")) << 16) | (DYN << 32), E0, E0, E0, E0, wts, E0i)
        m8.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], E0)

    def runs():
        L._moe_mod().moe_forward(x, ids, wts, ls_t, st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                                 st["minter"], st["mzbuf"], outs, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"],
                                 L._MOERR, wts, st["router_bias"], 0, st["mss"], L._NOZERO[0], 0, 1, 0, 0, 0)
    if L._NOZERO[0] is None:
        L._NOZERO[0] = torch.empty(0, device=dev, dtype=torch.float32)
    sel = os.environ.get("CASES")
    if sel and not any(c in name for c in sel.split(",")):
        continue
    r = ref_moe(x, ids, wts, 0)
    errs = []
    for rep in range(int(os.environ.get("REPS", "30"))):
        run8()
        torch.cuda.synchronize()
        errs.append(((out8.double() - r).norm() / r.norm()).item())
        if errs[-1] > 2.5e-3 and os.environ.get("DIAG"):
            pt = ((out8.double() - r).norm(dim=1) / r.norm(dim=1)).tolist()
            print("  bad rep", rep, "per-token err:", " ".join(f"{v:.0e}" for v in pt), flush=True)
            if not hasattr(run8, "shown"):
                run8.shown = 1
                for e_ in range(32):
                    toks = [t for t in range(T) if e_ in [int(v) for v in ids[t].tolist()]]
                    if toks: print("   expert", e_, "tokens", toks, flush=True)
    bad = sum(1 for e in errs if e > 2.5e-3)
    print(f"{name}: {len(errs)} reps, err min {min(errs):.2e} max {max(errs):.2e}, bad {bad}", flush=True)
