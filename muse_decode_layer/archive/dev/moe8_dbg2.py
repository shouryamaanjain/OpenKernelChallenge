"""moe8 correctness + timing vs the layer's moe path. python moe8_test.py [layer.py]  (inside the okc container)"""
import os, sys, importlib.util, fcntl, time, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
import nvfp4
from torch.utils.cpp_extension import load_inline
from moe8_src import MOE8_SRC, MOE8_CPP, w2_quads

LAYER = sys.argv[1] if len(sys.argv) > 1 else "/work/muse_decode_layer/sub_v155.py"
spec = importlib.util.spec_from_file_location("lay", LAYER)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
m8 = load_inline("muse_moe8_dbg" + "".join(c for c in "".join(sys.argv[4:]) if c.isalnum()), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"] + sys.argv[4:], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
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



def sets_from_counts(T, counts, seed=3):
    import random
    rnd = random.Random(seed)
    sets = [[] for _ in range(T)]
    for i, n in enumerate(counts):
        e = (3 * i) % 32
        toks = sorted(range(T), key=lambda t: (len(sets[t]), rnd.random()))[:n]
        for t in toks:
            sets[t].append(e)
    return sets
T = int(sys.argv[2]); counts = [int(v) for v in sys.argv[3].split(",")]
sets = sets_from_counts(T, counts)
x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
ids = routing(T, sets)
wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
z = torch.zeros((256, 4096), dtype=torch.float32, device=dev)
# fp64 per-route W2 outputs (pre-norm) for comparison with z * gs2
zr = {}
for t in range(T):
    for s_ in range(8):
        e = int(ids[t, s_])
        if e >= 32: continue
        W13 = nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).double()
        W2 = nvfp4.dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).double()
        h = W13 @ x[t].double()
        inter = (torch.nn.functional.silu(h[:4096]) * h[4096:]).to(torch.bfloat16).double()
        zr[t * 8 + s_] = (W2 @ inter, e)
for rep in range(3):
    m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G, E0, E0, E0, E0, wts)
    torch.cuda.synchronize()
    bad = []
    for r, (y, e) in zr.items():
        got = z[r].double() * float(st["mgs2"][e])
        err = ((got - y).norm() / y.norm()).item()
        if err > 5e-3: bad.append((r // 8, r % 8, e, round(err, 4)))
    print("rep", rep, "bad routes (tok, slot, expert, err):", bad[:20], "of", len(zr), flush=True)
    z.zero_()
