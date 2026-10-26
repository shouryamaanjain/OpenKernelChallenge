"""moe8 hybrid mode (T <= 256, only experts with <= AMAX tokens): correctness vs fp64 on the A-class experts + timing.
python moeh_test.py [layer.py]  (inside the okc container)"""
import os, sys, importlib.util, fcntl, statistics, random
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
import nvfp4
from torch.utils.cpp_extension import load_inline
import importlib as _il; _m8m = _il.import_module(os.environ.get("M8_MOD", "moe8_src")); MOE8_SRC, MOE8_CPP, w2_quads = _m8m.MOE8_SRC, _m8m.MOE8_CPP, _m8m.w2_quads

LAYER = sys.argv[1] if len(sys.argv) > 1 else "/work/muse_decode_layer/sub_v167.py"
spec = importlib.util.spec_from_file_location("lay", LAYER)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
dev = "cuda"
AMAX = int(os.environ.get("AMAX", "8"))
NOLOAD = os.environ.get("NOLOAD", "0") == "1"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
M8FLAGS = os.environ.get("M8FLAGS", "-DM8_NCW=16 -DM8_NSLOT=3 -DM8_NOFUSED").split()
CAP = int(os.environ.get("CAP", "0"))
flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + M8FLAGS + (["-DM8_NOLOAD"] if NOLOAD else [])
m8 = load_inline("muse_moe8_h" + ("n" if NOLOAD else "") + "".join(ch for ch in "".join(M8FLAGS) if ch.isalnum()), cpp_sources=MOE8_CPP,
                 cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"], extra_cuda_cflags=flags, verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
G = torch.cuda.get_device_properties(dev).multi_processor_count
gen = torch.Generator(device=dev).manual_seed(5)
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
E0 = torch.empty(0, device=dev)
amask = torch.zeros((4,), dtype=torch.int32, device=dev)
z = torch.zeros((2048, 4096), dtype=torch.float32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
_deq = {}


def deq(e):
    if e not in _deq:
        _deq[e] = (nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).double(),
                   nvfp4.dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).double())
    return _deq[e]


def ref_moe(x, ids, wts, keep):
    out = torch.zeros((x.shape[0], 4096), dtype=torch.float64, device=dev)
    for t in range(x.shape[0]):
        for s in range(8):
            e = int(ids[t, s])
            if not (0 <= e < 32 and e in keep):
                continue
            W13, W2 = deq(e)
            h = W13 @ x[t].double()
            inter = (torch.nn.functional.silu(h[:4096]) * h[4096:]).to(torch.bfloat16).double()
            y = W2 @ inter
            y = y * (1.0 + w["post_expert_norm"].double())
            y = y * torch.rsqrt(y.pow(2).mean() + 1e-8)
            out[t] += float(wts[t, s]) * y
    return out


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


def sets_from_counts(T, counts, seed=3):
    rnd = random.Random(seed)
    sets = [[] for _ in range(T)]
    for i, n in enumerate(counts):
        e = (3 * i) % 32
        toks = sorted(range(T), key=lambda t: (len(sets[t]), rnd.random()))[:n]
        for t in toks:
            sets[t].append(e)
    return sets


def routing(T, local_sets):
    ids = torch.empty((T, 8), dtype=torch.int32)
    for t in range(T):
        loc = list(local_sets[t])
        rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
        ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
    return ids.to(dev)


cases = [("v16 like", 128, [56, 20, 16, 15, 14, 13, 10, 9, 6, 5, 5, 3, 3, 3, 2, 1]),
         ("v32 like", 256, [104, 39, 35, 34, 26, 22, 19, 18, 11, 9, 7, 5, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]),
         ("v32 b", 256, [134, 64, 42, 38, 27, 25, 18, 16, 6, 6, 5, 3, 2, 2, 2, 2, 1, 1, 1, 1]),
         ("T40 all A", 40, [8, 8, 7, 6, 5, 4, 3, 2, 1]),
         ("T33 no A", 33, [33, 20, 12]),
         ("T256 one A", 256, [200, 150, 100, 9, 1])]
if os.environ.get("CASES"):
    cases = [(c.split(":")[0], int(c.split(":")[1]), [int(v) for v in c.split(":")[2].split(",")]) for c in os.environ["CASES"].split(";")]
for name, T, counts in cases:
    sets = sets_from_counts(T, counts)
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    ids = routing(T, sets)
    wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    out8 = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
    keep = {(3 * i) % 32 for i, n in enumerate(counts) if n <= AMAX}
    na = sum(n for n in counts if n <= AMAX)

    def run8():
        m8.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (CAP << 16) | (AMAX << 24) | (int(os.environ.get("DYN", "0")) << 32), E0, E0, E0, E0, wts, amask)
        m8.moe8c_run(z, ids, ls_t, wts, st["post_w32"], out8, E0, E0, st["mgs2"], amask)
    run8(); torch.cuda.synchronize()
    am = int(amask[0]) & 0xFFFFFFFF
    am_ref = sum(1 << e for e in keep)
    zres = float(z.abs().max())
    if not NOLOAD:
        r = ref_moe(x, ids, wts, keep)
        rn = r.norm().item()
        err = ((out8.double() - r).norm() / rn).item() if rn > 0 else float(out8.double().norm())
    else:
        err = float("nan")
    t8 = timeit(run8)
    print(f"{name}: T={T} A experts {len(keep)} ({na} routes) amask {'ok' if am == am_ref else f'BAD {am:x} vs {am_ref:x}'} "
          f"z rest {zres:.1e} err {err:.2e} | moe8 hybrid {t8:.1f} us", flush=True)
