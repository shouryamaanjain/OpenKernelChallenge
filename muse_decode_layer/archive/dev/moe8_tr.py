"""moe8 trace timelines (M8_TRACE) for a build flag set: python moe8_tr.py layer.py FLAGS..."""
import os, sys, importlib.util, fcntl, statistics
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
import importlib as _il; _m8m = _il.import_module(os.environ.get("M8_MOD", "moe8_src")); MOE8_SRC, MOE8_CPP, w2_quads = _m8m.MOE8_SRC, _m8m.MOE8_CPP, _m8m.w2_quads

spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
fl = sys.argv[2:]
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
tag = "".join(c for c in "_".join(fl) if c.isalnum() or c == "_")[:60]
m = load_inline("muse_moe8t_" + tag, cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run", "moe8_trace"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DM8_TRACE"] + fl, verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)
w2q = w2_quads(st["mw2"])
z = torch.zeros((2048, 4096), dtype=torch.float32, device=dev)
amask = torch.zeros((4,), dtype=torch.int32, device=dev)
AMAX = int(os.environ.get("AMAX", "0"))
G = torch.cuda.get_device_properties(dev).multi_processor_count
ls_t = torch.tensor([0], dtype=torch.int32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(5)
E0 = torch.empty(0, device=dev)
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
cases = [("d1 E=2", 1, [[3, 17]]), ("v1 E=7", 8, [[1, 4], [4], [7, 9], [1], [12, 20], [4, 30], [9], [20, 1]])]
if os.environ.get("CASES"):
    cases = [(c.split(":")[0], int(c.split(":")[1]), sets_from_counts(int(c.split(":")[1]), [int(v) for v in c.split(":")[2].split(",")]))
             for c in os.environ["CASES"].split(";")]
elif os.environ.get("M8_CASES") == "big":
    cases = [("d16 like", 16, sets_from_counts(16, [12, 4, 4, 3, 2, 2, 1])), ("d16 noch", 16, sets_from_counts(16, [8, 4, 4, 3, 2, 2, 1])),
             ("d32 like", 32, sets_from_counts(32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]))]
for cname, T, sets in cases:
    ids = torch.empty((T, 8), dtype=torch.int32)
    for t in range(T):
        loc = list(sets[t])
        rest = torch.randperm(224, generator=torch.Generator().manual_seed(t)).tolist()[: 8 - len(loc)]
        ids[t] = torch.tensor(loc + [32 + v for v in rest], dtype=torch.int32)
    ids = ids.to(dev)
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    wts = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    fn = lambda: m.moe8_run(x, ids, ls_t, st["mw1"], w2q, st["mgs1"], st["mgs2"], z, G | (int(os.environ.get("M8_CAP", "0")) << 16) | (AMAX << 24) | (int(os.environ.get("DYN", "0")) << 32), E0, E0, E0, E0, wts, amask)
    fn(); fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for i in range(15):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    print(f"{cname} {' '.join(fl)}: {statistics.median(ts):.1f} us", flush=True)
    tr = torch.zeros(264 * 64, dtype=torch.int64)
    m.moe8_trace(tr)
    tr = tr.view(264, 64)[:G].double()
    t0 = tr[:, 0][tr[:, 0] > 0].min()
    names = {0: "start", 1: "wait", 2: "tables", 59: "loop end", 60: "combine", 61: "end"}
    if os.environ.get("FINE"):
        fn_ = ["w0", "s0", "w1", "s1", "w2", "s2", "w3", "s3", "pkArr", "A", "preRx", "Rx", "FRE", "preXCH", "XCH", "W2w0", "W2s0", "W2e0", "W2w1", "W2s1", "W2e1", "iterEnd", "R:pk", "R:sum", "R:fre", "R:xch"]
        base = tr[:, 32][tr[:, 32] > 0]
        if len(base):
            for i, nm in enumerate(fn_):
                col = tr[:, 32 + i]
                ok = (col > 0) & (tr[:, 32] > 0)
                if ok.sum() == 0: continue
                d = (col[ok] - tr[:, 32][ok])   # clock64 cycles
                print(f"   unit{os.environ.get('TRK', '3')} {nm:7s} n={int(ok.sum()):3d} min {d.min():7.0f} med {d.median():7.0f} max {d.max():7.0f} cyc", flush=True)
    for slot in [0, 1, 2] + list(range(3, 3 + 2 * 14)) + [59, 61]:
        if slot >= 32: continue
        col = tr[:, slot]
        v = col[col > 0]
        if len(v) == 0:
            continue
        v = (v - t0) / 1000.0
        nm = names.get(slot, (f"W13({(slot - 3) // 2}) done" if slot % 2 == 1 else f"xch({(slot - 4) // 2}) ok"))
        print(f"   {nm:14s} n={len(v):3d} min {v.min():7.2f} med {v.median():7.2f} max {v.max():7.2f}", flush=True)
    z.zero_()
