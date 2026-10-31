"""SF1 correctness + timing vs the current A path (bs 1), H100. usage (container): python var/sf1/test_sf1.py [reps] [grid]"""
import importlib.util, os, statistics, sys, time
import torch
from torch.utils.cpp_extension import load_inline

PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)
sys.path.insert(0, os.path.join(PDIR, "var/sf1"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


reps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
grid = int(sys.argv[2]) if len(sys.argv) > 2 else 132
ref = load(os.path.join(PDIR, "reference.py"), "reference")
base = load(os.path.join(PDIR, "sub_v176m.py"), "base")
import sf1_src

t0 = time.time()
mod = load_inline("sf1_t" + os.environ.get("SF1_TAG", ""), cpp_sources=sf1_src.SF1_CPP, cuda_sources=sf1_src.SF1_CUDA,
                  functions=["sf1_forward"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                  "--use_fast_math", "-lineinfo"] + os.environ.get("SF1_FLAGS", "").split(), verbose=False)
print(f"built in {time.time() - t0:.0f}s", flush=True)
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = base.prepare(weights)
own = st["own"]
w2s = torch.empty((32, 128, 256, 288), dtype=torch.uint8, device="cuda")
for e in range(32):
    w2s[e] = sf1_src.repack_w2s(weights["w2"][e], weights["w2_sf"][e], base._e5m3, base._place)
yacc = torch.zeros((8, 4096), dtype=torch.float32, device="cuda")
done = torch.zeros((1,), dtype=torch.int32, device="cuda")
trace = torch.zeros((grid * 8,), dtype=torch.int64, device="cuda")
torch.cuda.synchronize()


def sf1_fn(d):
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device="cuda")
    mod.sf1_forward(d["hidden_states"], d["topk_ids"], d["topk_weights"], d["config"]["local_start"], own["w1"], w2s,
                    own["gs1"], own["gs2"], own["postw"], yacc, done, out, grid, trace)
    return out


# correctness on fresh routings
bad = 0
for s in range(40):
    d = ref.generate_input(1, "ep8", seed=5000 + s, device="cuda")
    out = sf1_fn(d)
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, out, weights)
    if not ok:
        bad += 1
        if bad <= 3:
            print("FAIL", s, msg, flush=True)
print(f"correctness: {40 - bad}/40 ok", flush=True)
if bad:
    sys.exit(1)

# timing: graph replays with a cold L2, fresh routing every repetition, both kernels on the same inputs
flushbuf = torch.ones(64 << 20, dtype=torch.float32, device="cuda")


def capture(fn, data):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn(data)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = fn(data)
    torch.cuda.synchronize()
    return g, o


data = ref.generate_input(1, "ep8", seed=1, device="cuda")
impls = [("A", lambda d: base.kernel_fn(d, st)), ("SF1", sf1_fn)]
graphs = [capture(f, data) for _, f in impls]
times = {n: {} for n, _ in impls}
for r in range(reps):
    fresh = ref.generate_input(1, "ep8", seed=777000 + r, device="cuda")
    for k in ("hidden_states", "topk_ids", "topk_weights"):
        data[k].copy_(fresh[k])
    ids = fresh["topk_ids"]
    ne = int(((ids >= 0) & (ids < 32)).sum())
    torch.cuda.synchronize()
    order = [0, 1] if r % 2 == 0 else [1, 0]
    evs = {}
    for i in order:
        flushbuf.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); graphs[i][0].replay(); b.record()
        evs[i] = (a, b)
    torch.cuda.synchronize()
    for i, (nm, _) in enumerate(impls):
        times[nm].setdefault(ne, []).append(evs[i][0].elapsed_time(evs[i][1]) * 1e3)
    if r % 10 == 0:
        ok, msg = ref.check_implementation(data, graphs[1][1], weights)
        if not ok:
            print("graph FAIL", r, msg, flush=True)
if "SF1_TRACE" in os.environ.get("SF1_FLAGS", ""):
    for ne_want in (2, 3):
        for s in range(200):
            d = ref.generate_input(1, "ep8", seed=9100 + s, device="cuda")
            ids = d["topk_ids"]
            if int(((ids >= 0) & (ids < 32)).sum()) == ne_want:
                break
        for k in ("hidden_states", "topk_ids", "topk_weights"):
            data[k].copy_(d[k])
        for _ in range(3):
            flushbuf.sum(); graphs[1][0].replay()
        torch.cuda.synchronize()
        tr = trace.view(grid, 8).cpu().double()
        t0 = tr[:, 0].min()
        rel = (tr - t0) / 1000.0
        names = ["start", "routed", "data0", "w13done", "w2done", "redsdone", "lastgo", "final"]
        print(f"trace ({ne_want} experts): " + " | ".join(
            f"{nm} {rel[:, i].min():.1f}/{rel[:, i].median():.1f}/{rel[:, i].max():.1f}" for i, nm in enumerate(names[:6])
            if (tr[:, i] > 0).all()) + f" | last CTA go {rel[:, 6].max():.1f} final {rel[:, 7].max():.1f} us", flush=True)
for ne in sorted(times["A"]):
    if len(times["A"][ne]) >= 3:
        print(f"{ne} experts ({len(times['A'][ne])} reps): A {statistics.median(times['A'][ne]):6.1f} us | "
              f"SF1 {statistics.median(times['SF1'][ne]):6.1f} us (raw graph time, launch included)", flush=True)
