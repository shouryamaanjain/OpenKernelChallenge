"""Unit cost vs tokens per expert: bs-16 routings with 16 local experts and k tokens each (same weight bytes), timed
graph-to-graph with a cold L2 (raw replay us). usage (container): python scratch/ncols_probe.py sub.py [grid]"""
import importlib.util, os, statistics, sys
import torch

PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def diag(bs, counts):
    ids = torch.full((bs, 8), -1, dtype=torch.int64)
    fill = [0] * bs
    start = 0
    for e, c in enumerate(counts):
        for i in range(c):
            t = (start + i) % bs
            ids[t, fill[t]] = e
            fill[t] += 1
        start += c
    for t in range(bs):
        nxt = 32 + (t * 7) % 200
        while fill[t] < 8:
            ids[t, fill[t]] = nxt
            fill[t] += 1
            nxt += 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    w = torch.rand((bs, 8), generator=g)
    w = w / w.sum(-1, keepdim=True)
    return {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": w.float().cuda(),
            "config": {"local_start": 0, "local_count": 32}}


sub = load(os.path.abspath(sys.argv[1]), "sub")
grid = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ref = load(os.path.join(PDIR, "reference.py"), "reference")
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(weights)
if grid:
    def set_grid(s, g):
        if isinstance(s, dict):
            for k in list(s):
                if k == "grid" and isinstance(s[k], int):
                    s[k] = g
                else:
                    set_grid(s[k], g)
    set_grid(st, grid)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
shapes = {f"16x{k}": diag(16, [k] * 16) for k in (1, 2, 4, 8)}
shapes["8x1"] = diag(16, [1] * 8)
shapes["8x8"] = diag(16, [8] * 8)
graphs = {}
for nm, d in shapes.items():
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            sub.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, o, weights)
    graphs[nm] = g
    print(nm, "check", ok, flush=True)
times = {nm: [] for nm in shapes}
for r in range(40):
    for nm, g in graphs.items():
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        torch.cuda.synchronize()
        times[nm].append(a.elapsed_time(b) * 1e3)
for nm in shapes:
    print(f"{nm}: {statistics.median(times[nm]):7.1f} us", flush=True)
