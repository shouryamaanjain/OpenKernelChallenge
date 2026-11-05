"""Per-routing speedup over SGLang's kernel (baseline.py) vs the hottest local expert's token count (cold-L2 graph
replays, interleaved), local H100. usage: hotratio.py sub.py bs seeds"""
import sys, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
def load(p, n):
    spec = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
ours = load(sys.argv[1], 'ours'); base = load('/work/muse_moe_w4a16/baseline.py', 'base')
bs, ns = int(sys.argv[2]), int(sys.argv[3])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
so, sb = ours.prepare(w), base.prepare(w)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
rows = []
for sd in range(ns):
    d = ref.generate_input(bs=bs, sharding='ep8', seed=810000 + sd, device='cuda')
    ids = d['topk_ids'].long().flatten(); cnt = torch.bincount(ids[ids < 32], minlength=32)
    mx = int(cnt.max()); ne = int((cnt > 0).sum())
    gs = []
    for m, st in ((ours, so), (base, sb)):
        for _ in range(2): m.kernel_fn(d, st)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): m.kernel_fn(d, st)
        gs.append(g)
    t = [[], []]
    for r in range(10):
        for i in ((0, 1) if r % 2 == 0 else (1, 0)):
            flush.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); torch.cuda.synchronize(); t[i].append(a.elapsed_time(b) * 1e3)
    to, tb = statistics.median(t[0]), statistics.median(t[1])
    rows.append((mx, ne, to, tb, tb / to))
    del gs
rows.sort()
for r in rows: print(f"max {r[0]:3d} experts {r[1]:2d}: ours {r[2]:6.1f} sglang {r[3]:6.1f} ratio {r[4]:.3f}")
lo = [r[4] for r in rows if r[0] <= 64]; mid = [r[4] for r in rows if 64 < r[0] <= 104]; hi = [r[4] for r in rows if r[0] > 104]
f = lambda v: f"{statistics.median(v):.3f} (n {len(v)})" if v else "-"
print(f"median ratio: all {statistics.median(r[4] for r in rows):.3f} | max<=64 {f(lo)} | 65-104 {f(mid)} | >104 {f(hi)}")
