"""Same-process A/B of two submissions on bs-32 diag routings (graph replays, cold L2, interleaved).
usage (container): python scratch/ab_diag.py subA.py subB.py [grid]"""
import importlib.util, os, statistics, sys, fcntl
import torch
PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)
src = open(os.path.join(PDIR, "scratch/ncols_probe.py")).read()
ns = {}
exec(compile(src[:src.index("sub = load(")], "head", "exec"), ns)
load, diag = ns["load"], ns["diag"]
subs = [load(os.path.abspath(sys.argv[1]), "subA"), load(os.path.abspath(sys.argv[2]), "subB")]
grid = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ref = load(os.path.join(PDIR, "reference.py"), "reference")
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
sts = [s.prepare(weights) for s in subs]
def set_grid(s, g):
    if isinstance(s, dict):
        for k in list(s):
            if k == "grid": s[k] = g
            else: set_grid(s[k], g)
if grid:
    for s in sts: set_grid(s, grid)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
cases = (("16x2", 32, [2] * 16), ("h12+15x2", 32, [12] + [2] * 15), ("h12+h10+14x2", 32, [12, 10] + [2] * 14),
         ("h20+15x2", 32, [20] + [2] * 15), ("8x1", 16, [1] * 8))
for name, bs, counts in cases:
    d = diag(bs, counts)
    gs = []
    for sub, st in zip(subs, sts):
        out = sub.kernel_fn(d, st); torch.cuda.synchronize()
        ok, _ = ref.check_implementation(d, out, weights)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = sub.kernel_fn(d, st)
        gs.append((g, ok))
    ts = [[], []]
    for r in range(40):
        for i in ((0, 1) if r % 2 == 0 else (1, 0)):
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); gs[i][0].replay(); e1.record(); torch.cuda.synchronize()
            ts[i].append(e0.elapsed_time(e1) * 1e3)
    a, b = statistics.median(ts[0]), statistics.median(ts[1])
    print(f"ab {name:14s} A {a:7.2f} B {b:7.2f} ({(b / a - 1) * 100:+.1f}%) ok {gs[0][1]}/{gs[1][1]}", flush=True)
