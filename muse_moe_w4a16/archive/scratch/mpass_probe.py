"""MPASS cost probe: bs-32 routings, E local experts, one 'hot' expert with h tokens (2+ passes when h > 8), others
with 2 tokens (same distinct experts, so the same weight bytes); raw graph replay us, cold L2.
usage (container): python scratch/mpass_probe.py sub.py [grid]"""
import importlib.util, os, statistics, sys, fcntl
import torch
PDIR = "/work/muse_moe_w4a16"
sys.path.insert(0, PDIR)
spec = importlib.util.spec_from_file_location("sprobe", os.path.join(PDIR, "scratch/ncols_probe.py"))
src = open(os.path.join(PDIR, "scratch/ncols_probe.py")).read()
src = src[:src.index("sub = load(")]
ns = {}
exec(compile(src, "ncols_probe_head", "exec"), ns)
load, diag = ns["load"], ns["diag"]
sub = load(os.path.abspath(sys.argv[1]), "sub")
grid = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ref = load(os.path.join(PDIR, "reference.py"), "reference")
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(weights)
if grid:
    def set_grid(s, g):
        if isinstance(s, dict):
            for k in list(s):
                if k == "grid":
                    s[k] = g
                else:
                    set_grid(s[k], g)
    set_grid(st, grid)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
rows = []
for name, bs, counts in (("16x2", 32, [2] * 16), ("h8+15x2", 32, [8] + [2] * 15), ("h12+15x2", 32, [12] + [2] * 15),
                         ("h16+15x2", 32, [16] + [2] * 15), ("h24+15x2", 32, [24] + [2] * 15)):
    d = diag(bs, counts)
    out = sub.kernel_fn(d, st); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(d, out, weights)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = sub.kernel_fn(d, st)
    ts = []
    for _ in range(40):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    rows.append((name, statistics.median(ts), ok))
for name, t, ok in rows:
    print(f"mpass {name:10s} {t:7.2f} us {'ok' if ok else 'BAD'}", flush=True)
