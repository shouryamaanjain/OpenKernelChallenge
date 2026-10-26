"""T > 32 boundaries standalone: boundary1 / boundary2 vs bnd5, cold L2, graph replays (b row optionally L2-warm)."""
import sys, os, statistics, fcntl, importlib.util
import torch
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("lay", path); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
ext = lay._load()
dev = "cuda"
flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
WARMB = int(os.environ.get("WARMB", "0"))
def timeit(fn, warm=None, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        if warm is not None: warm.add_(0)   # b written just before (dirty in L2), like the GEMM output in the layer
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    return statistics.median(ts)
for T in [int(x) for x in os.environ.get('BT', '64,128,200,256').split(',')]:
    a = torch.randn(T, 8192, device=dev); s = torch.randn(T, 8192, device=dev)
    al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); g = torch.rand(8192, device=dev) + 0.5
    gf = torch.rand(8192, device=dev) + 0.5
    s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
    s1b = torch.empty_like(s1); hb = torch.empty_like(h)
    z = torch.zeros(0, device=dev)
    w = a if WARMB else None
    t1 = timeit(lambda: ext.boundary1(a, s, al, be, g, s1, h), w)
    t5 = timeit(lambda: ext.bnd5(a, a, 0, s, al, be, g, s1b, hb, 1e-8, 1e-5, z, 0), w)
    e1 = ((s1 - s1b).abs().max().item(), (h.float() - hb.float()).abs().max().item())
    zz = torch.zeros(64, device=dev)
    t2 = timeit(lambda: ext.boundary2(a, s, al, be, gf, g, s1, h, zz), w)
    t5b = timeit(lambda: ext.bnd5(a, gf, 1, s, al, be, g, s1b, hb, 1e-8, 1e-5, zz, 0), w)
    e2 = ((s1 - s1b).abs().max().item(), (h.float() - hb.float()).abs().max().item())
    print(f"T={T:3d}: boundary1 {t1:6.1f}  bnd5 {t5:6.1f} us (maxdiff s {e1[0]:.1e} h {e1[1]:.1e}) | boundary2 {t2:6.1f}  bnd5(gb) {t5b:6.1f} us (maxdiff s {e2[0]:.1e} h {e2[1]:.1e})", flush=True)
