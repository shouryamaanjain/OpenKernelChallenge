"""boundary kernels standalone: old boundary1 (1024 threads / token) vs bnd4 (clusters of 4), cold L2, graph replays."""
import sys, os, statistics, fcntl, importlib.util
import torch
sys.argv += [] 
path = sys.argv[1]
spec = importlib.util.spec_from_file_location("lay", path); lay = importlib.util.module_from_spec(spec); spec.loader.exec_module(lay)
ext = lay._load()
dev = "cuda"
flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def timeit(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
    return statistics.median(ts)
for T in [int(x) for x in os.environ.get('BT', '1,2,8,16,32').split(',')]:
    a = torch.randn(T, 8192, device=dev); s = torch.randn(T, 8192, device=dev)
    al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); g = torch.rand(8192, device=dev) + 0.5
    s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
    s1b = torch.empty_like(s1); hb = torch.empty_like(h)
    z = torch.zeros(0, device=dev)
    if T <= 2:
        mom = torch.zeros(T * 4 + 4, device=dev)
        def old_fn():
            mom.zero_()
            ext.boundary_mc(a, a, s, al, be, g, s1, h, mom, 1e-8, 1e-5, 0, z)
        t_old = timeit(old_fn)
    else:
        t_old = timeit(lambda: ext.boundary1(a, s, al, be, g, s1, h))
    t_new = timeit(lambda: (ext.bndt if T > 32 else ext.bnd4)(a, a, 0, s, al, be, g, s1b, hb, 1e-8, 1e-5, z, 0))
    err = ((s1 - s1b).abs().max().item(), (h.float() - hb.float()).abs().max().item())
    print(f"T={T:3d}: boundary1 {t_old:6.1f} us   bnd4 {t_new:6.1f} us   maxdiff s {err[0]:.2e} h {err[1]:.2e}", flush=True)
