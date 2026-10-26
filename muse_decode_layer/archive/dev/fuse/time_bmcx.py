import os, sys, torch
sys.path.insert(0, "/work/harness")
from run import load_module, gpu_lock
m = load_module("/work/muse_decode_layer/sub_v106.py", "v106")
ext = m._load()
dev = "cuda"
flush = torch.ones(64 << 20, device=dev)
with gpu_lock():
    for T in (8, 16, 32, 128, 256):
        a = torch.randn(T, 8192, device=dev); s = torch.randn(T, 8192, device=dev)
        al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); gn = torch.rand(8192, device=dev) + 0.5
        s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
        mom = torch.zeros(256 * 4 + 4, device=dev); z = torch.zeros(0, device=dev)
        res = {}
        for name, fn in (("boundary1", lambda: ext.boundary1(a, s, al, be, gn, s1, h)),
                         ("mcx", lambda: ext.boundary_mcx(a, a, s, al, be, gn, s1, h, mom, 1e-8, 1e-5, 0, z))):
            for _ in range(3): fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            ts = []
            for _ in range(20):
                flush.sum()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000)
            res[name] = sorted(ts)[len(ts) // 2]
        print(f"T={T}: boundary1 {res['boundary1']:.1f} us, mcx {res['mcx']:.1f} us", flush=True)
