"""dg (proj session's cluster split-K GEMM) vs cuBLAS / our pinned cuBLASLt on the unpooler (N 8192, K 4096) and the
pooler alone (N 4096, K 8192) at T = 128 / 256: graph replays, cold L2 (read flush). usage: python dev/mb/dg_unp.py layer.py"""
import os, sys, importlib.util, fcntl, statistics
import torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
px = L._px_mod()
dev = "cuda"
cfgs = [(128, 128, 2, 4), (128, 128, 2, 5), (128, 128, 1, 5), (128, 136, 2, 5), (128, 136, 2, 6), (128, 144, 2, 4),
        (128, 144, 4, 4), (128, 136, 4, 4), (128, 80, 4, 5), (128, 72, 4, 5), (128, 96, 2, 5), (128, 64, 2, 8), (256, 136, 2, 3)]
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
for name, N, K in ((("qkv", 2304, 8192),) if os.environ.get("DG_QKV") else (("unp", 8192, 4096), ("pool", 4096, 8192))):
    w = (torch.randn((N, K), device=dev) * 0.02).to(torch.bfloat16)
    for T in (128, 256):
        x = torch.randn((T, K), device=dev).to(torch.bfloat16)
        ref = torch.mm(x, w.t())
        res = {}
        def tm(fn):
            fn(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            ts = []
            for _ in range(60):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3)
            return statistics.median(ts)
        o = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
        res["cublas"] = tm(lambda: torch.mm(x, w.t(), out=o))
        for c in cfgs:
            MT, NC, CL, STG = c
            if K % (64 * CL) or (MT > T):
                continue
            try:
                o2 = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
                px.dg_run(w, x, o2, MT, NC, CL, STG, nodbg); torch.cuda.synchronize()
                err = ((o2.float() - ref.float()).norm() / ref.float().norm()).item()
                if err > 1e-2:
                    res[str(c)] = f"ERR {err:.1e}"; continue
                res[str(c)] = tm(lambda: px.dg_run(w, x, o2, MT, NC, CL, STG, nodbg))
            except Exception as e:
                res[str(c)] = "x"
        best = min((v, k) for k, v in res.items() if isinstance(v, float))
        print(f"{name} T={T}: " + "  ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in res.items()) + f"  | best {best[1]} {best[0]:.1f}", flush=True)
