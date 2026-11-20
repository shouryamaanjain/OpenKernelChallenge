"""Dense GEMM timing at T = 128 / 256 (cold L2, CUDA graph replay, events): torch.mm (cuBLAS default) for the layer's four
projections, plus achieved TFLOP/s and TB/s. python gemm_mb.py  (inside the okc container; takes the GPU lock)"""
import fcntl, statistics, torch
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
shapes = {"qkv": (2304, 8192), "o": (8192, 1024), "pr": (4608, 8192), "unp": (8192, 4096)}
for T in (128, 256):
    for nm, (N, K) in shapes.items():
        w = (torch.randn(N, K, device=dev) / K ** 0.5).to(torch.bfloat16)
        x = torch.randn(T, K, device=dev).to(torch.bfloat16)
        o = torch.empty(T, N, device=dev, dtype=torch.float32 if nm == "pr" else torch.bfloat16)
        def f():
            if o.dtype == torch.float32:
                torch.mm(x, w.t(), out_dtype=torch.float32, out=o)
            else:
                torch.mm(x, w.t(), out=o)
        f(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        e = torch.cuda.CUDAGraph()
        with torch.cuda.graph(e):
            pass
        ts, te = [], []
        for r in range(30):
            for gg, tt in ((g, ts), (e, te)):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gg.replay(); b.record(); tt.append((a, b))
        torch.cuda.synchronize()
        t = statistics.median(a.elapsed_time(b) for a, b in ts) * 1e3
        t0 = statistics.median(a.elapsed_time(b) for a, b in te) * 1e3
        fl = 2 * T * N * K
        by = 2 * N * K + 2 * T * K + o.element_size() * T * N
        print(f"T {T} {nm:4s} N {N} K {K}: {t:6.1f} us (empty graph {t0:4.1f}) -> net {t - t0:6.1f} us, "
              f"{fl / (t - t0) / 1e6:6.0f} TFLOP/s, {by / (t - t0) / 1e6:5.2f} TB/s", flush=True)
