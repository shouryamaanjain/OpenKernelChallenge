"""torch.mm with the default cuBLAS path vs preferred_blas_library('cublaslt') for the layer's GEMMs at T=128/256
(graph replay, cold L2)."""
import sys, torch, statistics, fcntl
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def timeg(g, reps=30):
    ts = []
    for _ in range(reps):
        flush.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
def graph(fn):
    fn(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x0 = torch.zeros(1, device='cuda'); fixed = timeg(graph(lambda: x0.add_(1)), 50)
mats = {"qkv": (2304, 8192, torch.bfloat16), "o": (8192, 1024, torch.float32), "pr": (4608, 8192, torch.float32), "unp": (8192, 4096, torch.float32)}
for lib in ("cublas", "cublaslt"):
    torch.backends.cuda.preferred_blas_library(lib)
    for T in (128, 256):
        row = []
        for name, (N, K, od) in mats.items():
            w = (torch.randn(N, K, device='cuda') / K ** 0.5).to(torch.bfloat16); x = torch.randn(T, K, device='cuda').to(torch.bfloat16)
            if od == torch.bfloat16: g = graph(lambda: torch.mm(x, w.t()))
            else: g = graph(lambda: torch.mm(x, w.t(), out_dtype=torch.float32))
            row.append(f"{name} {timeg(g) - fixed:5.1f}")
        print(lib, f"T={T}", " | ".join(row), flush=True)
