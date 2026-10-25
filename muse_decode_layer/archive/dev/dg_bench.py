"""deep_gemm.bf16_gemm_nt vs torch.mm (cuBLAS) for the layer's GEMMs at T=128/256 (graph replay, cold L2)."""
import sys, torch, statistics, fcntl
import deep_gemm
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
mats = {"qkv": (2304, 8192), "o": (8192, 1024), "pr": (4608, 8192), "unp": (8192, 4096)}
for T in (128, 256):
    row = []
    for name, (N, K) in mats.items():
        w = (torch.randn(N, K, device='cuda') / K ** 0.5).to(torch.bfloat16); x = torch.randn(T, K, device='cuda').to(torch.bfloat16)
        ref = torch.mm(x, w.t(), out_dtype=torch.float32)
        g = graph(lambda: torch.mm(x, w.t(), out_dtype=torch.float32))
        tc = timeg(g) - fixed
        r = f"{name} cublas {tc:5.1f}"
        for od in (torch.float32, torch.bfloat16):
            d = torch.empty(T, N, device='cuda', dtype=od)
            try:
                deep_gemm.bf16_gemm_nt(x, w, d)
                torch.cuda.synchronize()
                err = ((d.float() - ref).norm() / ref.norm()).item()
                g2 = graph(lambda: deep_gemm.bf16_gemm_nt(x, w, d))
                r += f" dg-{str(od)[-4:]} {timeg(g2) - fixed:5.1f} (err {err:.1e})"
            except Exception as e:
                r += f" dg-{str(od)[-4:]} ERR {str(e)[:80]}"
        row.append(r)
    print(f"T={T}:\n  " + "\n  ".join(row), flush=True)
