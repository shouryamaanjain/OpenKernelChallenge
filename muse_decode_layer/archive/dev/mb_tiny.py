import torch, flashinfer
from flashinfer.gemm import tinygemm_bf16
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=30):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
z = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z.add_(1))
for name, (N, K) in {"qkv": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpool_s": (1024, 4096), "unpool": (8192, 4096)}.items():
    w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
    for T in (1, 8, 16, 32):
        x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
        out = torch.empty(T, N, device="cuda", dtype=torch.bfloat16)
        try:
            tinygemm_bf16(x, w, out)
            err = float((out.float() - x.float() @ w.float().T).norm() / (x.float() @ w.float().T).norm())
            t = graph_time(lambda: tinygemm_bf16(x, w, out)) - fixed
            s = f"tiny {t:5.1f}us {N*K*2/t/1e6:4.2f}TB/s e{err:.0e}"
        except Exception as e:
            s = f"tiny ERR {str(e)[:60]}"
        tc = graph_time(lambda: torch.mm(x, w.T)) - fixed
        print(f"{name:8s} T={T:2d} | {s} | cublas {tc:5.1f}us {N*K*2/tc/1e6:4.2f}")
