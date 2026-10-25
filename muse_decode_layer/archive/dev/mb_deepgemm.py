import torch, deep_gemm
flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
def graph_time(fn, reps=20):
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
for name, (N, K) in {"qkv": (2304, 8192), "o": (8192, 1024), "pooler+router": (4608, 8192), "unpool": (8192, 4096)}.items():
    w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
    for T in (128, 256):
        x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
        ref = x.float() @ w.float().T
        out32 = torch.empty(T, N, device="cuda", dtype=torch.float32)
        out16 = torch.empty(T, N, device="cuda", dtype=torch.bfloat16)
        res = []
        for nm, o in (("dg32", out32), ("dg16", out16)):
            try:
                deep_gemm.bf16_gemm_nt(x, w, o)
                torch.cuda.synchronize()
                err = float((o.float() - ref).norm() / ref.norm())
                t = graph_time(lambda: deep_gemm.bf16_gemm_nt(x, w, o)) - fixed
                res.append(f"{nm} {t:6.1f}us e{err:.0e}")
            except Exception as e:
                res.append(f"{nm} ERR {str(e)[:80]}")
        tc = graph_time(lambda: torch.mm(x, w.t(), out_dtype=torch.float32)) - fixed
        tc16 = graph_time(lambda: torch.mm(x, w.t())) - fixed
        mb = N * K * 2 / 1e6
        print(f"{name:14s} T={T}: " + " | ".join(res) + f" | cublas32 {tc:6.1f} cublas16 {tc16:6.1f}  ({mb:.0f} MB; SOL {mb / 2.85e3 * 1e3:.1f}us)", flush=True)
