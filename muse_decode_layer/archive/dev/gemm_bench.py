# skinny bf16 GEMMs at T=128/256: cuBLAS (W [N,K] vs W^T [K,N]) and Triton, graph replay with cold L2, in-kernel time via events on long chains
import sys, torch, triton, triton.language as tl
sys.path.insert(0, "/work/harness")
from run import flush_l2
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, STAGES: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM); npn = tl.cdiv(N, BN)
    pid_m = pid % npm; pid_n = pid // npm
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K, BK, num_stages=STAGES):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak)
        b = tl.load(b_ptr + (k + rk)[:, None] * sbk + rn[None, :] * sbn)
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc)

def tri(x, w, out, BM, BN, BK, ST, nw):
    M, K = x.shape; N = w.shape[0]
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    mm_kernel[grid](x, w, out, M, N, K, x.stride(0), x.stride(1), w.stride(1), w.stride(0), out.stride(0), out.stride(1),
                    BM=BM, BN=BN, BK=BK, GROUP=8, STAGES=ST, num_warps=nw)

def bench(fn, reps=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            for _ in range(8): fn()
    ts = []
    for _ in range(reps):
        flush_l2(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / 8)
    ts.sort(); return ts[len(ts) // 2]

shapes = [("qkv", 2304, 8192), ("o", 8192, 1024), ("pool+r", 4608, 8192), ("unpool", 8192, 4096)]
for T in (128, 256):
    tot = {}
    for name, N, K in shapes:
        x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
        w = (torch.randn(N, K, device="cuda") / 90).to(torch.bfloat16)
        wt = w.t().contiguous()
        out = torch.empty(T, N, device="cuda", dtype=torch.float32)
        r = {}
        r["cublas W^T"] = bench(lambda: torch.mm(x, w.t(), out_dtype=torch.float32))
        r["cublas Wt"] = bench(lambda: torch.mm(x, wt, out_dtype=torch.float32))
        best = None
        for (BM, BN, BK, ST, nw) in ((128, 128, 64, 4, 8), (128, 64, 64, 5, 4), (64, 128, 64, 5, 4), (128, 256, 64, 3, 8), (256, 128, 64, 3, 8), (64, 64, 128, 4, 4)):
            if BM > T: continue
            try:
                tt = bench(lambda: tri(x, w, out, BM, BN, BK, ST, nw))
                if best is None or tt < best[0]: best = (tt, (BM, BN, BK, ST, nw))
            except Exception as ex:
                pass
        r["triton best"] = best[0] if best else float("nan")
        bytes_ = N * K * 2
        print(f"T={T} {name:7s} N={N} K={K}: " + "  ".join(f"{k} {v:6.1f}us ({bytes_ / v / 1e6:.2f} TB/s)" for k, v in r.items()) + f"  cfg {best[1] if best else None}")
        for k, v in r.items(): tot[k] = tot.get(k, 0) + v
    print(f"T={T} TOTAL: " + "  ".join(f"{k} {v:.1f}us" for k, v in tot.items()))
