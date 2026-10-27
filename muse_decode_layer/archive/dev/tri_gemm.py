"""Feasibility: Triton split-K BF16 GEMM (fp32 atomic accumulation) for the layer's T = 128 / 256 projections vs cuBLAS
(cold L2, CUDA graph replay). out[T, N] (fp32, zeroed inside the graph) += x[T, K] @ W[N, K]^T.
python tri_gemm.py  (inside the okc container; takes the GPU lock)"""
import fcntl, statistics, itertools, torch, triton, triton.language as tl


@triton.jit
def gemm_splitk(x_ptr, w_ptr, o_ptr, T, N, K, KSPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                STAGES: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    kper = K // KSPLIT
    k0 = pid_k * kper
    xd = tl.make_tensor_descriptor(x_ptr, shape=[T, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kk in tl.range(0, kper, BK, num_stages=STAGES):
        a = xd.load([pid_m * BM, k0 + kk])
        b = wd.load([pid_n * BN, k0 + kk])
        acc = tl.dot(a, b.T, acc)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    msk = (rm[:, None] < T) & (rn[None, :] < N)
    if KSPLIT == 1:
        tl.store(o_ptr + rm[:, None] * N + rn[None, :], acc, mask=msk)
    else:
        tl.atomic_add(o_ptr + rm[:, None] * N + rn[None, :], acc, mask=msk, sem="relaxed")


def alloc_fn(size, alignment, stream):
    return torch.empty(size, device="cuda", dtype=torch.int8)


triton.set_allocator(alloc_fn)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
shapes = {"qkv": (2304, 8192), "o": (8192, 1024), "pr": (4608, 8192), "unp": (8192, 4096)}


def timeit(fn, reps=20):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    e = torch.cuda.CUDAGraph()
    with torch.cuda.graph(e):
        pass
    ts, te = [], []
    for r in range(reps):
        for gg, tt in ((g, ts), (e, te)):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gg.replay(); b.record(); tt.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) for a, b in ts) * 1e3 - statistics.median(a.elapsed_time(b) for a, b in te) * 1e3


import sys
sel = sys.argv[1].split(",") if len(sys.argv) > 1 else list(shapes)
Ts = [int(t) for t in sys.argv[2].split(",")] if len(sys.argv) > 2 else [128, 256]
for T in Ts:
    for nm in sel:
        N, K = shapes[nm]
        w = (torch.randn(N, K, device=dev) / K ** 0.5).to(torch.bfloat16)
        x = torch.randn(T, K, device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        o = torch.empty(T, N, device=dev, dtype=torch.float32)
        tc = timeit(lambda: torch.mm(x, w.t(), out_dtype=torch.float32, out=o))
        floor = 2 * N * K / 3.0e6
        res = []
        for BM, BN, BK, KS, ST, NW in itertools.product((64, 128), (64, 128, 256), (64, 128), (1, 2, 3, 4, 6, 8), (3, 4, 5), (4, 8)):
            if BM > T or K % (KS * BK) or (BM == 128 and BN == 256 and BK == 128):
                continue
            nprog = (N // BN) * (T // BM) * KS
            if nprog < 66 or nprog > 600:
                continue
            grid = (triton.cdiv(N, BN), triton.cdiv(T, BM), KS)
            def run(BM=BM, BN=BN, BK=BK, KS=KS, ST=ST, NW=NW, grid=grid):
                if KS > 1:
                    o.zero_()
                gemm_splitk[grid](x, w, o, T, N, K, KSPLIT=KS, BM=BM, BN=BN, BK=BK, STAGES=ST, num_warps=NW)
            try:
                run(); torch.cuda.synchronize()
                err = ((o - ref).norm() / ref.norm()).item()
                if err > 1e-2:
                    continue
                t = timeit(run, 10)
                res.append((t, (BM, BN, BK, KS, ST, NW, nprog)))
            except Exception as ex:
                continue
        res.sort()
        print(f"T {T} {nm:4s}: cuBLAS {tc:6.1f} us | mem floor @3.0 TB/s {floor:5.1f} | best triton: "
              + "; ".join(f"{t:5.1f} {c}" for t, c in res[:4]), flush=True)
