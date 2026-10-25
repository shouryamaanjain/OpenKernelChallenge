import statistics, fcntl, sys, itertools, torch, triton, triton.language as tl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref

@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak, sbn, sbk, scm, scn,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr, SPLITK: tl.constexpr):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_in_group = GROUP * num_pid_n
    group_id = pid // num_in_group
    first_m = group_id * GROUP
    gsz = min(num_pid_m - first_m, GROUP)
    pid_m = first_m + ((pid % num_in_group) % gsz)
    pid_n = (pid % num_in_group) // gsz
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    kper = K // SPLITK
    k0 = pid_k * kper
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(k0, k0 + kper, BK):
        rk = k + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * sam + rk[None, :] * sak)
        b = tl.load(b_ptr + rn[None, :] * sbn + rk[:, None] * sbk)
        acc = tl.dot(a, b, acc)
    if SPLITK == 1:
        tl.store(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc.to(tl.bfloat16))
    else:
        tl.atomic_add(c_ptr + rm[:, None] * scm + rn[None, :] * scn, acc)

FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tm(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i, g in enumerate(gs):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
W = ref.generate_weights(ref.WEIGHTS_SEED)
x0 = torch.zeros(1, device='cuda'); gfix = graph(lambda: x0.add_(1))
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for m in [128, 256]:
    for layer in ['qkv_gate', 'o', 'pooler', 'unpooler']:
        w = W[layer]; n, k = w.shape
        x = torch.randn(m, k, device='cuda').to(torch.bfloat16)
        ref_out = x @ w.t()
        cands = []
        out = torch.empty(m, n, dtype=torch.bfloat16, device='cuda')
        cands.append(('cublas', lambda: torch.mm(x, w.t(), out=out)))
        for BM, BN, BK, stages, warps in [(128, 128, 64, 4, 8), (128, 256, 64, 3, 8), (64, 128, 64, 4, 4), (128, 64, 64, 4, 4), (64, 256, 64, 4, 8), (128, 128, 128, 3, 8)]:
            if BM > m: continue
            grid = (triton.cdiv(m, BM) * triton.cdiv(n, BN), 1)
            def f(BM=BM, BN=BN, BK=BK, stages=stages, warps=warps, grid=grid):
                mm_kernel[grid](x, w, out, m, n, k, x.stride(0), x.stride(1), w.stride(0), w.stride(1), out.stride(0), out.stride(1),
                                BM=BM, BN=BN, BK=BK, GROUP=8, SPLITK=1, num_stages=stages, num_warps=warps)
            try:
                f(); torch.cuda.synchronize()
                err = float((out.float() - ref_out.float()).norm() / ref_out.float().norm())
                if err > 1e-2: print('bad', err); continue
                cands.append((f'tri {BM}x{BN}x{BK} s{stages} w{warps} ({grid[0]} tiles)', f))
            except Exception as e:
                print('fail', BM, BN, BK, str(e)[:100])
        gs = [graph(f) for _, f in cands] + [gfix]
        ts = tm(gs)
        fixed = ts[-1]
        best = sorted(zip([c[0] for c in cands], [t - fixed for t in ts[:-1]]), key=lambda z: z[1])
        print(f"m={m} {layer:9s} | " + " | ".join(f"{n_} {t:.2f}" for n_, t in best[:4]))
