# DeepGEMM bf16_gemm_nt vs torch.mm (cuBLAS) for the m=128/256 shapes: correctness + cold-L2 graph timing
import os, sys, statistics, torch, fcntl, inspect
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
import deep_gemm
print(inspect.signature(deep_gemm.bf16_gemm_nt))
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
for layer in sys.argv[1].split(','):
    for m in [int(v) for v in sys.argv[2].split(',')]:
        w = W[layer].contiguous(); n, k = w.shape
        x = ref.generate_input(m, layer, seed=7)["x"]
        refo = (x.double() @ w.double().t())
        o1 = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); o2 = torch.empty_like(o1); keep += [o1, o2]
        f1 = lambda x=x, w=w, o1=o1: torch.mm(x, w.t(), out=o1)
        f2 = lambda x=x, w=w, o2=o2: deep_gemm.bf16_gemm_nt(x, w, o2)
        f2(); torch.cuda.synchronize()
        err = float((o2.double() - refo).norm() / refo.norm())
        gs = [graph(f1), graph(f2)]
        with open('/work/.gpu.lock', 'w') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            res = [tg(gs + [gfix]) for _ in range(3)]
        med = [statistics.median(r[i] - r[-1] for r in res) for i in range(2)]
        print(f"{layer} m={m}: cublas {med[0]:.2f} | deepgemm {med[1]:.2f} err={err:.1e}", flush=True)
