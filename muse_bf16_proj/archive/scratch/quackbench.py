import sys, time, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
import quack
from quack.gemm_interface import gemm as qgemm
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=30):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep = []
for m in [int(v) for v in sys.argv[1].split(',')]:
    for layer in sys.argv[2].split(','):
        w = W[layer].contiguous()
        x = torch.randn((m, w.shape[1]), device='cuda').to(torch.bfloat16)
        o1 = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device='cuda'); o2 = torch.empty_like(o1); keep += [x, o1, o2]
        refo = x.double() @ w.double().t()
        t0 = time.time()
        try:
            qgemm(x, w.t(), out=o2, tuned=True, split_k=None)
            torch.cuda.synchronize()
        except Exception as e:
            print(layer, m, "quack failed:", str(e)[:300], flush=True); continue
        tt = time.time() - t0
        err = float((o2.double() - refo).norm() / refo.norm())
        gs = [graph(lambda: torch.mm(x, w.t(), out=o1)), graph(lambda: qgemm(x, w.t(), out=o2, tuned=True, split_k=None)), gfix]
        ts = tg(gs)
        print(f"{layer:9s} m={m}: cublas {ts[0]-ts[2]:6.2f} | quack {ts[1]-ts[2]:6.2f}  (err {err:.1e}, first call incl. tuning {tt:.1f}s)", flush=True)
