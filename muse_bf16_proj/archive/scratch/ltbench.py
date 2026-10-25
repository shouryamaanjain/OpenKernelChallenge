import os, sys, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("ltb", cpp_sources="""torch::Tensor lt_heuristics(int64_t m, int64_t n, int64_t k, int64_t ldw, int64_t f32out, int64_t maxalgos, int64_t wsbytes);
void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor algo, torch::Tensor ws, double beta);""",
                  cuda_sources=open('/work/muse_bf16_proj/src/lt.cu').read(), functions=["lt_heuristics", "lt_run"],
                  extra_cuda_cflags=["-O3"], extra_ldflags=["-lcublasLt"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
ws = torch.empty(64 << 20, dtype=torch.uint8, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=15):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for m in [int(v) for v in sys.argv[1].split(',')]:
    for layer in sys.argv[2].split(','):
        w = W[layer].contiguous(); n, k = w.shape
        x = torch.randn((m, k), device='cuda').to(torch.bfloat16)
        refo = x.double() @ w.double().t()
        algos = ext.lt_heuristics(m, n, k, k, 0, 64, 64 << 20)
        gs, names, keep = [], [], []
        o0 = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o0)
        gs.append(graph(lambda: torch.mm(x, w.t(), out=o0))); names.append("torch.mm")
        for i in range(algos.shape[0]):
            a = algos[i].clone()
            o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep.append(o)
            try:
                ext.lt_run(x, w, o, a, ws, 0.0); torch.cuda.synchronize()
            except Exception as e:
                continue
            err = float((o.double() - refo).norm() / refo.norm())
            if err > 5e-3: continue
            gs.append(graph(lambda a=a, o=o: ext.lt_run(x, w, o, a, ws, 0.0))); names.append(f"a{i}(ws{int(a[8])>>10}K)")
        ts = tg(gs + [gfix])
        res = sorted(zip([t - ts[-1] for t in ts[:-1]], names))
        print(f"{layer:9s} m={m}: torch.mm {ts[0]-ts[-1]:.2f} | {len(names)-1} lt algos, best: " + " ".join(f"{nm} {t:.2f}" for t, nm in res[:4]), flush=True)
