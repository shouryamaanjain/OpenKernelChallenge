# time given candidates of a built submission (CUDA graph replays after an L2 flush, alternating order, median us)
# usage (container): python scratch/pp/ctime.py <module.py> "<layer>:<m>" "<cand tuple>" ["<cand tuple>" ...]
import importlib.util, sys, statistics, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
layer, m = sys.argv[2].split(':'); m = int(m)
cands = [ast.literal_eval(a) for a in sys.argv[3:]]
M.CANDS = {(layer, m): cands}
M.TUNE = False if hasattr(M, 'TUNE') else None
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
dev = 'cuda'
w = W[layer]; n = 1024 if (layer == 'unpooler' and m <= 8) else w.shape[0]; K = w.shape[1]
x = torch.randn(m, K, device=dev).to(torch.bfloat16)
odt = torch.float32 if layer == 'router' else torch.bfloat16
out = torch.empty((m, n), dtype=odt, device=dev)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
z = torch.zeros(1, device=dev)
gs = [graph(lambda c=c: M._run(st, layer, c, x, out)) for c in cands] + [graph(lambda: z.add_(1))]
for rnd in range(3):
    ev = [[] for _ in gs]
    for r in range(41):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    t = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    print(f"[{rnd}] " + " | ".join(f"{c}: {ti - t[-1]:.2f}" for c, ti in zip(cands, t[:-1])), flush=True)
