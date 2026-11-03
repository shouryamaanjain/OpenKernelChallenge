# Does warm state survive the 256 MB L2 flush? Time candidate X right after "prev -> flush" for every prev in
# {each candidate, z (tiny kernel)}: if X after X is faster than X after the others, the tuner's alternating order
# (first / last listed candidates self-adjacent half the time, middle ones never) biases its picks.
# usage (container): python scratch/runs33/adjtest.py <module.py> "<layer>:<m>" "<cand>" ["<cand>" ...]
import importlib.util, sys, statistics, ast, random, torch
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
N = len(gs); names = [f"c{i}" for i in range(len(cands))] + ["z"]
random.seed(1)
for rnd in range(3):
    # a random sequence of graphs, each preceded by a flush; record (prev, cur, time)
    seq = [random.randrange(N) for _ in range(60 * N * N)]
    ev = []
    prev = None
    for cur in seq:
        FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); gs[cur].replay(); b.record(); ev.append((prev, cur, a, b)); prev = cur
    torch.cuda.synchronize()
    t = {}
    for p, c, a, b in ev:
        if p is not None: t.setdefault((p, c), []).append(a.elapsed_time(b) * 1e3)
    fz = statistics.median(v for (p, c), vs in t.items() if c == N - 1 for v in vs)
    print(f"[{rnd}] fixed(z) {fz:.2f}", flush=True)
    for c in range(len(cands)):
        row = " | ".join(f"after {names[p]}: {statistics.median(t[(p, c)]) - fz:.2f} (n{len(t[(p, c)])})" for p in range(N) if (p, c) in t)
        print(f"[{rnd}] c{c} {cands[c]}: {row}", flush=True)
