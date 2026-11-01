# paired A/B of two candidates of one build (graph replays after a flush, alternating order, 201 pairs)
# usage: python ab_cands.py <sub.py> "layer:m:candA|candB" ...
import importlib.util, sys, statistics, ast, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
def load(p, n):
    spec = importlib.util.spec_from_file_location(n, p); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M); return M
A = load(sys.argv[1], 'A')
items = []
for a in sys.argv[2:]:
    layer, m, c = a.split(':', 2); ca, cb = c.split('|'); items.append((layer, int(m), ast.literal_eval(ca), ast.literal_eval(cb)))
cands = {}
for layer, m, ca, cb in items: cands.setdefault((layer, m), []).extend([ca, cb])
A.CANDS = dict(cands)
W = ref.generate_weights(ref.WEIGHTS_SEED)
sA = A.prepare(W)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
for layer, m, ca, cb in items:
    w = W[layer]; n = 1024 if (layer == 'unpooler' and m <= 8) else w.shape[0]; K = w.shape[1]
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    oA = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); oB = torch.empty_like(oA)
    gA = graph(lambda: A._run(sA, layer, ca, x, oA)); gB = graph(lambda: A._run(sA, layer, cb, x, oB))
    d = []
    for r in range(201):
        ev = []
        for g in ((gA, gB) if r % 2 == 0 else (gB, gA)):
            FL.sum(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); ev.append((e0, e1))
        torch.cuda.synchronize()
        tA, tB = (ev[0] if r % 2 == 0 else ev[1]), (ev[1] if r % 2 == 0 else ev[0])
        d.append((tA[0].elapsed_time(tA[1]) - tB[0].elapsed_time(tB[1])) * 1e3)
    print(f"AB {layer} m={m}: median A - B = {statistics.median(d):+.3f} us (A {ca}, B {cb})", flush=True)
