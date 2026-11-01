# Warm-L2 A/B of rd twins on the H100 (W L2-resident: compute-bound regime, exaggerates ALU effects).
# usage: python scratch/rotab/warm_ab.py <sub.py>
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
AL, RO, PL = 1 << 55, 1 << 56, 1 << 57
fams = {'base': 0, 'ALN+ROT': AL | RO, 'PEEL': PL, 'ALN+ROT+PEEL': AL | RO | PL}
def g(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): fn()
    return gr
for (layer, m) in [('qkv_gate', 1), ('qkv_gate', 8), ('qkv_gate', 16), ('o', 1), ('o', 8), ('unpooler', 1), ('pooler', 1), ('pooler', 16)]:
    cands = M.CANDS[(layer, m)]
    bases = sorted({c[:5] + (c[5] & ~(AL | RO | PL),) for c in cands if c[0] == 'rd' and len(c) > 5 and c[5] & (AL | RO | PL)})
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    for b in bases:
        row = []
        for nm, bits in fams.items():
            c = b[:5] + (b[5] | bits,)
            if c not in cands:
                row.append(f"{nm} -"); continue
            out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
            gr = g(lambda c=c, out=out: M._run(st, layer, c, x, out))
            ts = []
            for rep in range(7):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(50): gr.replay()
                e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 50 * 1e3)
            row.append(f"{nm} {statistics.median(ts):6.2f}")
            del gr
        print(f"{layer} m={m} {b}: " + " | ".join(row), flush=True)
