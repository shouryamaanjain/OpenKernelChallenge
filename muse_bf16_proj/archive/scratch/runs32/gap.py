# Where does the judge time go beyond the kernel's own span? For each rd pick: judge-style time (flush + graph replay
# - a 1-kernel x.add_(1) graph, median) vs the RD_TL span of the SAME replays (first CTA start -> last CTA end stamp).
#   python scratch/runs32/gap.py scratch/runs31/probe_v143mxstl.py
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
PICKS = [("pooler", 8, ('rd', 1, 1, 16, 1, 4503883103602917)), ("qkv_gate", 1, ('rd', 1, 1, 16, 1, 13510936346230897)),
         ("o", 16, ('rd', 2, 4, 4, 1, 9007199263133793))]
M.CANDS = {(l, m): [c] for l, m, c in PICKS}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
ext = M._get_ext()
fl = torch.ones(64 << 20, device='cuda')
z = torch.zeros(1, device='cuda')
gz = torch.cuda.CUDAGraph()
with torch.cuda.graph(gz):
    z.add_(1)
def timed(g, reps):
    ts, spans = [], []
    for _ in range(reps):
        before = ext.rd_tl_get(16384).view(16384, 8).clone()
        fl.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
        if g is not gz:
            t = ext.rd_tl_get(16384).view(16384, 8).double()
            sel = (t[:, 0] != before[:, 0].double()) & (t[:, 0] > 0)
            tt = t[sel.nonzero().flatten()]
            spans.append(((tt[:, 4].max() - tt[:, 0].min()) / 1e3).item())
    return statistics.median(ts), (statistics.median(spans) if spans else 0.0)
fixed, _ = timed(gz, 101)
print(f"fixed (x.add_ graph after flush) {fixed:.2f} us", flush=True)
for layer, m, ch in PICKS:
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    g = M._graph(lambda: M._run(st, layer, ch, x, out))
    t, span = timed(g, 101)
    print(f"{layer} m={m}: replay {t:.2f} judge-style {t - fixed:.2f} | kernel span (first start -> last end) {span:.2f} | gap {t - fixed - span:+.2f} us", flush=True)
