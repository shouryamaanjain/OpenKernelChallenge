# Is the small-m rd CTA loop-end spread inherited from the start (first-unit arrival) or accumulated during the stream?
# RD_TL build (probe_v143mxstl.py): per CTA stamps 0 start, 1 first unit done (warp 0), 2 warp-0 loop end, 3 after the
# CTA barrier (all warps done), 4 end; 5 = SM id. Per run: corr(first, cta-end), and the spread of (end - first).
#   python scratch/runs32/spread_first.py scratch/runs31/probe_v143mxstl.py
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
REPS = 16
PICKS = [("pooler", 8, ('rd', 1, 1, 16, 1, 4503883103602917)), ("pooler", 1, ('rd', 1, 1, 16, 1, 4503883103601381)),
         ("qkv_gate", 1, ('rd', 1, 1, 16, 1, 13510936346230897)), ("o", 16, ('rd', 2, 4, 4, 1, 9007199263133793))]
M.CANDS = {(l, m): [c] for l, m, c in PICKS}
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
ext = M._get_ext()
fl = torch.ones(64 << 20, device='cuda')
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))
for layer, m, ch in PICKS:
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    x = torch.randn(m, K, device='cuda').to(torch.bfloat16)
    out = torch.empty(m, n, device='cuda', dtype=torch.bfloat16)
    rows = []
    for rep in range(REPS + 2):
        before = ext.rd_tl_get(16384).view(16384, 8).clone()
        fl.sum(); torch.cuda.synchronize()
        M._run(st, layer, ch, x, out); torch.cuda.synchronize()
        g = ext.rd_tl_get(16384).view(16384, 8).double()
        if rep < 2: continue
        sel = (g[:, 0] != before[:, 0].double()) & (g[:, 0] > 0)
        gg = g[sel.nonzero().flatten()]
        t0 = gg[:, 0].min()
        st0 = (gg[:, 0] - t0) / 1e3; f = (gg[:, 1] - t0) / 1e3; e3 = (gg[:, 3] - t0) / 1e3; e4 = (gg[:, 4] - t0) / 1e3
        d = e3 - f
        rows.append((corr(f, e3), float(f.max() - f.median()), float(e3.max() - e3.median()), float(d.max() - d.median()),
                     float(e3.median()), float(e4.max()), float(f.median()), float(st0.max())))
    R = torch.tensor(rows)
    mu = R.mean(0)
    print(f"== {layer} m={m} {ch}: corr(first, cta end) {mu[0]:+.2f} | first max-med {mu[1]:.2f} | cta end max-med {mu[2]:.2f} | "
          f"(end - first) max-med {mu[3]:.2f} | med first {mu[6]:.2f} med end {mu[4]:.2f} kernel end {mu[5]:.2f} | start skew {mu[7]:.2f}", flush=True)
