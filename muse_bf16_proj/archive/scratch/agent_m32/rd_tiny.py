# Does rd's VE (v102 qkv picks) stay bitwise exact when escapes are ~50 binades below the 12-bit window? (same injection
# as qbtest3.py XESC=30 XTINY=1: rows of strips 132 / 143). Probe rows: one-hot at every injected column.
import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline as _li
ROOT = '/work/muse_bf16_proj'
spec = importlib.util.spec_from_file_location('sub102', ROOT + '/sub_v102.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
S.load_inline = lambda name, **kw: _li("m32rob_sub_v102", **kw)
PICKS = {1: ('rd', 1, 1, 16, 1, 137447342197), 8: ('rd', 1, 1, 16, 1, 8389349), 16: ('rd', 2, 1, 4, 4, 8438883)}
S.CANDS = {("qkv_gate", m): [PICKS[m]] for m in PICKS}
W = ref.generate_weights(ref.WEIGHTS_SEED)
dev = 'cuda'
w = W["qkv_gate"].clone()
N, K = w.shape
XESC = 30
gx = torch.Generator().manual_seed(5)
cols_all = []
for strip in (132, 143):
    rr = strip * 16 + torch.randint(16, (XESC,), generator=gx)
    cx = torch.randperm(K, generator=gx)[:XESC]
    vals = torch.where(torch.rand(XESC, generator=gx) < 0.5, torch.full((XESC,), 2.0 ** -60), torch.full((XESC,), -(2.0 ** 12)))
    w[rr.to(dev), cx.to(dev)] = vals.to(dev).to(torch.bfloat16)
    cols_all += cx.tolist()
W["qkv_gate"] = w
st = S.prepare(W)
wd = w.double()
for m in (1, 8, 16):
    bad = 0
    for b0 in range(0, len(cols_all), m):
        cs = cols_all[b0:b0 + m]
        x = torch.zeros((m, K), device=dev)
        for i, c in enumerate(cs):
            x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
        x = x.to(torch.bfloat16)
        out = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
        S._run(st, "qkv_gate", PICKS[m], x, out); torch.cuda.synchronize()
        r = (x.double() @ wd.t()).to(torch.bfloat16).double()
        if float((out.double() - r).abs().max()) != 0.0:
            bad += 1
    print(f"rd pick m={m} {PICKS[m]}: {bad} of {(len(cols_all) + m - 1) // m} injected-column batches not exact", flush=True)
