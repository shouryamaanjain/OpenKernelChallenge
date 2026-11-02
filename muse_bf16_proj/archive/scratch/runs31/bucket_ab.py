# Per-bucket A/B (H100, cold 256 MB read flush before each replay, interleaved, median of REPS): every candidate of the
# given buckets; dense-x error vs float64 and BF16 equality with the bucket's first candidate; prints sorted by time.
#   (container, under the GPU lock) python scratch/runs31/bucket_ab.py <module.py> layer:m [layer:m ...]
import importlib.util, sys, os, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
REPS = int(os.environ.get('REPS', 101))
bks = [(a.split(':')[0], int(a.split(':')[1])) for a in sys.argv[2:]]
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = sorted({l for l, _ in bks})
M.CANDS = {k: v for k, v in M.CANDS.items() if k in bks}
st = M.prepare(W)
PWARM = float(os.environ.get('PWARM', '0'))   # partial warm: after the flush, re-touch this fraction of the candidate's weight buffer (interleaved 1 MB chunks)
_ext = M._get_ext(); _last = {}
if PWARM > 0:
    _rd = _ext.rd_run
    def _rd_wrap(*a):
        _last['w'] = a[0]
        return _rd(*a)
    _ext.rd_run = _rd_wrap
def _touch_view(w):   # every k-th 1 MB chunk of the buffer, k = round(1 / PWARM)
    if w is None or PWARM <= 0: return None
    b = w.reshape(-1).view(torch.uint8)
    n = (b.numel() // (1 << 20)) * (1 << 20)
    if n == 0: return None
    k = max(1, round(1 / PWARM))
    return b[:n].view(-1, 1 << 20)[0::k].view(torch.int32)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
z = torch.zeros(1, device='cuda'); gfix = M._graph(lambda: z.add_(1))
for layer, m in bks:
    N, K = W[layer].shape
    n = 1024 if (layer == 'unpooler' and m <= 8) else N
    w = W[layer][:n]
    x = torch.randn((m, K), generator=torch.Generator(device='cuda').manual_seed(9 + m), device='cuda').to(torch.bfloat16)
    r = x.double() @ w.double().t()
    cands = M.CANDS[(layer, m)]
    outs = [torch.empty((m, n), dtype=torch.bfloat16, device='cuda') for _ in cands]
    ok = []
    tv = []
    for c, o in zip(cands, outs):
        try:
            _last['w'] = None
            M._run(st, layer, c, x, o); torch.cuda.synchronize(); ok.append(True); tv.append(_touch_view(_last.get('w')))
        except Exception as e:
            print(f"{layer} m={m} {c}: FAILED {str(e)[:120]}", flush=True); ok.append(False); tv.append(None)
    idx = [i for i in range(len(cands)) if ok[i]]
    gs = [M._graph(lambda c=cands[i], o=outs[i]: M._run(st, layer, c, x, o)) for i in idx]
    ev = [[] for _ in gs + [gfix]]
    for rep in range(REPS):
        order = list(range(len(gs) + 1)) if rep % 2 == 0 else list(reversed(range(len(gs) + 1)))
        for j in order:
            FL.sum()
            if PWARM > 0 and j < len(gs) and tv[idx[j]] is not None: tv[idx[j]].sum()   # partial warm (outside the timed span)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); (gs + [gfix])[j].replay(); b.record(); ev[j].append((a, b))
    torch.cuda.synchronize()
    t = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    rows = []
    for k, i in enumerate(idx):
        err = float((outs[i].double() - r).abs().max() / r.abs().max()); eq = float((outs[i] == outs[idx[0]]).double().mean())
        rows.append((t[k] - t[-1], cands[i], err, eq))
    for tt, c, err, eq in sorted(rows, key=lambda q: q[0]):
        wr = 1 << ((c[5] >> 11) & 3) if c[0] == 'rd' and len(c) > 5 else 0
        print(f"{layer} m={m} {tt:6.2f} us | {c[1:5]} WR{wr} {c[5] if len(c) > 5 else ''} | err {err:.1e} eq {eq:.3f}", flush=True)
