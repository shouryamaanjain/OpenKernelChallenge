# Per-CTA end times (H100, cold) of the qkv m=16 pick in a probe build (RD_TL stamps): are the extra strips' CTAs
# (blockIdx >= 528 = strips 132..143 x 4 cluster ranks) or the SMs with 5 CTAs the late ones?
import importlib.util, sys, torch, collections
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
M.LAYER_NAMES = ['qkv_gate']
M.CANDS = {k: v for k, v in M.CANDS.items() if k == ('qkv_gate', 16)}
M._tl4 = lambda st, w: None
st = M.prepare(W)
ext = M._get_ext()
ch = ('rd', 2, 1, 4, 4, 13511073768457315)
x = torch.randn(16, 8192, device='cuda').to(torch.bfloat16); out = torch.empty(16, 2304, device='cuda', dtype=torch.bfloat16)
fl = torch.empty(64 << 20, device='cuda')
agg = collections.defaultdict(list)
for rep in range(12):
    fl.sum(); torch.cuda.synchronize()
    M._run(st, 'qkv_gate', ch, x, out); torch.cuda.synchronize()
    g = ext.rd_tl_get(576).view(576, 8).double()
    t0 = g[:, 0].min(); end = (g[:, 4] - t0) / 1e3; sm = g[:, 5].long()
    if rep < 2: continue
    cnt = collections.Counter(sm.tolist())
    for b in range(576):
        agg['extra' if b >= 528 else 'main'].append(float(end[b]))
        agg[f'sm{cnt[int(sm[b])]}'].append(float(end[b]))
    agg['max'].append(float(end.max())); agg['med'].append(float(end.median()))
for k, v in sorted(agg.items()):
    v = sorted(v); print(f"{k:6s} n {len(v):5d} med {v[len(v) // 2]:.2f} p90 {v[int(len(v) * 0.9)]:.2f} max {v[-1]:.2f}")
