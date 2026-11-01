import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
w = W["qkv_gate"]
B = 137447342197
for m in (1, 8, 4):
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    if m > 1: x[0].zero_(); x[0, 4321] = 2.0 ** 3
    outs = {}
    for nm, ch in (('OB2', ('rd', 1, 1, 16, 1, B)), ('OB1', ('rd', 1, 1, 16, 1, B & ~4)), ('BQ', ('rd', 1, 1, 16, 1, (B & ~4) | (1 << 24)))):
        out = torch.empty(m, 2304, device='cuda', dtype=torch.bfloat16)
        for rep in range(3):
            M._run(st, 'qkv_gate', ch, x, out); torch.cuda.synchronize()
        outs[nm] = out.float()
    refo = (x.double() @ w.double().t()).float()
    print('OB2 == OB1', torch.equal(outs['OB2'], outs['OB1']), 'OB2 == BQ', torch.equal(outs['OB2'], outs['BQ']))
    d = (outs['OB2'] - outs['BQ']).abs()
    bad = (d > 0).nonzero()
    rows = sorted(set(bad[:, 1].tolist()))
    print(f"m={m}: differing elements {bad.shape[0]}, rows {rows[:10]}{'...' if len(rows) > 10 else ''} (extra strips are rows >= 2112), "
          f"tokens {sorted(set(bad[:, 0].tolist()))[:8]}; max |OB1 - ref| {float((outs['OB1'] - refo).abs().max()):.3e} max |BQ - ref| {float((outs['BQ'] - refo).abs().max()):.3e}", flush=True)
