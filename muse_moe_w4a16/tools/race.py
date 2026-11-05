import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
bs = int(sys.argv[2]); seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1000 + bs
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(bs=bs, sharding='ep8', seed=seed, device='cuda')
r = ref.ref_kernel(d, w).float()
outs = []
for i in range(6):
    o = sub.kernel_fn(d, st).float(); torch.cuda.synchronize(); outs.append(o)
ids = d['topk_ids']
for i, o in enumerate(outs):
    rowerr = (o - r).norm(dim=-1) / r.norm(dim=-1).clamp(min=1e-6)
    bad = (rowerr > 0.01).nonzero().flatten().tolist()
    diff = (o - outs[0]).abs()
    rows = (diff.max(dim=-1).values > 1e-2).nonzero().flatten().tolist()
    print(f'call {i}: rel {float((o-r).norm()/r.norm()):.3e} worst row {float(rowerr.max()):.3e} bad rows {bad[:8]} rows differing from call0 {rows[:8]}')
    for t in rows[:3]:
        cols = (diff[t] > 1e-2).nonzero().flatten()
        print('   tok', t, 'experts', [int(e) for e in ids[t] if e < 32], 'ndiff', cols.numel(), 'cols', cols[:10].tolist(), 'err vs ref call0/this', float(((outs[0][t]-r[t]).norm()/r[t].norm())), float(((o[t]-r[t]).norm()/r[t].norm())))
