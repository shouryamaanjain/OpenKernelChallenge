"""D1K B-switch profile (D1_PROF + D1_SWPROF): per CTA, the consumer warps' switch count, total switch cycles and
bflag-wait cycles. usage: D1FLAGS='...' python scratch/d1swprof.py [grid] [E]"""
import os, sys, importlib.util, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
grid = int(sys.argv[1]) if len(sys.argv) > 1 else 80
E = int(sys.argv[2]) if len(sys.argv) > 2 else 4
spec = importlib.util.spec_from_file_location('v338', '/work/muse_moe_w4a16/sub_v338.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
own = m._own_prepare(w)
if grid: own['grid'] = grid
fl = list(m._D1K_FLAGS) + ['-DD1_PROF', '-DD1_SWPROF'] + [f for f in os.environ.get('D1FLAGS', '').split() if f]
d1mod = m._d1k_module(fl); s1 = m._d1k_state(dev)
G = own['grid']
def synth(E, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    loc = torch.randperm(32, generator=g)[:E]
    far = 32 + torch.randperm(224, generator=g)[:8 - E]
    ids = torch.cat([loc, far])[torch.randperm(8, generator=g)].to(torch.int32).view(1, 8)
    tw = torch.rand((1, 8), generator=g); tw = tw / tw.sum()
    x = torch.randn((1, 4096), generator=g).to(torch.bfloat16)
    return {'hidden_states': x.to(dev), 'topk_ids': ids.to(dev), 'topk_weights': tw.float().to(dev),
            'config': {'bs': 1, 'local_start': 0, 'local_count': 32}}
o1 = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
res = {'nsw': [], 'sw_cyc': [], 'sw_wait': [], 'mma_pu': [], 'n': []}
for r in range(30):
    d = synth(E, 77 + r)
    flush.sum(); torch.cuda.synchronize()
    s1['trace'].zero_()
    m._d1k_run(d1mod, d, own, s1, o1); torch.cuda.synchronize()
    t = s1['trace'].view(-1, 32)[:G].cpu().to(torch.int64)
    for w_ in range(4):
        pr = t[:, 16 + 4 * w_: 20 + 4 * w_]
        nn = (pr[:, 3] >> 40).double().clamp(min=1)
        nsw = (pr[:, 2] >> 40).double().clamp(min=1)
        swt = (pr[:, 2] & ((1 << 40) - 1)).double()
        res['nsw'].append(nsw.median().item()); res['sw_cyc'].append((swt / nsw).median().item())
        res['sw_wait'].append((pr[:, 0].double() / nsw).median().item())
        res['mma_pu'].append((pr[:, 1].double() / nn).median().item()); res['n'].append(nn.median().item())
print('grid %d E %d flags %s' % (G, E, os.environ.get('D1FLAGS', '')))
print('per CTA (median): switches %.1f | cycles per switch %.0f (bflag wait %.0f) | mma/unit %.0f | units %.1f' % tuple(
    statistics.median(res[k]) for k in ('nsw', 'sw_cyc', 'sw_wait', 'mma_pu', 'n')))
