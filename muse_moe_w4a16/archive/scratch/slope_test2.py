"""Per-unit cost by slope: bs-1 routings with exactly E local experts (E = 2, 4, 8), timed paired (cold L2 before each
replay) for v338's D1K, the A path (_own_kernel_fn, M = 1) and D8K (M = 1). The slope of time vs E (768 units per
expert over the grid) is each kernel's per-unit cost; the intercept its fixed cost.
usage (container, GPU lock): python scratch/slope_test.py [grid] [reps]"""
import os, sys, importlib.util, statistics, time
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref

grid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 120
spec = importlib.util.spec_from_file_location('v341p', '/work/muse_moe_w4a16/sub_v341p.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
spec2 = importlib.util.spec_from_file_location('d8k', '/work/muse_moe_w4a16/dev/d8k/d8k.py')
d8 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(d8)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
own = m._own_prepare(w)
if grid:
    own['grid'] = grid
d1mod = m._d1k_module(list(m._D1K_FLAGS) + [f for f in os.environ.get('D1FLAGS', '').split() if f]); s1 = m._d1k_state(dev)
d8mod = d8.d8k_module(list(d8.D8K_FLAGS) + [f for f in os.environ.get('D8FLAGS', '').split() if f]); s8 = d8.d8k_state(dev)
gen = torch.Generator(device='cpu').manual_seed(123)


def synth(E, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    loc = torch.randperm(32, generator=g)[:E]
    far = 32 + torch.randperm(224, generator=g)[:8 - E]
    ids = torch.cat([loc, far])[torch.randperm(8, generator=g)].to(torch.int32).view(1, 8)
    tw = torch.rand((1, 8), generator=g); tw = tw / tw.sum()
    x = torch.randn((1, 4096), generator=g).to(torch.bfloat16)
    return {'hidden_states': x.to(dev), 'topk_ids': ids.to(dev), 'topk_weights': tw.float().to(dev),
            'config': {'bs': 1, 'local_start': 0, 'local_count': 32}}


d0 = synth(2, 1)
sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
sd = {'hidden_states': sx, 'topk_ids': sid, 'topk_weights': stw, 'config': d0['config']}
o1 = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev); o8 = torch.empty_like(o1)
fns = {
    'd1k': lambda: m._d1k_run(d1mod, sd, own, s1, o1),
    'apath': lambda: m._own_kernel_fn(sd, own),
    'd8k': lambda: d8.d8k_run(d8mod, sd, own, s8, o8),
}
graphs = {}
for k, f in fns.items():
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    graphs[k] = g
flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
res = {k: {} for k in fns}
for E in (2, 4, 8):
    for r in range(reps):
        d = synth(E, 1000 * E + r)
        sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
        order = list(fns)
        order = order[r % 3:] + order[:r % 3]
        for k in order:
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); graphs[k].replay(); e1.record(); torch.cuda.synchronize()
            res[k].setdefault(E, []).append(e0.elapsed_time(e1) * 1e3)
G = own['grid']
for k in fns:
    med = {E: statistics.median(v) for E, v in res[k].items()}
    slope = (med[8] - med[2]) / 6.0  # us per expert
    upc = 768.0 / G  # units per CTA per expert
    print('%-6s E=2 %.2f  E=4 %.2f  E=8 %.2f us | per expert %.2f us -> per unit %.3f us | intercept (E=0) %.2f us' %
          (k, med[2], med[4], med[8], slope, slope / upc, med[2] - 2 * slope), flush=True)
