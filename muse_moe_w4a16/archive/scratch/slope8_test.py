"""Per-unit cost by slope at bs 8: routings with exactly E local experts (E = 4, 8, 12), 1-2 local picks per token, timed
paired (cold L2) for D8K and the A path (_own_kernel_fn, M = 8). usage: python scratch/slope8_test.py [grid] [reps]"""
import os, sys, importlib.util, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import torch
import reference as ref
grid = int(sys.argv[1]) if len(sys.argv) > 1 else 0
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 100
spec = importlib.util.spec_from_file_location('v338', '/work/muse_moe_w4a16/sub_v338.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
spec2 = importlib.util.spec_from_file_location('d8k', '/work/muse_moe_w4a16/dev/d8k/d8k.py')
d8 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(d8)
dev = 'cuda'
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
own = m._own_prepare(w)
if grid: own['grid'] = grid
d8mod = d8.d8k_module(list(d8.D8K_FLAGS) + [f for f in os.environ.get('D8FLAGS', '').split() if f]); s8 = d8.d8k_state(dev)
M = 8
def synth(E, seed):
    g = torch.Generator(device='cpu').manual_seed(seed)
    perm = torch.randperm(32, generator=g)
    ids = torch.empty((M, 8), dtype=torch.int32)
    for t in range(M):
        loc = [int(perm[t % min(E, 8)])]
        if E > 8 and t < E - 8: loc.append(int(perm[8 + t]))
        far = (32 + torch.randperm(224, generator=g)[:8 - len(loc)]).tolist()
        row = loc + far
        ids[t] = torch.tensor(row, dtype=torch.int32)[torch.randperm(8, generator=g)]
    tw = torch.rand((M, 8), generator=g); tw = tw / tw.sum(-1, keepdim=True)
    x = torch.randn((M, 4096), generator=g).to(torch.bfloat16)
    return {'hidden_states': x.to(dev), 'topk_ids': ids.to(dev), 'topk_weights': tw.float().to(dev),
            'config': {'bs': M, 'local_start': 0, 'local_count': 32}}
d0 = synth(8, 1)
sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
sd = {'hidden_states': sx, 'topk_ids': sid, 'topk_weights': stw, 'config': d0['config']}
o8 = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
fns = {'apath': lambda: m._own_kernel_fn(sd, own), 'd8k': lambda: d8.d8k_run(d8mod, sd, own, s8, o8)}
graphs = {}
for k, f in fns.items():
    f(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        f()
    graphs[k] = g
flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
res = {k: {} for k in fns}
for E in (4, 8, 12):
    for r in range(reps):
        d = synth(E, 1000 * E + r)
        sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
        order = list(fns) if r % 2 == 0 else list(fns)[::-1]
        for k in order:
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); graphs[k].replay(); e1.record(); torch.cuda.synchronize()
            res[k].setdefault(E, []).append(e0.elapsed_time(e1) * 1e3)
        if r == 0:
            ok, msg = ref.check_implementation(d, o8, w)
            if not ok: print('D8K MISMATCH', E, msg, flush=True)
G = own['grid']
for k in fns:
    med = {E: statistics.median(v) for E, v in res[k].items()}
    slope = (med[12] - med[4]) / 8.0
    upc = 768.0 / G
    print('%-6s E=4 %.2f  E=8 %.2f  E=12 %.2f us | per expert %.2f us -> per unit %.3f us | intercept (E=0) %.2f us' %
          (k, med[4], med[8], med[12], slope, slope / upc, med[4] - 4 * slope), flush=True)
