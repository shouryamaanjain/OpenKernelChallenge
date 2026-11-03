"""Is the ~2% gap between dev/d1k.py and v277's embedded D1K code or memory placement?
Times (paired, alternating, cold L2): A = dev D1K on v277's own weights, B = v277 kernel_fn (embedded D1K, same
weights), C = dev D1K on a fresh copy of the weights (other addresses)."""
import sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16'); sys.path.insert(0, '/work/muse_moe_w4a16/dev')
import reference as R, d1k
spec = importlib.util.spec_from_file_location('sub', 'sub_v277.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = R.generate_weights(R.WEIGHTS_SEED)
st = sub.prepare(w)
own = st['own']
flags = list(sub._D1K_FLAGS)
mod = d1k.build(flags)
dst = d1k.make_state(own, 'cuda')
pad = torch.empty(37 << 20, dtype=torch.uint8, device='cuda')  # shift the next allocations
own2 = dict(own); own2['w1'] = own['w1'].clone(); own2['w2'] = own['w2'].clone()
dst2 = d1k.make_state(own2, 'cuda')
d0 = R.generate_input(1, 'ep8', seed=1)
sx, sid, stw = d0['hidden_states'].clone(), d0['topk_ids'].clone(), d0['topk_weights'].clone()
data = {'hidden_states': sx, 'topk_ids': sid, 'topk_weights': stw, 'config': d0['config']}
outA = d1k.run(mod, data, own, dst); outC = d1k.run(mod, data, own2, dst2); outB = sub.kernel_fn(data, st)
torch.cuda.synchronize()
gs = {}
for k, fn in (('A', lambda: d1k.run(mod, data, own, dst)), ('B', lambda: sub.kernel_fn(data, st)), ('C', lambda: d1k.run(mod, data, own2, dst2))):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    gs[k] = g
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
import fcntl
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
res = {k: {} for k in gs}
for i in range(240):
    d = R.generate_input(1, 'ep8', seed=40000 + i)
    sx.copy_(d['hidden_states']); sid.copy_(d['topk_ids']); stw.copy_(d['topk_weights'])
    E = int(((d['topk_ids'] >= 0) & (d['topk_ids'] < 32)).sum())
    ks = ['A', 'B', 'C']
    ks = ks[i % 3:] + ks[:i % 3]
    for k in ks:
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); gs[k].replay(); b.record(); torch.cuda.synchronize()
        res[k].setdefault(E, []).append(a.elapsed_time(b) * 1e3)
for E in sorted(res['A']):
    m = {k: statistics.median(res[k][E]) for k in res}
    print(f"E={E} n {len(res['A'][E])}: A dev/v277-weights {m['A']:.2f} | B v277 embedded {m['B']:.2f} | C dev/copied weights {m['C']:.2f} us", flush=True)
