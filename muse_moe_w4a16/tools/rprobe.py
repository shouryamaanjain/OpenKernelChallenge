"""Reducer per-step clock probe (sub_v62rp.py): prints per-unit step durations (cycles) for a few CTAs."""
import sys, json, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = cases['benchmarks'][int(sys.argv[2])]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
d = ref.generate_input(**case, device='cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): sub.kernel_fn(d, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
with torch.cuda.graph(g): sub.kernel_fn(d, st)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
fcntl.flock(lk, fcntl.LOCK_UN)
tr = sub._module().get_trace().view(132, 128).cpu().long() & 0xFFFFFFFF
names = ['loop->wait', 'wait', 'sum', 'arrive', 'epi-compute', 'stores', 'atomic', 'tail']
for b in (0, 40, 66, 100):
    print(f'cta {b}:')
    for n in range(12):
        t = [int(tr[b, 8 * n + k]) for k in range(8)]
        prev = int(tr[b, 8 * (n - 1) + 7]) if n > 0 else t[0]
        d_ = [(t[0] - prev) % (1 << 32)] + [(t[k] - t[k - 1]) % (1 << 32) for k in range(1, 8)]
        print('  unit %2d: ' % n + ' '.join(f'{nm} {x:6d}' for nm, x in zip(names, d_)))
