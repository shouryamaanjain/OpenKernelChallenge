"""Per-stage timeline (warp 0) of each CTA's first W unit: wait start, data ready (slots 70.. of the trace)."""
import sys, json, importlib.util, torch, fcntl, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**cases['benchmarks'][int(sys.argv[2])], device='cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush.sum(); torch.cuda.synchronize()
sub.kernel_fn(d, st); torch.cuda.synchronize()
fcntl.flock(lk, fcntl.LOCK_UN)
tr = sub._module().get_trace().view(132, 128).cpu().long()
nv = tr[:, 117]
waits, comps = [], []
for b in range(132):
    if int(tr[b, 71]) <= 0: continue
    for s in range(23):
        ws, dr, ws2 = int(tr[b, 70 + 2 * s]), int(tr[b, 71 + 2 * s]), int(tr[b, 72 + 2 * s])
        if ws <= 0 or dr <= 0 or ws2 <= 0: break
        waits.append((dr - ws) / 1000.0); comps.append((ws2 - dr) / 1000.0)
print('first-W-unit nv:', sorted(set(int(x) for x in nv.tolist() if x > 0)))
q = lambda v: f'{min(v):.3f}/{statistics.median(v):.3f}/{max(v):.3f}' if v else '-'
print('per stage: data wait', q(waits), ' compute (data ready -> next wait)', q(comps), ' samples', len(comps))
