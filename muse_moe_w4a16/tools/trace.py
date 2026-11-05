"""Timeline of one graph replay (cold L2) from the kernel's globaltimer trace.
usage: python tools/trace.py sub.py bench_index"""
import sys, json, importlib.util, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)
sub.TRACE = True
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
case = cases['benchmarks'][int(sys.argv[2])]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
d = ref.generate_input(**case, device='cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    sub.kernel_fn(d, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
with torch.cuda.graph(g):
    sub.kernel_fn(d, st)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
import fcntl
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
res = []
for rep in range(5):
    flush.sum(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record(); torch.cuda.synchronize()
    res.append(a.elapsed_time(b) * 1e3)
fcntl.flock(lk, fcntl.LOCK_UN)
print('event times (us):', ' '.join(f'{x:.1f}' for x in res))
tr = sub._module().get_trace().view(132, 128).cpu().long()
t0 = int(tr[:, 0][tr[:, 0] > 0].min())
def col(i):
    v = tr[:, i]
    v = v[v > 0]
    return (v - t0).float() / 1000.0 if v.numel() else None
names = {30: 'n8 partial', 31: 'n8 pfull ok', 32: 'n8 epi done', 34: 'n16 partial', 35: 'n16 pfull ok', 36: 'n16 epi done', 37: 'n7 iter end', 38: 'n8 iter end', 39: 'n9 iter end', 20: 'tma0 issue', 21: 'tma1 issue', 22: 'tma2 issue', 23: 'tma3 issue', 24: 'tma4 issue', 25: 'tma5 issue', 26: 'tma6 issue', 54: 'w0 desc', 55: 'w0 B ready', 56: 'w0 mma done', 57: 'w0 partial', 58: 'w0 red wait', 59: 'w1 desc', 60: 'w1 B ready', 61: 'w1 mma done', 62: 'w1 partial', 0: 'start', 1: 'routed', 2: 'unit0 data', 3: 'unit1 data', 4: 'unit2 data', 5: 'unit3 data', 6: 'unit4 data',
         10: 'unit8 data', 32: 'g1 signal', 33: 'g1 ready', 50: 'loop done', 51: 'barrier done', 52: 'end'}
for i, nm in names.items():
    c = col(i)
    if c is None: continue
    print(f'{nm:14s} n={c.numel():3d} min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} us')
for n in range(3):
    vals = []
    for w in range(8):
        c = col(32 + 8 * n + w)
        vals.append(f'{float(c.median()):6.2f}' if c is not None else '   -  ')
    print(f'unit {n + 4} partial posted by warp (median over CTAs):', ' '.join(vals))
for n in range(2):
    for nm, base in (('pre-full', 64), ('full ok', 80), ('mma done', 96)):
        vals = []
        for w in range(8):
            c = col(base + 8 * n + w)
            vals.append(f'{float(c.median()):6.2f}' if c is not None else '   -  ')
        print(f'unit {n} {nm:9s} by warp:', ' '.join(vals))
c = None
import torch as _t
lw = tr[:, 40:48]
lw = lw[lw > 0]
if lw.numel():
    v = (lw - t0).float() / 1000
    print(f'consumer loops end: min {v.min():.2f} med {v.median():.2f} max {v.max():.2f}')
    per_cta = ((tr[:, 40:48].max(dim=1).values - t0).float() / 1000)
    order = per_cta.argsort(descending=True)[:5].tolist()
    print('latest CTAs:', [(b, round(float(per_cta[b]), 2)) for b in order])
for b in range(2):
    pre = [(int(tr[b, 64 + n]) - t0) / 1000 for n in range(40) if tr[b, 64 + n] > 0]
    ok = [(int(tr[b, 104 + n]) - t0) / 1000 for n in range(24) if tr[b, 104 + n] > 0]
    print(f'cta {b} partial posted (w0):', ' '.join(f'{x:.1f}' for x in pre[:24]))
    print(f'cta {b} reducer done      :', ' '.join(f'{x:.1f}' for x in ok[:24]))
# per-unit data arrival intervals for warp 0 of CTA 0..3
for b in range(3):
    ts = [(int(tr[b, 2 + n]) - t0) / 1000 for n in range(28) if tr[b, 2 + n] > 0]
    print(f'cta {b} unit data times:', ' '.join(f'{x:.1f}' for x in ts))
