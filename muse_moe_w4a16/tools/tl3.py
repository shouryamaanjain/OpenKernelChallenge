"""Timeline of one cold-L2 graph replay from the kernel's globaltimer trace (v30+ trace points).
usage: python tools/tl.py sub.py bench_index [reps]"""
import sys, json, importlib.util, torch, fcntl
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
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
res = []
for rep in range(int(sys.argv[3]) if len(sys.argv) > 3 else 5):
    flush.sum(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record(); torch.cuda.synchronize()
    res.append(a.elapsed_time(b) * 1e3)
fcntl.flock(lk, fcntl.LOCK_UN)
print('event times (us):', ' '.join(f'{x:.1f}' for x in res))
tr = sub._module().get_trace().view(132, 128).cpu().long()
t0 = int(tr[:, 0][tr[:, 0] > 0].min())
def col(i):
    v = tr[:, i]; v = v[v > 0]
    return (v - t0).double() / 1000.0 if v.numel() else None
for i, nm in [(0, 'start'), (1, 'routed'), (110, 'first TMA'), (2, 'unit0 data'), (3, 'first W2 data'), (5, 'consumers done'),
              (126, 'combine it0 a'), (127, 'combine it0 b'), (6, 'combine done'), (7, 'CTA end')]:
    c = col(i)
    if c is None: continue
    print(f'{nm:15s} min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} us')
# per-CTA item completion gaps (warp 0): largest gap and where
gaps = []
for b in range(132):
    ts = [int(tr[b, 10 + k]) for k in range(30) if tr[b, 10 + k] > 0]
    ts = [(t - t0) / 1000 for t in ts]
    if len(ts) > 1:
        dd = [ts[k + 1] - ts[k] for k in range(len(ts) - 1)]
        k = max(range(len(dd)), key=lambda q: dd[q])
        gaps.append((dd[k], k, len(ts), b))
gaps.sort()
if gaps:
    med = gaps[len(gaps) // 2]
    print(f'largest item gap per CTA: median {med[0]:.2f} us (at item {med[1]} of {med[2]}), max {gaps[-1][0]:.2f} us (CTA {gaps[-1][3]})')
for b in (0, 66, 131):
    print(f'cta {b:3d} unit3 post by warp:', ' '.join(f'{(int(tr[b, 90 + w]) - t0) / 1000:.1f}' for w in range(8)))
    print(f'cta {b:3d} unit6 post by warp:', ' '.join(f'{(int(tr[b, 98 + w]) - t0) / 1000:.1f}' for w in range(8)))
    rs = [(int(tr[b, 70 + 2 * k]) - t0) / 1000 for k in range(18) if tr[b, 70 + 2 * k] > 0]
    re_ = [(int(tr[b, 71 + 2 * k]) - t0) / 1000 for k in range(18) if tr[b, 71 + 2 * k] > 0]
    print(f'cta {b:3d} reducer sum :', ' '.join(f'{x:.1f}' for x in rs))
    print(f'cta {b:3d} reducer epi :', ' '.join(f'{x:.1f}' for x in re_))
    ts = [(int(tr[b, 10 + k]) - t0) / 1000 for k in range(30) if tr[b, 10 + k] > 0]
    print(f'cta {b:3d} items done:', ' '.join(f'{x:.1f}' for x in ts[:40]))
for i, nm in [(111, 'W2#0 B ready'), (112, 'W2#0 mma done'), (113, 'W2#0 posted'), (114, 'e0 W13 complete')]:
    c = col(i)
    if c is None: continue
    print(f'{nm:15s} min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} us')
for i, nm in [(115, 'U0 start'), (116, 'U0 B loaded'), (117, 'U0 mma done'), (10, 'U0 posted')]:
    c = col(i)
    if c is None: continue
    print(f'{nm:15s} min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} us')
for i, nm in [(4, 'reducer done'), (8, 'red. fenced')]:
    c = col(i)
    if c is None: continue
    print(f'{nm:15s} min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} us')

v = tr[:, 9]
v = v[(v > 0) & (v < 100000)]
if v.numel(): print('combine polls (token 0 of each CTA): max', int(v.max()), 'median', int(v.median()))

for i in [2, 10, 3, 59, 55, 56, 57, 58, 40, 41, 43, 44]:
    c = col(i)
    if c is None: continue
    print(f'slot {i}: min {c.min():7.2f} med {c.median():7.2f} max {c.max():7.2f} us')
v=tr[:,42]; print('ph0 first claim u: median', int(v.median()), 'max', int(v.max()))
