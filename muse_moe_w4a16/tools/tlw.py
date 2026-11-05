"""W-shape timeline on a judge routing: per-CTA end, whether it carries W units of the hot expert, phase boundaries.
python tools/tlw.py sub_traced.py bs seed"""
import sys, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
bs, seed = int(sys.argv[2]), int(sys.argv[3])
d = ref.generate_input(bs, 'ep8', seed, device='cuda')
ids = d['topk_ids']; loc = ids[(ids >= 0) & (ids < 32)]
cnt = torch.bincount(loc.long().flatten(), minlength=32)
print('expert token counts (desc):', sorted(cnt[cnt > 0].tolist(), reverse=True))
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    sub.kernel_fn(d, st)
ts = []
for _ in range(5):
    flush.sum(); torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1000)
flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
m = sub._module()
tr = m.get_trace().view(132, 128).double()
t0 = tr[:, 0].min(); rel = (tr - t0) / 1000.0
def q(k):
    c = rel[:, k]; c = c[(c > -1) & (c < 5000)]
    return f'{c.min():.1f}/{c.median():.1f}/{c.max():.1f}' if len(c) else '-'
print(f'graph median {sorted(ts)[2]:.1f} us | data0 {q(2)} first W2 desc {q(3)} consdone {q(5)} end {q(7)}')
nW0, nW1 = tr[:, 122], tr[:, 123]  # W items per phase (trace slots 122/123)
done = rel[:, 5]
order = done.argsort()
for i in list(order[:4]) + list(order[-8:]):
    i = int(i)
    print(f'  cta {i:3d}: W items ph0 {int(nW0[i])} ph1 {int(nW1[i])} items ph0 {int(tr[i,120])} ph1 {int(tr[i,121])} consdone {done[i]:.1f}')
