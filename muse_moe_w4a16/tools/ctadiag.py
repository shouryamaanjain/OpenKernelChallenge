"""Per-CTA item counts / done times of a traced build (MOE_TRACE + MOE_IT) on a diag routing.
usage: python tools/ctadiag.py sub.py shape [flags...]"""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
sub.EXTRA_FLAGS = ['-DMOE_IT'] + sys.argv[3:]
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda'); st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
bs, counts = ns['_DIAG_COUNTS'][sys.argv[2]]
d = ns['_diag_inputs'](bs, counts, 'cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): sub.kernel_fn(d, st)
flush.mul_(1.0000001); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
tr = sub._module().get_trace().view(132, 128).cpu().long()
t0 = int(tr[:, 0][tr[:, 0] > 0].min())
done = [(int(tr[b, 5]) - t0) / 1000.0 for b in range(132)]
ni = []; k1 = []
for b in range(132):
    n = 0; nk = [0, 0, 0, 0, 0]
    for k in range(100):
        v = int(tr[b, 10 + k])
        if v < t0 or v - t0 > 5000000: break
        n += 1; nk[v & 7 if (v & 7) < 5 else 0] += 1
    ni.append(n); k1.append(nk)
order = sorted(range(132), key=lambda b: done[b])
print(f'done min/med/max {min(done):.1f}/{statistics.median(done):.1f}/{max(done):.1f} us; items min/med/max {min(ni)}/{statistics.median(ni)}/{max(ni)}')
for b in order[:3] + order[-6:]:
    print(f'  cta {b:3d} done {done[b]:6.1f} items {ni[b]:3d} kinds(a/A/w/W) {k1[b][1]}/{k1[b][2]}/{k1[b][3]}/{k1[b][4]}')
