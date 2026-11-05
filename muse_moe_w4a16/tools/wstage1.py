"""Stage-by-stage timeline of each CTA's first W unit (slots 70 + 2 st: stage wait start, 71 + 2 st: data ready, st < 24)
on a lab diagnostic routing. usage: python tools/wstage1.py sub.py shape"""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
bs, counts = ns['_DIAG_COUNTS'][sys.argv[2]]
d = ns['_diag_inputs'](bs, counts, 'cuda')
for _ in range(2): sub.kernel_fn(d, st)
torch.cuda.synchronize()
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): sub.kernel_fn(d, st)
flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
tr = sub._module().get_trace().view(132, 128).cpu().long()
t0 = int(tr[:, 0][tr[:, 0] > 0].min())
waits, comps = [[] for _ in range(24)], [[] for _ in range(24)]
for b in range(132):
    for s in range(24):
        a, r = int(tr[b, 70 + 2 * s]), int(tr[b, 71 + 2 * s])
        if a < t0 or r < t0 or a - t0 > 5e6: continue
        waits[s].append((r - a) / 1000)
        if s + 1 < 24 and int(tr[b, 70 + 2 * s + 2]) >= t0:
            comps[s].append((int(tr[b, 70 + 2 * s + 2]) - r) / 1000)
print('stage: median wait for data (us) | median compute (data ready -> next stage start)')
for s in range(24):
    if waits[s]:
        print(f'{s:2d}: wait {statistics.median(waits[s]):5.2f} (max {max(waits[s]):5.2f}) | compute {statistics.median(comps[s]) if comps[s] else float("nan"):5.2f}')
