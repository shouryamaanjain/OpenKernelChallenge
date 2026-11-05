"""Per-stage cycles (clock64) of each CTA's first W unit (MOE_WT: slots 60 + st = wait << 20 | compute), median over CTAs.
usage: python tools/wstage2.py sub.py shape"""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
sub.EXTRA_FLAGS = ['-DMOE_WT']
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
for s_ in range(32):
    v = [int(tr[b, 60 + s_]) for b in range(132)]
    v = [x for x in v if 0 < x < (1 << 40)]
    if not v: continue
    wt = sorted((x >> 20) & 0xFFFFF for x in v); cp = sorted(x & 0xFFFFF for x in v)
    print(f'stage {s_:2d}: wait med {wt[len(wt)//2]:6d} p90 {wt[int(len(wt)*0.9)]:6d} | compute med {cp[len(cp)//2]:6d} p90 {cp[int(len(cp)*0.9)]:6d} cycles (n {len(v)})')
