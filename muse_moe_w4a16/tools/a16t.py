"""A16 unit cycle split per warp (A16T build): MMA block / first post / second post, mean per A16 unit (CTAs with A16 units)."""
import sys, importlib.util, torch, fcntl, re, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
sub.EXTRA_FLAGS = ['-DA16S', '-DNSLOT_N=3', '-DA16T', '-DMOE_RT']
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
for b in range(132):
    n = int(tr[b, 13])
    if n <= 0 or n > 10000: continue
    row = []
    for wp in range(8):
        c = [int(tr[b, 10 + 4 * wp + q]) for q in range(4)]
        if c[3] > 0: row.append(f'w{wp}:{c[0]/c[3]:.0f}/{c[1]/c[3]:.0f}/{c[2]/c[3]:.0f}/dw {int(tr[b, 50 + wp])/c[3]:.0f}')
    print(f'cta {b} A16 units {n}: cycles per unit mma/post1/post2 ' + ' '.join(row[:3]))
    print(f'   fills per warp {[int(tr[b, 70 + wp]) for wp in range(8)]} cycles per fill {[int(tr[b, 60 + wp]) // max(1, int(tr[b, 70 + wp])) for wp in range(8)]}')
    if b > 16: break
