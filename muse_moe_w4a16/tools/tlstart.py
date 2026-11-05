"""Startup timeline (median over CTAs) of a traced submission on generated inputs: python tools/tlstart.py sub.py bs seed"""
import sys, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for bs in [int(x) for x in sys.argv[2].split(',')]:
    d = ref.generate_input(bs, 'ep8', int(sys.argv[3]), device='cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize(); flush.sum(); torch.cuda.synchronize()
    sub.kernel_fn(d, st); torch.cuda.synchronize()
    tr = sub._module().get_trace().view(132, 128).double()
    t0 = tr[:, 0].min()
    rel = (tr - t0) / 1000.0
    names = [(66, 'init'), (68, 'bo0'), (69, 'bo1'), (61, 'rng0'), (92, 'cons_in'), (90, 'cnt'), (91, 'bar'), (63, 'pairs'), (65, 'loop'), (2, 'data0'), (64, 'pack'), (60, 'red0'), (62, 'rng1'), (5, 'consdone'), (7, 'end')]
    line = f'bs {bs}:'
    for k, nm in names:
        col = rel[:, k]; col = col[(col > -1) & (col < 5000)]
        if len(col): line += f' {nm} {col.median():.1f}'
    print(line, flush=True)
