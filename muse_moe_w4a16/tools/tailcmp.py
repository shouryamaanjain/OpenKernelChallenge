"""Tail of a traced submission on the lab's diagnostic routings (graph replay after an L2 flush): last consumer done,
combine poll start/end on the last CTA, combine end, kernel end (max over CTAs), median of reps.
usage: python tools/tailcmp.py sub.py [shapes] [reps]"""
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
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['d1', 'v1', 'd16n']
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 7
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    rows = []
    for rep in range(reps):
        flush.sum(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        tr = sub._module().get_trace().view(132, 128).double()
        t0 = tr[:, 0][tr[:, 0] > 0].min()
        rel = (tr - t0) / 1000.0
        def mx(k):
            c = rel[:, k][tr[:, k] >= t0]
            return c.max().item() if len(c) else float('nan')
        rows.append((a.elapsed_time(b) * 1e3, mx(5), mx(126), mx(127), mx(6), mx(7)))
    med = [statistics.median(r[i] for r in rows) for i in range(6)]
    print(f'{name:5s} ev {med[0]:6.1f} | units done {med[1]:6.2f} | c126 {med[2]:6.2f} c127 {med[3]:6.2f} | comb end {med[4]:6.2f} | '
          f'kernel end {med[5]:6.2f} | tail {med[5] - med[1]:5.2f}', flush=True)
