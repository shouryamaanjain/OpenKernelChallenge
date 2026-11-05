"""Fine startup / combine timeline of a traced submission (FT slots 90-106) on the lab's diagnostic routings, judge-like
(graph replay after an L2 flush). usage: python tools/ftrace.py sub.py [shapes]"""
import sys, importlib.util, torch, fcntl, re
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
ST = [(90, 'ids'), (91, 'cnt'), (95, 'cpa'), (92, 'bo<'), (111, 'eTMA'), (93, 'bo>'), (94, 'tma0'), (1, 'sync'), (98, 'prod'),
      (99, 'load'), (110, 'pTMA'), (96, 'regs'), (97, 'cpw'), (113, 'cloop'), (100, 'full0'), (2, 'B0'), (101, 'mma0'),
      (102, 'post0'), (10, 'U0')]
TL = [(5, 'cdone'), (126, 'c<'), (103, 'zld'), (127, 'zok'), (104, 'bar'), (107, 'coef'), (108, 'r0fma'), (109, 'r0st'), (105, 'wsum'), (106, 'st'), (6, 'c>'), (4, 'red'), (7, 'end')]
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    for rep in range(3):
        flush.sum(); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        tr = sub._module().get_trace().view(132, 128).double()
        t0 = tr[:, 0][tr[:, 0] > 0].min()
        rel = (tr - t0) / 1000.0
        def med(k):
            c = rel[:, k]; c = c[(tr[:, k] >= t0) & (c < 5000)]
            return f'{c.median():.2f}' if len(c) else '-'
        print(f'{name} r{rep} start: ' + ' '.join(f'{nm} {med(k)}' for k, nm in ST), flush=True)
        # tail: the CTA that ends last
        end = rel[:, 7].clone(); end[tr[:, 7] < t0] = -1
        b = int(end.argmax())
        def at(k):
            v = rel[b, k].item()
            return f'{v:.2f}' if tr[b, k] >= t0 else '-'
        units_done = rel[:, 5][tr[:, 5] >= t0]
        print(f'{name} r{rep} tail cta {b}: last-units-done {units_done.max():.2f} | ' + ' '.join(f'{nm} {at(k)}' for k, nm in TL), flush=True)
