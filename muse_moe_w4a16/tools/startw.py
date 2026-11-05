"""(W-shape slots) Startup timeline of a traced submission on the lab's diagnostic routings (graph replay after an L2 flush), medians
over CTAs and reps: routed/schedule (1), early TMA (111), pairs (112), consumer loop (113), first data+B (2), first
unit done (10), consumers done max (5), end max (7). usage: python tools/startcmp.py sub.py [shapes] [reps]"""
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
SL = [(111, "eTMA"), (115, "TMA1st"), (112, "pairs"), (116, "packed"), (1, "routed"), (113, "cloop"), (119, "xprep"), (2, "data0"), (10, "U0"), (11, "U1")]
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    rows = []
    for rep in range(reps):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        tr = sub._module().get_trace().view(132, 128).double()
        t0 = tr[:, 0][tr[:, 0] > 0].min()
        rel = (tr - t0) / 1000.0
        def med(k):
            c = rel[:, k][(tr[:, k] >= t0) & ((tr[:, k] - t0) < 5e6)]
            return c.median().item() if len(c) else float('nan')
        def mx(k):
            c = rel[:, k][(tr[:, k] >= t0) & ((tr[:, k] - t0) < 5e6)]
            return c.max().item() if len(c) else float('nan')
        rows.append([a.elapsed_time(b) * 1e3] + [med(k) for k, _ in SL] + [mx(5), mx(7)])
    m = [statistics.median(r[i] for r in rows) for i in range(len(rows[0]))]
    print(f'{name:5s} ev {m[0]:6.1f} | ' + ' '.join(f'{nm} {m[1 + i]:5.2f}' for i, (_, nm) in enumerate(SL)) +
          f' | done {m[-2]:6.2f} end {m[-1]:6.2f}', flush=True)
