"""Per-unit startup timeline (first 8 ring items) of a deep-traced build (sub_*dt.py): producer TMA issue (60+n),
loader arrival (68+n), consumer data ready (76+n), consumer post done (84+n), reducer receive (92+n) and epilogue
done (100+n); median over CTAs. usage: python tools/deepstart.py sub.py [shapes] [reps]"""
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
shapes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['d1', 'v1']
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 5
for name in shapes:
    bs, counts = ns['_DIAG_COUNTS'][name]
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for _ in range(2): sub.kernel_fn(d, st)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): sub.kernel_fn(d, st)
    acc = {}
    for rep in range(reps):
        flush.sum(); torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        tr = sub._module().get_trace().view(132, 128).double()
        t0 = tr[:, 0][tr[:, 0] > 0].min()
        for k in list(range(60, 108)) + [1, 2, 111, 113]:
            c = ((tr[:, k] - t0) / 1000.0)[(tr[:, k] >= t0) & ((tr[:, k] - t0) < 5e6)]
            if len(c): acc.setdefault(k, []).append(c.median().item())
    m = {k: statistics.median(v) for k, v in acc.items()}
    g_ = lambda k: f'{m[k]:5.2f}' if k in m else '   - '
    print(f'{name}: sched {g_(1)} eTMA {g_(111)} cloop {g_(113)} data0(B loaded) {g_(2)}')
    print(f'{name}:  n   TMA  loadr  data   post  rrecv  redone')
    for n in range(8):
        print(f'{name}: {n:2d} ' + ' '.join(g_(b + n) for b in (60, 68, 76, 84, 92, 100)), flush=True)
