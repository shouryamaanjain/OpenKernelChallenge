"""usage: python scratch/tl.py sub_vN.py layer m"""
import importlib.util, sys, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
path, layer, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); sys.modules['sub'] = sub; spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = sub.prepare(W)
G = st['G']
dbg = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
data = ref.generate_input(m, layer, seed=3)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
st['dbg'] = dbg
out = sub.kernel_fn(data, st); torch.cuda.synchronize()
print(ref.check_implementation(data, out, W))
g = torch.cuda.CUDAGraph()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s): sub.kernel_fn(data, st)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
with torch.cuda.graph(g): sub.kernel_fn(data, st)
rows = []
for rep in range(5):
    dbg.zero_(); dbg.view(G, 16)[:, 8] = 2**62; FL.sum()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); g.replay(); b.record(); torch.cuda.synchronize()
    d = dbg.view(G, 16).cpu()
    t0 = d[:, 0].min()
    rel = (d - t0).float() / 1000.0
    rel[(d == 0) | (d == 2**62)] = float('nan')
    rows.append((a.elapsed_time(b) * 1e3, rel))
for ev, rel in rows[-2:]:
    print(f'event time {ev:.2f} us')
    names = ['start', 'esc done', 'warp0 done', 'lastwarp done', 'mid seg done', 'all done', 'saw last arrive', 'seg0 done', 'first unit ready', 'last unit ready', 'last copy issued']
    for i, nm in enumerate(names):
        col = rel[:, i]; col = col[~torch.isnan(col)]
        if col.numel():
            print(f'  {nm:14s} min {col.min():6.2f} med {col.median():6.2f} max {col.max():6.2f}  (n={col.numel()})')
