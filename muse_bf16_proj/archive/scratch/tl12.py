"""usage: python scratch/tl12.py sub_v12.py layer m   (per-warp globaltimer stamps)"""
import importlib.util, sys, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
path, layer, m = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); sys.modules['sub'] = sub; spec.loader.exec_module(sub)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = sub.prepare(W)
G = 132
dbg = torch.zeros(G * 16 * 8, dtype=torch.int64, device='cuda')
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
names = ["start", "batch0 issued", "first mma", "loop end", "after sync", "stores issued", "quadsum done", "sync2 done"]
res = []
for rep in range(7):
    dbg.zero_(); FL.sum()
    g.replay(); torch.cuda.synchronize()
    res.append(dbg.view(G * 16, 8).cpu())
for d in res[-2:]:
    t0 = d[:, 0][d[:, 0] > 0].min()
    print('---')
    for i, nm in enumerate(names):
        col = d[:, i]; col = col[col > 0]
        if col.numel():
            r = (col - t0).float() / 1000.0
            q = torch.quantile(r, torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0]))
            print(f'  {nm:18s} ' + ' '.join(f'{v:6.2f}' for v in q.tolist()) + f'  (n={col.numel()})')
