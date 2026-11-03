"""W path on K copies of its WGS weight layout (state['ext']['w'][12:14]) at different addresses: placement spread.
usage: python scratch/w_place.py K bs [bs ...]  (env GRID=n: W grid override)"""
import sys, os, statistics, importlib.util, torch, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as R
spec = importlib.util.spec_from_file_location('sub', 'sub_v277.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = R.generate_weights(R.WEIGHTS_SEED)
st = sub.prepare(w)
G = int(os.environ.get('GRID', '0'))
if G:
    st['ext']['grid'] = G
K = int(sys.argv[1]); bss = [int(x) for x in sys.argv[2:]]
base = list(st['ext']['w'][12:14])
copies = [base]
pads = []
for k in range(1, K):
    pads.append(torch.empty((k * 11 + 5) << 20, dtype=torch.uint8, device='cuda'))
    copies.append([t.clone() for t in base])
print('bases:', [hex(c[0].data_ptr()) for c in copies], flush=True)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for bs in bss:
    d0 = R.generate_input(bs, 'ep8', seed=1)
    bufs = {k: v.clone() for k, v in d0.items() if torch.is_tensor(v)}
    data = dict(bufs); data['config'] = d0['config']
    gs = []
    for c in copies:
        st['ext']['w'][12:14] = c
        sub.kernel_fn(data, st); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            sub.kernel_fn(data, st)
        gs.append(g)
    for ps in range(2):
        res = [[] for _ in range(K)]
        for i in range(60):
            d = R.generate_input(bs, 'ep8', seed=52000 + 1000 * bs + i)
            for k_, v in bufs.items():
                v.copy_(d[k_])
            order = list(range(K)); order = order[i % K:] + order[:i % K]
            for k in order:
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[k].replay(); b.record(); torch.cuda.synchronize()
                res[k].append(a.elapsed_time(b) * 1e3)
        m = [statistics.median(r) for r in res]
        print(f"bs{bs} pass {ps}: " + " | ".join(f"c{k} {v:.2f}" for k, v in enumerate(m)) + f" | spread {(max(m) / min(m) - 1) * 100:.2f}%", flush=True)
