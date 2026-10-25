"""wg_bench for qkv/pr(compressed) and unp(SS) at T=1, 32 for several submission variants (timing only)."""
import sys, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def timeg(g, reps=30):
    ts = []
    for _ in range(reps):
        flush.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
def graph(fn):
    fn(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x0 = torch.zeros(1, device='cuda'); fixed = timeg(graph(lambda: x0.add_(1)), 50)
first = True
for path in sys.argv[1:]:
    spec = importlib.util.spec_from_file_location('sub' + path[-12:-3], path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
    ext = sub._load()
    if first:
        qc = sub._ct_compress(w["qkv_gate"].contiguous()); ut = sub._pack_tiles(w["unpooler"].contiguous())
        first = False
    nz = torch.empty(0, device='cuda')
    row = []
    for name, N, K in (("qkv", 2304, 8192), ("unp", 8192, 4096)):
        for T in (1, 32):
            x = torch.randn(T, K, device='cuda').to(torch.bfloat16); o = torch.zeros(T, N, device='cuda')
            if name == "qkv": g = graph(lambda: ext.wgemmc(*qc, x, o, o, N, N, 1, nz, 10))
            else: g = graph(lambda: ext.wgemm(ut, x, o, o, N, N, 1, nz, 6))
            row.append(f"{name} T={T}: {timeg(g) - fixed:5.1f}")
    print(path.split('/')[-1], " | ".join(row), flush=True)
