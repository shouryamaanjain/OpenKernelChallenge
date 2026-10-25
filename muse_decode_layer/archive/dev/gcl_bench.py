"""wgemm_cl (cluster split-K) vs cuBLAS standalone for o / unpooler / qkv / pooler at T=128 (graph replay, cold L2)."""
import sys, importlib.util, torch, statistics, fcntl
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
path = sys.argv[1]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._load()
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
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
mats = {"o": (w["o"].contiguous(), 2), "unp": (w["unpooler"].contiguous(), 2), "qkv": (w["qkv_gate"].contiguous(), 6),
        "pr": (torch.cat([w["pooler"], hi, lo], 0).contiguous(), 3)}
T = int(sys.argv[2]) if len(sys.argv) > 2 else 128
for name, (m, split) in mats.items():
    N, K = m.shape
    pt = sub._pack_tiles(m)
    x = torch.randn(T, K, device='cuda').to(torch.bfloat16)
    o = torch.empty(T, N, device='cuda')
    ext.wgemm_cl(pt, x, o, N, split, 4); torch.cuda.synchronize()
    refo = torch.mm(x, m.t(), out_dtype=torch.float32)
    err = ((o - refo).norm() / refo.norm()).item()
    g1 = graph(lambda: ext.wgemm_cl(pt, x, o, N, split, 4))
    g2 = graph(lambda: torch.mm(x, m.t(), out_dtype=torch.float32))
    print(f"T={T} {name:4s} split {split}: wgemm_cl {timeg(g1) - fixed:6.1f} us  cublas {timeg(g2) - fixed:6.1f} us  (err {err:.1e})", flush=True)
