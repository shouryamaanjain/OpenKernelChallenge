"""Standalone wgemm / wgemmc timing (CUDA graph replays) for the dense projections at several T, cold vs warm L2."""
import sys, importlib.util, torch, statistics, fcntl, os
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
path = sys.argv[1]
spec = importlib.util.spec_from_file_location('sub', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
ext = sub._load()
dev = 'cuda'
mats = {"qkv": w["qkv_gate"].contiguous(), "o": w["o"].contiguous(), "unp": w["unpooler"].contiguous()}
tiles = {k: sub._pack_tiles(m) for k, m in mats.items()}
ctil = {k: sub._ct_compress(m) for k, m in mats.items()}
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def timeg(g, cold, reps=30):
    ts = []
    for _ in range(reps):
        if cold: flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts)
x0 = torch.zeros(1, device=dev); g0 = torch.cuda.CUDAGraph()
with torch.cuda.graph(g0): x0.add_(1)
fixed = timeg(g0, True, 50)
nozero = torch.empty(0, device=dev)
for name, m in mats.items():
    N, K = m.shape
    for T in (1, 8, 16, 32):
        x = torch.randn(T, K, device=dev).to(torch.bfloat16)
        out = torch.zeros(T, N, device=dev)
        res = []
        for kind in ("ss", "c"):
            g = torch.cuda.CUDAGraph()
            def run():
                if kind == "ss": ext.wgemm(tiles[name], x, out, out, N, N, 1, nozero, 6)
                else: ext.wgemmc(*ctil[name], x, out, out, N, N, 1, nozero, 10)
            run(); torch.cuda.synchronize()
            with torch.cuda.graph(g): run()
            tc, tw = timeg(g, True) - fixed, timeg(g, False) - fixed
            res.append(f"{kind}: cold {tc:6.1f} warm {tw:6.1f}")
        mb = N * K * 2 / 1e6
        print(f"{name:4s} N={N} K={K} T={T:2d} ({mb:5.1f} MB): " + " | ".join(res), flush=True)
fcntl.flock(lk, fcntl.LOCK_UN)
