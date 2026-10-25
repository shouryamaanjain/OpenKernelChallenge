"""Custom wgemm/wgemmc vs cuBLAS at several T (graph replay, cold L2), with a variant whose split-K flush is disabled
(red.add skipped) to measure the atomic flush cost. usage: wg_bench3.py <sub.py> [T,T,...]"""
import sys, re, importlib.util, torch, statistics, fcntl, os
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
from torch.utils.cpp_extension import load_inline
path = sys.argv[1]
Ts = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "32,128").split(",")]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._load()
src = sub.CUDA_SRC
nf_src = src.replace("if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);",
                     "if (col < T && d[j * 4 + h * 2] == 1234.5f) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);")
nf_src = nf_src.replace("if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);",
                        "if (col + 1 < T && d[j * 4 + h * 2 + 1] == 1234.5f) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);")
assert nf_src.count("1234.5f") == 4, nf_src.count("1234.5f")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext_nf = load_inline("wgb3_noflush_" + os.path.basename(path)[:-3], cpp_sources=sub.CPP_SRC, cuda_sources=nf_src,
                     functions=["wgemmc", "wgemm"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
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
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
mats = {
    "qkv": (w["qkv_gate"].contiguous(), True),
    "o": (w["o"].contiguous(), False),
    "pr": (prw, True),
    "unp": (w["unpooler"].contiguous(), False),
}
packs = {k: (sub._ct_compress(m) if c else sub._pack_tiles(m)) for k, (m, c) in mats.items()}
tiles = {k: sub._pack_tiles(m) for k, (m, c) in mats.items()}
nz = torch.empty(0, device='cuda')
for T in Ts:
    for name, (m, comp) in mats.items():
        N, K = m.shape
        x = torch.randn(T, K, device='cuda').to(torch.bfloat16); o = torch.zeros(T, N, device='cuda')
        row = []
        for tag, e in (("flush", ext), ("noflush", ext_nf)):
            if comp and T <= 128:
                g = graph(lambda: e.wgemmc(*packs[name], x, o, o, N, N, 1, nz, 10))
                row.append(f"C-{tag} {timeg(g) - fixed:6.1f}")
            g = graph(lambda: e.wgemm(tiles[name], x, o, o, N, N, 1, nz, 6))
            row.append(f"SS-{tag} {timeg(g) - fixed:6.1f}")
        g = graph(lambda: torch.mm(x, m.t(), out_dtype=torch.float32))
        row.append(f"cublas {timeg(g) - fixed:6.1f}")
        print(f"T={T:3d} {name:4s} N={N} K={K}: " + " | ".join(row), flush=True)
