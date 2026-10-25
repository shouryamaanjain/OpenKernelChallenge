"""Compressed (wgemmc) vs SS wgemm for pooler+router / unpooler / qkv over T, plus wgemmc variants without the escape
loop and without the split-K flush. usage: wg_bench4.py <sub.py> [T,T,...]"""
import sys, importlib.util, torch, statistics, fcntl, os
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
from torch.utils.cpp_extension import load_inline
path = sys.argv[1]
Ts = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "1,8,16,32").split(",")]
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._load()
src = sub.CUDA_SRC
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
def variant(tag, s):
    return load_inline("wgb4_" + tag + "_" + os.path.basename(path)[:-3], cpp_sources=sub.CPP_SRC, cuda_sources=s,
                       functions=["wgemmc", "wgemm"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
noesc = src.replace("const int e0 = esc_off[u0], e1 = esc_off[u1];", "const int e0 = esc_off[u0], e1 = e0;")
if noesc == src:
    noesc = src.replace("e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);", "e1 = e0;")
assert noesc != src
noflush = src.replace("if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);",
                      "if (col < T && d[j * 4 + h * 2] == 1234.5f) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);").replace(
                      "if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);",
                      "if (col + 1 < T && d[j * 4 + h * 2 + 1] == 1234.5f) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);")
e_ne, e_nf = variant("noesc", noesc), variant("noflush", noflush)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
def timeg(g, reps=40):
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
mats = {"qkv": w["qkv_gate"].contiguous(), "pr": torch.cat([w["pooler"], hi, lo], 0).contiguous(), "unp": w["unpooler"].contiguous()}
nz = torch.empty(0, device='cuda')
for name, m in mats.items():
    N, K = m.shape
    pc, pt = sub._ct_compress(m), sub._pack_tiles(m)
    for T in Ts:
        x = torch.randn(T, K, device='cuda').to(torch.bfloat16); o = torch.zeros(T, N, device='cuda')
        r = []
        for tag, e in (("C", ext), ("C-noesc", e_ne), ("C-noflush", e_nf)):
            g = graph(lambda: e.wgemmc(*pc, x, o, o, N, N, 1, nz, 10)); r.append(f"{tag} {timeg(g) - fixed:5.1f}")
        g = graph(lambda: ext.wgemm(pt, x, o, o, N, N, 1, nz, 6)); r.append(f"SS {timeg(g) - fixed:5.1f}")
        print(f"{name:4s} T={T:2d}: " + " | ".join(r), flush=True)
