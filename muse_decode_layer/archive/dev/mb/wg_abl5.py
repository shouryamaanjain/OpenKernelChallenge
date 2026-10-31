"""wgemmc pooler+router ablations on v303 (rsig on, as in the layer), interleaved rounds:
base (WEF off) / wef / noesc / noflush (consumer flush + side-warp drains removed) / noflush_noesc.
usage: python dev/mb/wg_abl5.py layer.py [build:TAG]"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
NOESC = [("e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);", "e1 = e0;")]
NOFL = [("            flush(rb);\n", "            nf++;\n"),
        ("if (n1 > 0 && !cd_) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);", ""),
        ("if (n2 > 0 && !cd_) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);", "")]
V = {"base": [], "noesc": NOESC, "noflush": NOFL, "noflush_noesc": NOFL + NOESC}


def variant(tag, patches):
    src = L.CUDA_SRC
    k0 = src.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
    k1 = src.index("static void wgemmc_launch(", k0)
    body = src[k0:k1]
    for a, b in patches:
        assert body.count(a) == 1, (tag, a[:70], body.count(a))
        body = body.replace(a, b)
    src = src[:k0] + body + src[k1:]
    return load_inline("wg_abl5_" + tag, cpp_sources=L.CPP_SRC, cuda_sources=src, functions=["wgemmc"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"], verbose=False)


if len(sys.argv) > 2 and sys.argv[2].startswith("build:"):
    variant(sys.argv[2][6:], V[sys.argv[2][6:]]); print("built", flush=True); sys.exit(0)
mods = {k: variant(k, v) for k, v in V.items()}
print("compiled", flush=True)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
pr_c = L._ct_compress(prw)
N = prw.shape[0]
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nozero = torch.zeros(0, device=dev)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
CFG = [("base", "base", 0), ("wef", "base", 1 << 22), ("noesc", "noesc", 1 << 22), ("noflush", "noflush", 1 << 22), ("noflush_noesc", "noflush_noesc", 1 << 22)]
for T in (1, 8, 16, 32):
    x = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    graphs = {}
    for tag, mk, pw in CFG:
        ext = mods[mk]
        p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 512), device=dev); rs = torch.zeros(4, device=dev, dtype=torch.int32)
        def run(p=p, lg=lg, rs=rs, pw=pw, ext=ext):
            p.zero_(); lg.zero_(); rs.zero_()
            ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, pw, rs)
        run(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        graphs[tag] = g
    ts = {k: [] for k in graphs}
    for r in range(10):
        for tag, g in graphs.items():
            for _ in range(12):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts[tag].append(e0.elapsed_time(e1) * 1e3)
    print(f"T={T}: " + "  ".join(f"{k} {statistics.median(v):.2f}" for k, v in ts.items()), flush=True)
