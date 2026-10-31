"""wgemmc pooler+router (rsig on, as in the layer): prew bit 22 (escapes first) / 23 (double-buffered staging) combos, interleaved.
usage: python dev/mb/wg_wef.py layer.py [grid]"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
GRID = int(sys.argv[2]) if len(sys.argv) > 2 else 132
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
src = L.CUDA_SRC
old = "launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);"
assert src.count(old) == 1
src = "int g_wg_grid = 132;\n" + src.replace(old, old.replace("dim3(132)", "dim3(g_wg_grid)")) + "\nvoid wg_set_grid(int64_t g) { g_wg_grid = (int)g; }\n"
ext = load_inline("wg_wdb_" + os.path.basename(sys.argv[1]).replace(".py", ""), cpp_sources=L.CPP_SRC + "\nvoid wg_set_grid(int64_t g);\n",
                  cuda_sources=src, functions=["wgemmc", "wg_set_grid"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"], verbose=False)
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
ext.wg_set_grid(GRID)
for T in (1, 8, 16, 32):
    x = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    graphs, outs = {}, {}
    for tag, pw in (("off", 0), ("wef", 1 << 22), ("wdb", 1 << 23), ("both", (1 << 22) | (1 << 23))):
        p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 512), device=dev); rs = torch.zeros(4, device=dev, dtype=torch.int32)
        def run(p=p, lg=lg, rs=rs, pw=pw):
            p.zero_(); lg.zero_(); rs.zero_()
            ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, pw, rs)
        run(); torch.cuda.synchronize()
        outs[tag] = (p.clone(), lg.clone())
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        graphs[tag] = g
    err = max(float((outs["off"][i] - outs[k][i]).abs().max()) for i in range(2) for k in outs)
    ts = {k: [] for k in graphs}
    for r in range(8):
        for tag, g in graphs.items():
            for _ in range(15):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts[tag].append(e0.elapsed_time(e1) * 1e3)
    print(f"grid {GRID} T={T}: " + "  ".join(f"{k} {statistics.median(v):.2f}" for k, v in ts.items()) + f"   max|diff| {err:.2e}", flush=True)
