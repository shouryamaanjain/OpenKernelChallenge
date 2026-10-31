"""wgemmc ablations on the H100 (test copies of the layer's main module): base / noflush (consumers skip the partial-sum
staging, the side warp no drains) / nox (producer skips the x-tile TMA, barriers expect weights only) at T = 1 / 16 / 32,
grid 132 and 92 (H200 per-SM bandwidth emulation). Results are wrong for the ablations; only timing matters.
usage: python dev/mb/wg_ablate.py layer.py"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"


def variant(tag, patches):
    src = L.CUDA_SRC
    old = "launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);"
    assert src.count(old) == 1
    src = src.replace(old, old.replace("dim3(132)", "dim3(g_wg_grid)"))
    k0 = src.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
    k1 = src.index("static void wgemmc_launch(", k0)
    body = src[k0:k1]
    for a, b in patches:
        if body.count(a) >= 1:
            body = body.replace(a, b)
        else:
            assert src.count(a) == 1, (tag, a[:60])
            src = src.replace(a, b); k0 = src.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap"); k1 = src.index("static void wgemmc_launch(", k0)
    src = "int g_wg_grid = 132;\n" + src[:k0] + body + src[k1:] + "\nvoid wg_set_grid(int64_t g) { g_wg_grid = (int)g; }\n"
    return load_inline("wg_abl4_" + tag, cpp_sources=L.CPP_SRC + "\nvoid wg_set_grid(int64_t g);\n", cuda_sources=src,
                       functions=["wgemmc", "wg_set_grid"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                       extra_ldflags=["-lcublasLt"], verbose=False)


NOESC = ("    for (int e = e0 + lane; e < e1; e += 32) {", "    for (int e = e0 + lane; e < e0 - 1; e += 32) {")
NODRAIN = ("            red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);",
           "            if (fb[col * FSTR + row] == 1234.5f) red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);")
NOFL = [("            flush(rb);\n", "            nf++;\n"),
        ("if (n1 > 0 && !cd_) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);", ""),
        ("if (n2 > 0 && !cd_) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);", "")]
V = {
    "base": [],
    "noesc": [NOESC],
    "nodrain": [NODRAIN],
    "noesc_nodrain": [NOESC, NODRAIN],
    "noflush": NOFL,
    "noflush_noesc": NOFL + [NOESC],
}
if len(sys.argv) > 2 and sys.argv[2].startswith("build:"):
    tg = sys.argv[2][6:]; variant(tg, V[tg]); print("built", tg, flush=True); sys.exit(0)
mods = {k: variant(k, v) for k, v in V.items()}
print("compiled", flush=True)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
pr_c = L._ct_compress(prw)
N = prw.shape[0]
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nozero = torch.zeros(0, device=dev); nozi = torch.zeros(4, device=dev, dtype=torch.int32)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
for grid in (132,):
    for T in (1, 16, 32):
        x = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
        row = []
        for tag, ext in mods.items():
            ext.wg_set_grid(grid)
            p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 512), device=dev)
            def run():
                p.zero_(); lg.zero_()
                ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, 0, nozi)
            run(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run()
            ts = []
            for _ in range(60):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3)
            row.append(f"{tag} {statistics.median(ts):.2f}")
        print(f"grid {grid} T={T}: " + "  ".join(row), flush=True)
