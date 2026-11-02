"""Pooler+router wgemmc T-dependence ablations (timing only; results wrong for the ablated variants):
base / noesc (no escape loop) / nodrain (drain red.adds suppressed) / noxt (no x-tile TMA) / n8 (wgmma n8 at any TN).
x rewritten inside the graph (L2-resident as in the layer); empty rsig (as in the layer).
usage: python dev/mb/wg_abl7.py layer.py"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
K0 = "wgemmc_kernel(const __grid_constant__ CUtensorMap xmap"
K1 = "static void wgemmc_launch("
V = {
    "base": [],
    "noesc": [("const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);",
               "const int e0 = 0, e1 = 0;")],
}
DRAIN = ("red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);",
         "if (fb[col * FSTR + row] == 1234.5f) red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);")
N8 = ("else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);\nelse wgmma_n32(d, a[0], a[1], a[2], a[3], desc);",
      "else if constexpr (TN == 24) wgmma_n8(d, a[0], a[1], a[2], a[3], desc);\nelse wgmma_n8(d, a[0], a[1], a[2], a[3], desc);")


def variant(tag):
    src = L.CUDA_SRC
    k0 = src.index(K0); k1 = src.index(K1, k0)
    body = src[k0:k1]
    for a, b in V.get(tag, []):
        assert body.count(a) == 1, (tag, a[:70], body.count(a))
        body = body.replace(a, b)
    if tag == "noxt":
        a = "mbar_expect_tx(fb, CT_BYTES + TN * 128);"
        assert body.count(a) == 3, ("noxt expect", body.count(a))
        body = body.replace(a, "mbar_expect_tx(fb, CT_BYTES);")
        for a in ("for (int i = 0; i < npre; i++) {\nconst int u = unit(i), kc = u % KC;\ntma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));\n}",
                  "tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);",
                  "for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);"):
            assert body.count(a) == 1, ("noxt", a[:60], body.count(a))
            body = body.replace(a, "")
    src = src[:k0] + body + src[k1:]
    if tag == "nodrain":
        assert src.count(DRAIN[0]) == 1; src = src.replace(*DRAIN)
    if tag == "n8":
        assert src.count(N8[0]) == 1; src = src.replace(*N8)
    return load_inline("wg_abl7_" + tag, cpp_sources=L.CPP_SRC, cuda_sources=src, functions=["wgemmc"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt", "-lcuda"], verbose=False)


TAGS = os.environ.get("TAGS", "base,noesc,nodrain,noxt,n8").split(",")
mods = {k: variant(k) for k in TAGS}
print("compiled", flush=True)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
pr_c = L._ct_compress(prw)
N = prw.shape[0]
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nozero = torch.zeros(0, device=dev)
rs = torch.zeros(0, device=dev, dtype=torch.int32)
PREW = int(os.environ.get("PREW", "4"))
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
for T in (1, 16, 32):
    xsrc = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    x = torch.empty_like(xsrc)
    graphs = {}
    for tag in TAGS:
        ext = mods[tag]
        p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 256), device=dev)
        def run(p=p, lg=lg, ext=ext):
            x.copy_(xsrc); p.zero_(); lg.zero_()
            ext.wgemmc(*pr_c, x, p, lg, N, 4096, 256, nozero, PREW, rs)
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
