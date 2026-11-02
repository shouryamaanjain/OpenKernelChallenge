"""Feasibility: wgemmc (12-bit CT tiles, RS-wgmma) at TN = 64 / 128 for the T = 64 / 128 pooler+router vs cuBLAS bf16.
usage: python dev/mb/wg_t128.py layer.py [build]"""
import os, sys, importlib.util, statistics, fcntl
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import reference as ref
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

N128 = r'''DEV void wgmma_n128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
: ''' + ", ".join(f'"+f"(d[{i}])' for i in range(64)) + r''' : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
'''


def patched():
    s = L.CUDA_SRC
    def rep(a, b, cnt=1):
        nonlocal s
        assert s.count(a) == cnt, (a[:80], s.count(a))
        s = s.replace(a, b)
    rep("DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {", N128 + "DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {")
    rep("else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);\nelse wgmma_n32(d, a[0], a[1], a[2], a[3], desc);",
        "else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);\nelse if constexpr (TN == 64) wgmma_n64(d, a[0], a[1], a[2], a[3], desc);\n"
        "else if constexpr (TN == 128) wgmma_n128(d, a[0], a[1], a[2], a[3], desc);\nelse wgmma_n32(d, a[0], a[1], a[2], a[3], desc);")
    # fl_drain: column mask only covers 64 columns
    rep("if (!((cmask >> col) & 1ull)) continue;", "if (col < 64 && !((cmask >> col) & 1ull)) continue;")
    # escape loop: token chunks of <= 32
    rep("""const float dv = wv - vv;
float xv[TN];
#pragma unroll
for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;
#pragma unroll
for (int t = 0; t < TN; t++)
if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);""", """const float dv = wv - vv;
constexpr int TC = TN > 32 ? 32 : TN;
#pragma unroll 1
for (int t0 = 0; t0 < TN; t0 += TC) {
float xv[TC];
#pragma unroll
for (int t = 0; t < TC; t++) xv[t] = t0 + t < T ? __bfloat162float(x[(size_t)(t0 + t) * K + k]) : 0.f;
#pragma unroll
for (int t = 0; t < TC; t++)
if (t0 + t < T) red_add(o + (size_t)(t0 + t) * ld + r2, dv * xv[t]);
}""")
    # host dispatch (wgemmc only: the second TN line in the file)
    i = s.index("int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;", s.index("void wgemmc(torch::Tensor wpk"))
    s = s[:i] + "int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : 128;" + s[i + len("int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;"):]
    rep("else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);",
        "else if (TN == 64) wgemmc_launch<64, " + os.environ.get("S64", "7") + ">(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
        "else if (TN == 128) wgemmc_launch<128, " + os.environ.get("S128", "5") + ">(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
        "else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);")
    if os.environ.get("NOESC"):
        rep("e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);", "e1 = e0;")
    return s


src = patched()
ext = load_inline("wg_t128_" + os.environ.get("S64", "7") + "_" + os.environ.get("S128", "5") + ("_ne" if os.environ.get("NOESC") else ""), cpp_sources=L.CPP_SRC, cuda_sources=src, functions=["wgemmc"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt", "-lcuda"], verbose=False)
print("compiled", flush=True)
if len(sys.argv) > 2 and sys.argv[2] == "build":
    sys.exit(0)
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
prw = torch.cat([w["pooler"], hi, lo], 0).contiguous()
pr_c = L._ct_compress(prw)
N = prw.shape[0]
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
nozero = torch.zeros(0, device=dev)
PREW = int(os.environ.get("PREW", "4"))
if os.environ.get("NCU"):
    T = int(os.environ.get("T", "128"))
    x = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 512), device=dev)
    rs = torch.zeros(0, device=dev, dtype=torch.int32)
    for _ in range(3):
        flush.sum(); p.zero_(); lg.zero_()
        ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, PREW, rs)
    torch.cuda.synchronize(); print("ncu runs done", flush=True); sys.exit(0)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
for T in (64, 128):
    xsrc = torch.randn((T, 8192), device=dev).to(torch.bfloat16)
    x = torch.empty_like(xsrc)
    p = torch.zeros((T, 4096), device=dev); lg = torch.zeros((T, 512), device=dev)
    rs = torch.zeros(0, device=dev, dtype=torch.int32)
    def run_w():
        x.copy_(xsrc); p.zero_(); lg.zero_()
        ext.wgemmc(*pr_c, x, p, lg, N, 4096, 512, nozero, PREW, rs)
    outb = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
    def run_c():
        x.copy_(xsrc)
        torch.matmul(x, prw.t(), out=outb)
    run_w(); torch.cuda.synchronize(); print("w ok", flush=True); run_c(); torch.cuda.synchronize()
    ref_p = (x.float() @ prw.float().t())
    err_p = ((p - ref_p[:, :4096]).norm() / ref_p[:, :4096].norm()).item()
    rl = ref_p[:, 4096:4352] + ref_p[:, 4352:]
    err_l = ((lg[:, :256] - rl).norm() / rl.norm()).item()
    graphs = {}
    for tag, fn in (("wgemmc", run_w), ("cublas", run_c)):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        graphs[tag] = g
    ts = {k: [] for k in graphs}
    for r in range(10):
        for tag, g in graphs.items():
            for _ in range(12):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts[tag].append(e0.elapsed_time(e1) * 1e3)
    print(f"T={T}: " + "  ".join(f"{k} {statistics.median(v):.2f}" for k, v in ts.items()) + f"  err p {err_p:.2e} logits {err_l:.2e}", flush=True)
