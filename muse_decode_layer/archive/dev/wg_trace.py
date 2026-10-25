"""Per-CTA globaltimer trace of wgemmc (standalone, cold L2, graph replay): entry, consumer PDL done, first stage full,
last stage drained, end; producer first/last TMA issue. usage: wg_trace.py <sub.py> <mat> <T>"""
import sys, importlib.util, torch, statistics, fcntl, os
sys.path.insert(0, '/work/muse_decode_layer')
import reference as ref
from torch.utils.cpp_extension import load_inline
path, mat, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
src = sub.CUDA_SRC
def R(old, new):
    global src
    assert src.count(old) >= 1, old[:60]
    src = src.replace(old, new)
pre = """__device__ unsigned long long g_wtr[132 * 8];
__device__ __forceinline__ unsigned long long gtm() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
"""
a = src.index("template <int TN, int S>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel(")
src = src[:a] + pre + src[a:]
b = src.index("wgemmc_kernel(", a + len(pre) + 10)
body_start = src.index("{", b)
src = src[:body_start + 1] + "\n    if (threadIdx.x == 0) g_wtr[blockIdx.x * 8 + 0] = gtm();" + src[body_start + 1:]
k0 = src.index("    PDL_WAIT();\n    const int wg = warp >> 2, wi = warp & 3;", b)
src = src[:k0] + "    PDL_WAIT();\n    if (tid == 0) g_wtr[blockIdx.x * 8 + 1] = gtm();\n    const int wg = warp >> 2, wi = warp & 3;" + src[k0 + len("    PDL_WAIT();\n    const int wg = warp >> 2, wi = warp & 3;"):]
k1 = src.index("        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);\n        const unsigned char* tp = smem + slot * STG;", b)
ins = "        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);\n        if (ii == 0 && tid == 0) g_wtr[blockIdx.x * 8 + 2] = gtm();\n        const unsigned char* tp = smem + slot * STG;"
src = src[:k1] + ins + src[k1 + len("        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);\n        const unsigned char* tp = smem + slot * STG;"):]
k2 = src.index("        wg_wait<0>();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n    }\n}", b)
old2 = "        wg_wait<0>();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n    }\n}"
new2 = "        wg_wait<0>();\n        if (tid == 0) g_wtr[blockIdx.x * 8 + 3] = gtm();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n    }\n    if (tid == 0) { g_wtr[blockIdx.x * 8 + 4] = gtm(); g_wtr[blockIdx.x * 8 + 5] = nu; }\n}"
src = src[:k2] + new2 + src[k2 + len(old2):]
# producer first / last TMA issue
k3 = src.index("            for (int i = npre; i < nu; i++) {\n                const int slot = i % S;\n                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);\n                const int u = u0 + i, kc = u % KC;\n                const uint32_t fb = smem_u32(&full[slot]);\n                mbar_expect_tx(fb, CT_BYTES + TN * 128);", b)
src = src[:k3] + "            g_wtr[blockIdx.x * 8 + 6] = gtm();\n" + src[k3:]
if os.environ.get("REV"):
    # timing experiment: CTA b takes the unit range of CTA G-1-b
    old = "    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);"
    i0 = src.index("wgemmc_kernel(")
    j = src.index(old, i0)
    src = src[:j] + "    const int bb = gridDim.x - 1 - blockIdx.x;\n    const int u0 = (int)((long)U * bb / gridDim.x), u1 = (int)((long)U * (bb + 1) / gridDim.x);" + src[j + len(old):]
if os.environ.get("NOX"):
    # timing experiment: load the activation tile only for the first S stages (later stages reuse stale smem)
    old = """                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);"""
    assert src.count(old) == 1
    src = src.replace(old, """                mbar_expect_tx(fb, CT_BYTES);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);""")
if os.environ.get("FL"):
    old = "        wg_wait<0>();\n        if (tid == 0) g_wtr[blockIdx.x * 8 + 3] = gtm();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n    }"
    assert src.count(old) == 1, src.count(old)
    src = src.replace(old, "        if (tid == 0 && u < u1) g_wtr[blockIdx.x * 8 + 6] = gtm();\n        wg_wait<0>();\n        if (tid == 0) g_wtr[blockIdx.x * 8 + 3] = gtm();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n        if (tid == 0 && u < u1) g_wtr[blockIdx.x * 8 + 7] = gtm();\n    }")
    src = src.replace("            g_wtr[blockIdx.x * 8 + 6] = gtm();\n", "")
src += """
void wtr_read(torch::Tensor out) { cudaMemcpyFromSymbol(out.data_ptr(), g_wtr, sizeof(unsigned long long) * 132 * 8); }
"""
cpp = sub.CPP_SRC + "\nvoid wtr_read(torch::Tensor out);\n"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext = load_inline("wgtrace_" + ("nox_" if os.environ.get("NOX") else "") + ("rev_" if os.environ.get("REV") else "") + ("fl_" if os.environ.get("FL") else "") + os.path.basename(path)[:-3], cpp_sources=cpp, cuda_sources=src, functions=["wgemmc", "wgemm", "wtr_read"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
router = w["router"].float(); hi = router.to(torch.bfloat16); lo = (router - hi.float()).to(torch.bfloat16)
mats = {"qkv": w["qkv_gate"].contiguous(), "pr": torch.cat([w["pooler"], hi, lo], 0).contiguous(), "unp": w["unpooler"].contiguous()}
m = mats[mat]; N, K = m.shape
pc = sub._ct_compress(m)
x = torch.randn(T, K, device='cuda').to(torch.bfloat16); o = torch.zeros(T, N, device='cuda'); nz = torch.empty(0, device='cuda')
fn = lambda: ext.wgemmc(*pc, x, o, o, N, N, 1, nz, 10)
fn(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): fn()
buf = torch.zeros(132 * 8, dtype=torch.int64)
res = []
for r in range(15):
    flush.sum(); torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    ext.wtr_read(buf)
    v = buf.view(132, 8).double()
    t0 = v[:, 0].min()
    res.append(((v[:, 0] - t0).median().item(), (v[:, 1] - t0).median().item(), (v[:, 2] - t0).median().item(), (v[:, 2] - t0).max().item(),
                (v[:, 3] - t0).median().item(), (v[:, 3] - t0).max().item(), (v[:, 4] - t0).max().item(), (v[:, 6] - t0).median().item(), v[:, 5].mean().item()))
import os as _os
if _os.environ.get("PERCTA"):
    v = buf.view(132, 8).double(); t0 = v[:, 0].min()
    d = ((v[:, 3] - t0) / 1e3).tolist(); f0 = ((v[:, 2] - t0) / 1e3).tolist()
    order = sorted(range(132), key=lambda i: -d[i])
    sm = None
    print("slowest CTAs (idx: drain, full0):", [(i, round(d[i], 2), round(f0[i], 2)) for i in order[:12]])
    print("fastest CTAs:", [(i, round(d[i], 2)) for i in order[-6:]])
    if os.environ.get("FL"):
        m6 = ((v[:, 6] - t0) / 1e3).tolist(); m7 = ((v[:, 7] - t0) / 1e3).tolist()
        print("mid-flush (idx: seg end, flush done, dur):", [(i, round(m6[i], 2), round(m7[i], 2), round(m7[i] - m6[i], 2)) for i in order[:12] if v[i, 7] > 0])
cols = ["entry", "pdl", "full0", "full0max", "drain", "drainmax", "endmax", "prod_npre", "units"]
med = [statistics.median(r[i] for r in res) for i in range(len(cols))]
print(f"{mat} T={T}: " + " ".join(f"{c}={x / 1e3:.2f}" if c != "units" else f"{c}={x:.1f}" for c, x in zip(cols, med)))
nb = pc[0].numel()
print(f"  bytes {nb / 1e6:.1f} MB, steady-state rate per CTA: {(med[4] - med[2]) and (nb / 132) / ((med[4] - med[2]) * 1e-9) / 1e9:.1f} GB/s -> {(nb) / ((med[4] - med[2]) * 1e-9) / 1e12:.2f} TB/s aggregate")
