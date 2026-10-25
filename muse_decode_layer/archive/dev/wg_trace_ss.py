"""Per-CTA globaltimer trace of the SS wgemm at a big token tile (TN = 64/128 added to a submission's CUDA_SRC):
entry, consumer PDL done, first stage full, last stage drained, end. usage: wg_trace_ss.py <sub.py> <mat> <T>"""
import sys, importlib.util, torch, statistics, fcntl, os, re
sys.path.insert(0, '/work/muse_decode_layer')
sys.path.insert(0, '/work/muse_decode_layer/dev')
import reference as ref
from torch.utils.cpp_extension import load_inline
path, mat, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
spec = importlib.util.spec_from_file_location('subx', path); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
src = sub.CUDA_SRC
def ss_struct(n):
    nd = n // 2
    outs = ", ".join(f"%{i}" for i in range(nd))
    cons = ", ".join(f"R4({i})" for i in range(0, nd, 4))
    return (f"template <> struct WGS<{n}> {{\n    static DEV void mma(float* d, uint64_t a, uint64_t b) {{\n"
            f"        asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n\"\n"
            f"            \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{nd}, %{nd + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
            f"            : {cons} : \"l\"(a), \"l\"(b));\n    }}\n}};\n")
anchor = "template <int TN, int S>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel("
src = src.replace(anchor, ss_struct(64) + ss_struct(128) + "__device__ unsigned long long g_wtr[132 * 8];\n__device__ __forceinline__ unsigned long long gtm() { unsigned long long t; asm volatile(\"mov.u64 %0, %globaltimer;\" : \"=l\"(t)); return t; }\n" + anchor)
b = src.index("wgemm_kernel(", src.index(anchor))
body = src.index("{", b)
src = src[:body + 1] + "\n    if (threadIdx.x == 0) g_wtr[blockIdx.x * 8 + 0] = gtm();" + src[body + 1:]
old = "    PDL_WAIT();\n    const int wg = warp >> 2, wi = warp & 3;\n    float d[TN / 2];"
k = src.index(old, b)
src = src[:k] + "    PDL_WAIT();\n    if (tid == 0) g_wtr[blockIdx.x * 8 + 1] = gtm();\n    const int wg = warp >> 2, wi = warp & 3;\n    float d[TN / 2];" + src[k + len(old):]
old = "            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);\n            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;"
k = src.index(old, b)
src = src[:k] + "            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);\n            if (i == 0 && tid == 0) g_wtr[blockIdx.x * 8 + 2] = gtm();\n            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;" + src[k + len(old):]
old = "        wg_wait<0>();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n    }\n}"
k = src.index(old, b)
src = src[:k] + "        wg_wait<0>();\n        if (tid == 0) g_wtr[blockIdx.x * 8 + 3] = gtm();\n        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));\n        flush(rb);\n    }\n    if (tid == 0) { g_wtr[blockIdx.x * 8 + 4] = gtm(); g_wtr[blockIdx.x * 8 + 5] = nu; }\n}" + src[k + len(old):]
old = "    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"
src = src.replace("    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;\n    CUtensorMap xm;\n    make_map_rows(&xm, x.data_ptr(), T, K, TN);\n    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();\n    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();\n    if (TN == 8) wgemm_launch<8, 6>",
                  "    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : 128;\n    CUtensorMap xm;\n    make_map_rows(&xm, x.data_ptr(), T, K, TN);\n    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();\n    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();\n    if (TN == 8) wgemm_launch<8, 6>", 1)
assert src.count(old) == 1
STG128 = int(os.environ.get("S128", "6"))
src = src.replace(old, "    else if (TN == 32) wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);\n"
                  "    else if (TN == 64) wgemm_launch<64, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);\n"
                  f"    else wgemm_launch<128, {STG128}>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);")
if os.environ.get("NOX"):
    old = """                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);"""
    assert src.count(old) == 1, src.count(old)
    src = src.replace(old, """                mbar_expect_tx(fb, ABYTES);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);""")
src += "\nvoid wtr_read(torch::Tensor out) { cudaMemcpyFromSymbol(out.data_ptr(), g_wtr, sizeof(unsigned long long) * 132 * 8); }\n"
cpp = sub.CPP_SRC + "\nvoid wtr_read(torch::Tensor out);\n"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext = load_inline(f"wgtrss{STG128}{'nox' if os.environ.get('NOX') else ''}_" + os.path.basename(path)[:-3], cpp_sources=cpp, cuda_sources=src, functions=["wgemm", "wtr_read"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
mats = {"qkv": w["qkv_gate"].contiguous(), "o": w["o"].contiguous(), "unp": w["unpooler"].contiguous()}
m = mats[mat]; N, K = m.shape
pt = sub._pack_tiles(m)
x = torch.randn(T, K, device='cuda').to(torch.bfloat16); o = torch.zeros(T, N, device='cuda'); nz = torch.empty(0, device='cuda')
fn = lambda: ext.wgemm(pt, x, o, o, N, N, 1, nz, 6)
o.zero_(); fn(); torch.cuda.synchronize()
refo = torch.mm(x, m.t(), out_dtype=torch.float32)
print("rel err", ((o - refo).norm() / refo.norm()).item())
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): fn()
buf = torch.zeros(132 * 8, dtype=torch.int64)
res = []
for r in range(15):
    flush.sum(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize(); ext.wtr_read(buf)
    v = buf.view(132, 8).double(); t0 = v[:, 0].min()
    res.append(((v[:, 1] - t0).median().item(), (v[:, 2] - t0).median().item(), (v[:, 2] - t0).max().item(), (v[:, 3] - t0).median().item(), (v[:, 3] - t0).max().item(), (v[:, 4] - t0).max().item(), v[:, 5].mean().item()))
cols = ["pdl", "full0", "full0max", "drain", "drainmax", "endmax", "units"]
med = [statistics.median(r[i] for r in res) for i in range(len(cols))]
print(f"{mat} T={T} S={STG128}: " + " ".join(f"{c}={x / 1e3:.2f}" if c != "units" else f"{c}={x:.1f}" for c, x in zip(cols, med)))
