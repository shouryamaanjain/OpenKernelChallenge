"""v386 = v384 + PF1 (knob _PF1, default 1): at T = 1 (moe8 z-mode chain with FR) the first boundary (bnd4 #1) is folded
into the pooler: wgemmc_kernel<8, S, false, PF=true> consumer warps load the stream row and the gate / norm vectors
before the PDL wait, the o-proj accumulator a after it, recompute bnd4's moments redundantly (full 8192-wide rows, one
named-barrier reduction over the 8 consumer warps), write h = bf16((a1 s + b1 rb a) rs g) into the CTA's own row of a
per-CTA buffer (pf_h[132 x 8, 8192]; fence.proxy.async + hrb mbarrier) that the producer TMA-loads as the x tile, and
CTA 0 writes s1 for the final boundary. The z-mode unpooler zeroes a (+ p + logits) after moe8.
usage: python dev/build_v386.py SRC(v384) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("""template <int TN, int S, bool MS = false>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig) {""", """template <int TN, int S, bool MS = false, bool PF = false>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig, const float* __restrict__ pfs, const float* __restrict__ pfa, const float* __restrict__ pfal,
const float* __restrict__ pfbe, const float* __restrict__ pfg, float* __restrict__ pfs1, __nv_bfloat16* __restrict__ pfh) {""")
rep("""uint64_t* wfull = empty + S;
unsigned char* fl = (unsigned char*)(wfull + S);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;""", """uint64_t* wfull = empty + S;
uint64_t* hrb = wfull + S;
unsigned char* fl = (unsigned char*)(wfull + S + 2);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
const int xrow = PF ? (int)blockIdx.x * 8 : 0;""")
rep("""for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2); mbar_init(smem_u32(&wfull[i]), 1); }
mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);""", """for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2); mbar_init(smem_u32(&wfull[i]), 1); }
mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1); mbar_init(smem_u32(hrb), 8);""")
_kc = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
_o = """PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);"""
_i = s.index(_o, _kc)
s = s[:_i] + """PDL_WAIT();
PDL_TRIGGER();
if constexpr (PF) mbar_wait(smem_u32(hrb), 0);
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);""" + s[_i + len(_o):]
rep("""tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));""",
    """tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, xrow, smem_u32(&full[i]));""")
rep("""bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);""", """bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, xrow, fb);""")
rep("""__syncwarp();
PDL_WAIT();
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
const int n1 = nr > 0 ?""", """__syncwarp();
PDL_WAIT();
if constexpr (PF) mbar_wait(smem_u32(hrb), 0);
const __nv_bfloat16* xx = PF ? pfh + (size_t)blockIdx.x * 8 * K : x;
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
const int n1 = nr > 0 ?""")
rep("""for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;""",
    """for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(xx[(size_t)t * K + k]) : 0.f;""")
# consumers: PF prologue around their PDL wait
old_c = """PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
int nf = 0;
auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];"""
assert s.count(old_c) == 1, s.count(old_c)
new_c = """if constexpr (PF) {
__shared__ float pfm[8][4];
float4 as4[8], be4[8], g4[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
const int k = 1024 * j + 4 * tid;
const float4 sv = __ldg(reinterpret_cast<const float4*>(pfs + k));
const float4 al = __ldg(reinterpret_cast<const float4*>(pfal + k));
be4[j] = __ldg(reinterpret_cast<const float4*>(pfbe + k));
g4[j] = __ldg(reinterpret_cast<const float4*>(pfg + k));
as4[j] = make_float4(al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w);
}
PDL_WAIT();
float4 a4[8];
#pragma unroll
for (int j = 0; j < 8; j++) a4[j] = __ldcg(reinterpret_cast<const float4*>(pfa + 1024 * j + 4 * tid));
float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float4 a = a4[j], x = as4[j], b = be4[j];
const float y0 = b.x * a.x, y1 = b.y * a.y, y2 = b.z * a.z, y3 = b.w * a.w;
m0 += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
m1 += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
m2 += x.x * y0 + x.y * y1 + x.z * y2 + x.w * y3;
m3 += y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
m0 += __shfl_xor_sync(0xffffffffu, m0, o); m1 += __shfl_xor_sync(0xffffffffu, m1, o);
m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
}
if (lane == 0) { pfm[warp][0] = m0; pfm[warp][1] = m1; pfm[warp][2] = m2; pfm[warp][3] = m3; }
asm volatile("bar.sync 2, 256;" ::: "memory");
float M0 = 0.f, M1 = 0.f, M2 = 0.f, M3 = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) { M0 += pfm[w][0]; M1 += pfm[w][1]; M2 += pfm[w][2]; M3 += pfm[w][3]; }
const float rb = rsqrtf(M0 * (1.f / 8192.f) + 1e-8f);
const float rs = rsqrtf((M1 + 2.f * rb * M2 + rb * rb * M3) * (1.f / 8192.f) + 1e-5f);
__nv_bfloat16* hrow = pfh + (size_t)blockIdx.x * 8 * K;
#pragma unroll
for (int j = 0; j < 8; j++) {
const int k = 1024 * j + 4 * tid;
const float4 a = a4[j], x = as4[j], b = be4[j], g = g4[j];
const float o0 = x.x + b.x * a.x * rb, o1 = x.y + b.y * a.y * rb, o2 = x.z + b.z * a.z * rb, o3 = x.w + b.w * a.w * rb;
__nv_bfloat162 h0 = __floats2bfloat162_rn(o0 * rs * g.x, o1 * rs * g.y), h1 = __floats2bfloat162_rn(o2 * rs * g.z, o3 * rs * g.w);
uint2 hv; hv.x = *reinterpret_cast<uint32_t*>(&h0); hv.y = *reinterpret_cast<uint32_t*>(&h1);
*reinterpret_cast<uint2*>(hrow + k) = hv;
if (blockIdx.x == 0) *reinterpret_cast<float4*>(pfs1 + k) = make_float4(o0, o1, o2, o3);
}
asm volatile("fence.proxy.async.global;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(hrb));
} else {
PDL_WAIT();
}
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
int nf = 0;
auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];"""
s = s.replace(old_c, new_c)
# launcher + host
rep("""template <int TN, int S, bool MS = false>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemmc_kernel<TN, S, MS>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}""", """template <int TN, int S, bool MS = false, bool PF = false>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs, const float* pfs = nullptr,
const float* pfa = nullptr, const float* pfal = nullptr, const float* pfbe = nullptr, const float* pfg = nullptr,
float* pfs1 = nullptr, __nv_bfloat16* pfh = nullptr) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + (3 * S + 2) * 8 + fl_bytes<TN>() + 1024;
auto k = wgemmc_kernel<TN, S, MS, PF>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs,
pfs, pfa, pfal, pfbe, pfg, pfs1, pfh);
}
void wgemmcf(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor hbuf, torch::Tensor out0, torch::Tensor out1,
int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor s, torch::Tensor a, torch::Tensor al,
torch::Tensor be, torch::Tensor g, torch::Tensor s1) {
TORCH_CHECK(hbuf.size(0) == 132 * 8 && s.size(0) == 1 && a.size(0) == 1, "wgemmcf: T = 1, 132 x 8 h rows");
const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
const int K = (int)hbuf.size(1);
CUtensorMap xm;
make_map_rows(&xm, hbuf.data_ptr(), (int)hbuf.size(0), K, 8);
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
TORCH_CHECK(((prew >> 16) & 3) == 1, "wgemmcf: the S = 8 build");
wgemmc_launch<8, 8, false, true>(xm, wp, o0, o1, 1, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es,
(const __nv_bfloat16*)hbuf.data_ptr(), nullptr, s.data_ptr<float>(), a.data_ptr<float>(), al.data_ptr<float>(), be.data_ptr<float>(),
g.data_ptr<float>(), s1.data_ptr<float>(), (__nv_bfloat16*)hbuf.data_ptr());
}""")
rep("""void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb);""",
    """void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb);
void wgemmcf(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor hbuf, torch::Tensor out0, torch::Tensor out1,
            int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor s, torch::Tensor a, torch::Tensor al,
            torch::Tensor be, torch::Tensor g, torch::Tensor s1);""")
rep('_ext = load_inline("muse_layer_v384", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,\n                           functions=["wgemmc", ',
    '_ext = load_inline("muse_layer_v386", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,\n                           functions=["wgemmcf", "wgemmc", ')
# prepare: per-CTA h rows
rep('        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)\n',
    '        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)\n'
    '        st["pf_h"] = torch.zeros((132 * 8, HIDDEN), dtype=torch.bfloat16, device=dev)\n')
# kernel_fn: decide pf1 before bnd4 #1 (mirrors ucz / fr), skip bnd4 #1, call wgemmcf, plz includes a
rep("""    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    assert _BND4_SMALL
    if T <= GEMV_MAX_T:
        ext.bnd4(a, a, 0, data["stream"],""", """    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    assert _BND4_SMALL
    pf1 = bool(_PF1 and T == 1 and _M8FR and _UCZ and _MOE8 and T <= _MOE8_MAXT and T > _RIKMAX and not _MOE8_FUSE2 and _MOEH == 0
               and not ert and "pf_h" in st and (_PSS if T <= 8 else 0) == 1 and not (_BND4_ET and T <= 8 and False))
    if pf1:
        pass
    elif T <= GEMV_MAX_T:
        ext.bnd4(a, a, 0, data["stream"],""")
rep("""    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
    """    if pf1:
        ext.wgemmcf(st["pr_c"][0], st["pr_c"][1], st["pr_c"][2], st["pf_h"], p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                    (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16),
                    data["stream"], a, st["a1"], st["b1"], st["g_preffn"], s1)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
rep("""          if fr:
              plz = st["ws_acc"][T * HIDDEN:T * (HIDDEN + D_EXPERT + N_EXPERTS)]""",
    """          if fr:
              plz = st["ws_acc"][(0 if pf1 else T * HIDDEN):T * (HIDDEN + D_EXPERT + N_EXPERTS)]""")
rep("_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n",
    "_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n"
    "_PF1 = int(os.environ.get(\"MUSE_PF1\", \"1\"))   # v386: T = 1 first boundary folded into the pooler\n")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
