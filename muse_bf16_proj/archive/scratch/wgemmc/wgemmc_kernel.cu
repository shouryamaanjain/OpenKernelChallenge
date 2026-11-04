CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (x3) failed ", (int)r);
}
template <int TN, int S, bool MS = false, bool XU = false>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
int* __restrict__ rsig, int cdr) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + (XU ? 0 : BBYTES);
constexpr int XG = 4, XSL = 48;
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
unsigned char* xbuf = smem + S * STG;
uint64_t* full = (uint64_t*)(xbuf + (XU ? XSL * BBYTES : 0));
uint64_t* empty = full + S;
uint64_t* wfull = empty + S;
uint64_t* xfb = wfull + S;
unsigned char* fl = (unsigned char*)(wfull + S) + (XU ? 16 : 0);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);
const int nr = r1 - r0, nu = nr + u1 - u0;
auto unit = [&](int i) -> int { return i < nr ? UP + r0 + i : u0 + i - nr; };
const int xkb_ = u0 % KC, xn1_ = XU ? min(nu, KC - xkb_) : 0, xb2_ = ((xn1_ + XG - 1) / XG) * XG;
auto xslot = [&](int i) -> int { return i < xn1_ ? i : xb2_ + i - xn1_; };
const int pcap = (prew >> 8) & 0x7f;
const int pdec = (prew >> 15) & 1;
const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
__shared__ int s_unp[2];
if (tid == 0) {
s_unp[0] = 0; s_unp[1] = 0;
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2); mbar_init(smem_u32(&wfull[i]), 1); }
mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
if constexpr (XU) mbar_init(smem_u32(xfb), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == 8) {
if (lane == 0) {
const int npre = npre_;
const int nw0 = nw0_;
for (int i = 0; i < (pdec ? 0 : nw0); i++) {
if (pcap) {
if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, CT_BYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
} else {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, CT_BYTES + (XU ? 0 : TN * 128));
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);
}
}
PDL_WAIT();
PDL_TRIGGER();
if (pdec && (cdr & 4)) *(volatile int*)&s_unp[1] = 1;
if (pcap)
for (int i = 0; i < nw0; i++) { if constexpr (XU) mbar_arrive_cta(smem_u32(&full[i])); else mbar_expect_tx(smem_u32(&full[i]), TN * 128); }
if constexpr (XU) {
const int nc1 = (xn1_ + XG - 1) / XG, nc2 = (nu - xn1_ + XG - 1) / XG;
mbar_expect_tx(smem_u32(xfb), (uint32_t)((nc1 + nc2) * XG * TN * 128));
for (int c = 0; c < nc1; c++) tma_3d(smem_u32(xbuf + c * XG * BBYTES), &xmap3, 0, 0, xkb_ + c * XG, smem_u32(xfb));
for (int c = 0; c < nc2; c++) tma_3d(smem_u32(xbuf + (xb2_ + c * XG) * BBYTES), &xmap3, 0, 0, c * XG, smem_u32(xfb));
}
if ((prew >> 22) & 1) {
for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), CT_BYTES + (XU ? 0 : TN * 128));
if constexpr (!XU) for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
for (int i = nw0; i < npre; i++) bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, smem_u32(&full[i]));
} else {
for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, CT_BYTES + (XU ? 0 : TN * 128));
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);
}
if constexpr (!XU) for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
}
if (pdec && (cdr & 4)) for (;;) {
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0) break;
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, CT_BYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
}
for (int i = npre; i < nu; i++) {
const int slot = i % S;
mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
const int u = unit(i), kc = u % KC;
const uint32_t fb = smem_u32(&full[slot]);
mbar_expect_tx(fb, CT_BYTES + (XU ? 0 : TN * 128));
bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
if constexpr (!XU) tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
}
}
return;
}
if (warp == 9) {
const int etot = esc_off[U];
const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
if (pdec && lane == 0) {
for (;;) {
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0_) break;
if (i >= pcap) { const uint32_t pb = smem_u32(&wfull[i - pcap]); while (!mbar_try1(pb, 0) && !*(volatile int*)&s_unp[1]) {} }
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, CT_BYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
}
}
__syncwarp();
PDL_WAIT();
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
const bool cdr_ = (cdr & 1) && !rsig;
if (n1 > 0) fl_drain<TN>(fl, n1 - ((cdr_ && n2 == 0) ? 1 : 0), out0, out1, T, N0, N1, lane);
for (int e = e0 + lane; e < e1; e += 32) {
const int4 r = esc[e];
const int row = r.x, k = r.y;
const float wv = __int_as_float(r.z), vv = __int_as_float(r.w);
float* o; int ld, r2;
if (row < N0) { o = out0; ld = N0; r2 = row; } else { o = out1; ld = N1; r2 = (row - N0) % N1; }
const float dv = wv - vv;
float xv[TN];
#pragma unroll
for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;
#pragma unroll
for (int t = 0; t < TN; t++)
if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
}
{
if (rsig) {
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(rsig, 1);
}
if (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);
}
return;
}
PDL_WAIT();
if constexpr (XU) mbar_wait(smem_u32(xfb), 0);
const bool er_ = (prew >> 21) & 1;
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
int nf = 0;
auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];
auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
const int slot = ii % S;
if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);
mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
const unsigned char* tp = smem + slot * STG;
ct_decode(tp, warp, lane, A);
const uint32_t b0 = XU ? smem_u32(xbuf) + (uint32_t)(xslot(ii) * BBYTES) : smem_u32(tp + CT_SLOT);
if constexpr (MS) {
const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint4 a = make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]);
#pragma unroll
for (int j = 0; j < TN / 8; j += 2) {
const int tok = 8 * (j + (mi >> 1)) + rr, ch = 2 * k + (mi & 1);
uint32_t q0, q1, q2, q3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(q0), "=r"(q1), "=r"(q2), "=r"(q3) : "r"(b0 + tok * 128 + ((ch ^ (tok & 7)) << 4)));
mma16816(&d[j * 4], a, q0, q1);
if (j + 1 < TN / 8) mma16816(&d[(j + 1) * 4], a, q2, q3);
}
}
__syncwarp();
if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
} else {
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
if (er_) {
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
} else {
wg_wait<1>();
if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
}
}
};
int i = 0;
const int last_end = u1 > u0 ? u1 : UP + r1;
auto run = [&](int ua, int ub) {
for (int u = ua; u < ub;) {
const int rb = u / KC;
const int seg_end = min(ub, (rb + 1) * KC);
const int i0 = i;
for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
if ((cdr & 1) && !rsig && u >= ub && ub == last_end) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);
}
template <int TN, int S, bool MS = false, bool XU = false>
static void wgemmc_launch(const CUtensorMap& xm, const CUtensorMap& xm3, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int BB = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + (XU ? 0 : BB);
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (XU ? 48 * BB + 16 : 0);
auto k = wgemmc_kernel<TN, S, MS, XU>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, g_cdr);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig) {
const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
int* rs = rsig.numel() ? rsig.data_ptr<int>() : nullptr;
TORCH_CHECK(rs == nullptr || (N0 % 128 == 0 && N > N0), "wgemmc rsig: router rows after the pooler rows");
const __nv_bfloat16* xr = (const __nv_bfloat16*)x.data_ptr();
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
int T = x.size(0), K = x.size(1);
int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
CUtensorMap xm;
make_map_rows(&xm, x.data_ptr(), T, K, TN);
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
const int ssel = (int)((prew >> 16) & 3);
const bool deep_ = (prew >> 18) & 1;
const bool xu_ = ((prew >> 28) & 1) && TN == 8 && rs == nullptr && ssel == 1 && !deep_ && !((prew >> 20) & 1)
&& ((long)(N / 128) * (K / 64) + 131) / 132 + 6 <= 48 && K % 256 == 0;
CUtensorMap xm3;
if (xu_) make_map_x3(&xm3, x.data_ptr(), T, K, TN, 4);
if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8 && deep_) wgemmc_launch<8, 14>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8 && ssel == 3) wgemmc_launch<8, 12>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8 && ssel == 2) wgemmc_launch<8, 6>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8) wgemmc_launch<8, 10>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 16 && ((prew >> 20) & 1)) wgemmc_launch<16, 10, true>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 24 && ((prew >> 20) & 1)) wgemmc_launch<24, 10, true>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 32 && ((prew >> 20) & 1)) wgemmc_launch<32, 10, true>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 16 && deep_) wgemmc_launch<16, 14>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
