#pragma unroll
for (int o = 16; o > 0; o >>= 1) m0 |= __shfl_xor_sync(0xffffffffu, m0, o);
cm = m0;
}
if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
return;
}
PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
int nf = 0;
auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
int i = 0;
for (int u = u0; u < u1;) {
const int rb = u / KC;
const int seg_end = min(u1, (rb + 1) * KC);
const int i0 = i;
for (; u < seg_end; ++u, ++i) {
const int slot = i % S;
if (pcap && i < nw0_) mbar_wait(smem_u32(&wfull[i]), 0);
mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
}
static void make_map_rows(CUtensorMap* m, const void* base, int rows, int cols, int box_rows) {
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = get_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
}
template <int TN, int S, bool ZM = false, int ZMU = 4>
static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
int wm_G = 0, int wm_skip = 0, int wm_n = 0, const float* zr = nullptr, const int* zids = nullptr,
const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr) {
constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0);
auto k = wgemm_kernel<TN, S, ZM, ZMU>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss, (ZM ? 0 : g_cdr));
}
void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb) {
const int T = (int)ids.size(0) * 8, K = 4096;
TORCH_CHECK(T == 8 && Y.size(0) >= T && Y.size(1) == N && ss.numel() >= T, "wgemmz: one token (8 route columns)");
const int zk = (int)((prew >> 24) & 0xff);
TORCH_CHECK(zk == 0 ? (long)(N / 128) * (K / 64) <= 132L * 4 : (zk <= 8 && (long)(N / 128) * (K / 64) <= 132L * zk), "wgemmz: units per CTA");
CUtensorMap xm;
make_map_rows(&xm, z.data_ptr(), 64, 8192, 8);
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* yo = Y.data_ptr<float>();
const float* zr = z.data_ptr<float>(); const int* zi = ids.data_ptr<int>(); const int* zl = ls.data_ptr<int>();
const float* zg = gs2.data_ptr<float>(); const float* zw = pw.data_ptr<float>(); float* zs = ss.data_ptr<float>();
const int pr = (int)(prew & 0xff) | (zk << 24);
if (zk > 4) wgemm_launch<8, 8, true, 8>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,
zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,
zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
}
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
int64_t prew) {
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
int T = x.size(0), K = x.size(1);
int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
CUtensorMap xm;
make_map_rows(&xm, x.data_ptr(), T, K, TN);
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
const int grid = (int)((prew >> 24) & 0xff);
if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
else if (TN == 16 && grid) wgemm_launch<16, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
else if (TN == 24 && grid) wgemm_launch<24, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
else if (grid) wgemm_launch<32, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}
constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;
DEV void wgmma_n24(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int TN> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t desc) {
if constexpr (TN == 8) wgmma_n8(d, a[0], a[1], a[2], a[3], desc);
else if constexpr (TN == 16) wgmma_n16(d, a[0], a[1], a[2], a[3], desc);
else if constexpr (TN == 24) wgmma_n24(d, a[0], a[1], a[2], a[3], desc);
else wgmma_n32(d, a[0], a[1], a[2], a[3], desc);
}
DEV uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
DEV void ct_decode(const unsigned char* tile, int w, int lane, uint32_t (&A)[4][4]) {
const uint4 c0 = *(const uint4*)(tile + (w * 3 + 0) * 512 + lane * 16);
const uint4 c1 = *(const uint4*)(tile + (w * 3 + 1) * 512 + lane * 16);
const uint4 cw = *(const uint4*)(tile + (w * 3 + 2) * 512 + lane * 16);
const uint32_t b4 = *(const uint32_t*)(tile + CT_DATA) * 0x01010101u;
const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
for (int s = 0; s < 4; s++) {
const uint32_t C = cs[s];
const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
}
}
DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
static void make_map_x3(CUtensorMap* m, const void* base, int rows, int cols, int box_rows, int xg) {
cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(cols / 64)};
cuuint64_t strides[2] = {(cuuint64_t)cols * 2, 128};
cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)xg};
cuuint32_t estr[3] = {1, 1, 1};
CUresult r = get_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides, box, estr,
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
