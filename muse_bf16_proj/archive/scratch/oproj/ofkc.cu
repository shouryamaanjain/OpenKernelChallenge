constexpr int OFKC_CH = 6160;
DEV void ct_decode_h(uint32_t tile, int rg, int lane, uint32_t (&A)[4][4]) {
uint4 c0, c1, cw; uint32_t bb;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(c0.x), "=r"(c0.y), "=r"(c0.z), "=r"(c0.w) : "r"(tile + (rg * 3 + 0) * 512 + lane * 16));
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(c1.x), "=r"(c1.y), "=r"(c1.z), "=r"(c1.w) : "r"(tile + (rg * 3 + 1) * 512 + lane * 16));
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(cw.x), "=r"(cw.y), "=r"(cw.z), "=r"(cw.w) : "r"(tile + (rg * 3 + 2) * 512 + lane * 16));
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(bb) : "r"(tile + 6144));
const uint32_t b4 = bb * 0x01010101u;
const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
for (int s = 0; s < 4; s++) {
const uint32_t C = cs[s];
const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lw[2 * s]), "r"(h0), "r"(0x5140)); A[s][0] = r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lw[2 * s]), "r"(h0), "r"(0x7362)); A[s][1] = r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lw[2 * s + 1]), "r"(h1), "r"(0x5140)); A[s][2] = r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(lw[2 * s + 1]), "r"(h1), "r"(0x7362)); A[s][3] = r;
}
}
DEV void ofkc_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int ofkc_smem() { return 1024 + 99328 + 16 * 1024 + 2 * 8 * 64 * 4 + (16 + 1) * 8 + 64; }
__global__ void __launch_bounds__(320, 1)
ofkc_kernel(const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk, float* __restrict__ out,
int T, int N, float4* __restrict__ zbuf, int zn4, int pcap, const int* __restrict__ eoff, const int4* __restrict__ esc,
const __nv_bfloat16* __restrict__ xg) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
constexpr int KC = 16, XT = 1024;
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
unsigned char* wsm = smem;
unsigned char* xsm = smem + 99328;
float* red = (float*)(xsm + KC * XT);
uint64_t* wbar = (uint64_t*)(red + 2 * 8 * 64);
uint64_t* xbar = wbar + KC;
__shared__ int s_next, s_unp;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const unsigned char* wsrc = wpk + (size_t)blockIdx.x * KC * OFKC_CH;
auto issue = [&](int i) {
const int kc = (i & 1) * 8 + (i >> 1);
const uint32_t wb = smem_u32(&wbar[kc]);
mbar_expect_tx(wb, OFKC_CH);
bulk_g2s(smem_u32(wsm + kc * OFKC_CH), wsrc + (size_t)kc * OFKC_CH, OFKC_CH, wb);
};
if (tid == 0) {
s_next = 0; s_unp = 0;
for (int i = 0; i < KC; i++) mbar_init(smem_u32(&wbar[i]), 1);
mbar_init(smem_u32(xbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == 8) {
if (lane == 0) {
for (;;) {
const int i = atomicAdd(&s_next, 1);
if (i >= KC) break;
if (pcap > 0 && i >= pcap) {
const int j = i - pcap;
const uint32_t pb = smem_u32(&wbar[(j & 1) * 8 + (j >> 1)]);
while (!mbar_try1(pb, 0) && !*(volatile int*)&s_unp) {}
}
issue(i);
}
}
return;
}
if (warp == 9) {
PDL_WAIT();
if (lane == 0) {
PDL_TRIGGER();
*(volatile int*)&s_unp = 1;
const uint32_t xb = smem_u32(xbar);
mbar_expect_tx(xb, KC * XT);
tma_3d(smem_u32(xsm), &xmap3, 0, 0, 0, xb);
for (;;) {
const int i = atomicAdd(&s_next, 1);
if (i >= KC) break;
issue(i);
}
}
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
return;
}
PDL_WAIT();
const int rg = warp & 3, kh = warp >> 2;
float dk[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) { dk[s][0] = 0.f; dk[s][1] = 0.f; dk[s][2] = 0.f; dk[s][3] = 0.f; }
const uint32_t xa = (uint32_t)((lane & 7) * 128 + (((lane >> 3) ^ (lane & 7)) << 4)), xb2 = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) + 4) ^ (lane & 7)) << 4));
mbar_wait(smem_u32(xbar), 0);
#pragma unroll 2
for (int c = 0; c < 8; c++) {
const int kc = kh * 8 + c;
mbar_wait(smem_u32(&wbar[kc]), 0);
uint32_t A[4][4];
ct_decode_h(smem_u32(wsm + kc * OFKC_CH), rg, lane, A);
const uint32_t b0 = smem_u32(xsm + kc * XT);
uint32_t q[8];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(b0 + xa));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(q[4]), "=r"(q[5]), "=r"(q[6]), "=r"(q[7]) : "r"(b0 + xb2));
#pragma unroll
for (int k = 0; k < 4; k++) ofkc_mma(dk[k], A[k][0], A[k][1], A[k][2], A[k][3], q[2 * k], q[2 * k + 1]);
}
float d[4];
#pragma unroll
for (int j = 0; j < 4; j++) d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]);
const int r0 = rg * 16 + (lane >> 2), t0 = 2 * (lane & 3);
float* rh = red + kh * 8 * 64;
rh[t0 * 64 + r0] = d[0]; rh[(t0 + 1) * 64 + r0] = d[1];
rh[t0 * 64 + r0 + 8] = d[2]; rh[(t0 + 1) * 64 + r0 + 8] = d[3];
asm volatile("bar.sync 1, 256;" ::: "memory");
const int e0 = __ldg(eoff + blockIdx.x), e1 = __ldg(eoff + blockIdx.x + 1);
for (int idx = tid; idx < 16 * T; idx += 256) {
const int c = idx >> 4, r4 = (idx & 15) * 4;
float4 v = *(const float4*)&red[c * 64 + r4];
const float4 u = *(const float4*)&red[8 * 64 + c * 64 + r4];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
for (int e = e0; e < e1; e++) {
const int4 r = __ldg(esc + e);
const int dr = r.x - r4;
if (dr >= 0 && dr < 4) {
const float dv = (__int_as_float(r.z) - __int_as_float(r.w)) * __bfloat162float(xg[(size_t)c * 1024 + r.y]);
if (dr == 0) v.x += dv; else if (dr == 1) v.y += dv; else if (dr == 2) v.z += dv; else v.w += dv;
}
}
*(float4*)&out[(size_t)c * N + blockIdx.x * 64 + r4] = v;
}
}
void ofkc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap, torch::Tensor eoff, torch::Tensor esc) {
const int T = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
TORCH_CHECK(K == 1024 && N == 8192 && T >= 1 && T <= 8 && out.size(0) >= T && x.is_contiguous(), "ofkc: K 1024, N 8192, T <= 8");
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, 8, 16);
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
const int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
constexpr int sm = ofkc_smem();
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(ofkc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; }
launch_pdl(ofkc_kernel, dim3(128), dim3(320), (size_t)sm, at::cuda::getCurrentCUDAStream(), xm3, (const unsigned char*)wpk.data_ptr(),
out.data_ptr<float>(), T, N, zp, zn4, (int)pcap, (const int*)eoff.data_ptr<int>(), (const int4*)esc.data_ptr<int>(),
(const __nv_bfloat16*)x.data_ptr());
}
