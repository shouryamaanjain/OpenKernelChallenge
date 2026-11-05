template <int TN, int NWG, int R> constexpr int ofkr_smem() { return 1024 + R * 8192 + 16 * TN * 128 + (3 * R + 1) * 8 + 64; }
template <int TN, int NWG, int R>
__global__ void __launch_bounds__(64 + NWG * 128, 1)
ofkr_kernel(const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk, float* __restrict__ out,
int T, int N, float4* __restrict__ zbuf, int zn4, int pcap) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
constexpr int KC = 16, WH = 64 * 128, XT = TN * 128, RS = 68;
static_assert(R >= 8 && R < KC && KC % NWG == 0, "OFKR ring");
static_assert(NWG * TN * RS * 4 <= KC * XT, "OFKR: partials alias the x tiles");
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
unsigned char* wsm = smem;
unsigned char* xsm = smem + R * WH;
uint64_t* full = (uint64_t*)(xsm + KC * XT);
uint64_t* full2 = full + R;   // the second use of a slot gets its own barrier: no parity aliasing between consumers
uint64_t* empty = full2 + R;
uint64_t* xbar = empty + R;
float* red = (float*)xsm;
__shared__ int s_next, s_unp;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int rb = blockIdx.x >> 1, half = blockIdx.x & 1;
const unsigned char* wsrc = wpk + ((size_t)rb * KC * 128 + half * 64) * 128;
auto issue = [&](int i) {
const int s = i % R;
if (i >= R) mbar_wait(smem_u32(&empty[s]), 0);
const uint32_t fb = smem_u32(i >= R ? &full2[s] : &full[s]);
mbar_expect_tx(fb, WH);
bulk_g2s(smem_u32(wsm + s * WH), wsrc + (size_t)i * 128 * 128, WH, fb);
};
if (tid == 0) {
s_next = 0; s_unp = 0;
for (int i = 0; i < R; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&full2[i]), 1); mbar_init(smem_u32(&empty[i]), 1); }
mbar_init(smem_u32(xbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == NWG * 4) {
if (lane == 0) {
for (;;) {
const int i = atomicAdd(&s_next, 1);
if (i >= R) { if (i < KC) { while (!*(volatile int*)&s_unp) {} issue(i); for (;;) { const int k = atomicAdd(&s_next, 1); if (k >= KC) break; issue(k); } } break; }
if (pcap > 0 && i >= pcap) {
const uint32_t pb = smem_u32(&full[(i - pcap) % R]);
while (!mbar_try1(pb, 0) && !*(volatile int*)&s_unp) {}
}
issue(i);
}
}
return;
}
if (warp == NWG * 4 + 1) {
PDL_WAIT();
if (lane == 0) {
PDL_TRIGGER();
const uint32_t xb = smem_u32(xbar);
mbar_expect_tx(xb, KC * XT);
tma_3d(smem_u32(xsm), &xmap3, 0, 0, 0, xb);
*(volatile int*)&s_unp = 1;
}
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
return;
}
PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
mbar_wait(smem_u32(xbar), 0);
#pragma unroll 1
for (int c = 0; c < KC / NWG; c++) {
const int i = c * NWG + wg, s = i % R;
mbar_wait(smem_u32(i >= R ? &full2[s] : &full[s]), 0);
const uint32_t a0 = smem_u32(wsm + s * WH), b0 = smem_u32(xsm + i * XT);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<0>();
if (i + R < KC) {
asm volatile("bar.sync %0, 128;" :: "r"(2 + wg) : "memory");
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[s]));
}
}
asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");
const int r0 = wi * 16 + (lane >> 2);
#pragma unroll
for (int j = 0; j < TN / 8; j++) {
const int c = j * 8 + (lane & 3) * 2;
#pragma unroll
for (int h = 0; h < 2; h++) {
red[(wg * TN + c) * RS + r0 + h * 8] = d[j * 4 + h * 2];
red[(wg * TN + c + 1) * RS + r0 + h * 8] = d[j * 4 + h * 2 + 1];
}
}
asm volatile("bar.sync 1, %0;" :: "n"(NWG * 128) : "memory");
for (int idx = tid; idx < 16 * T; idx += NWG * 128) {
const int c = idx >> 4, r4 = (idx & 15) * 4;
float4 v = *(const float4*)&red[c * RS + r4];
#pragma unroll
for (int w = 1; w < NWG; w++) {
const float4 u = *(const float4*)&red[(w * TN + c) * RS + r4];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
}
*(float4*)&out[(size_t)c * N + blockIdx.x * 64 + r4] = v;
}
}
template <int TN, int NWG, int R>
static void ofkr_launch(const CUtensorMap& xm3, const unsigned char* wpk, float* out, int T, int N, float4* zp, int zn4, int pcap) {
constexpr int sm = ofkr_smem<TN, NWG, R>();
auto k = ofkr_kernel<TN, NWG, R>;
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; }
launch_pdl(k, dim3(N / 64), dim3(64 + NWG * 128), (size_t)sm, at::cuda::getCurrentCUDAStream(), xm3, wpk, out, T, N, zp, zn4, pcap);
}
void ofkr(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap) {
const int T = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
TORCH_CHECK(K == 1024 && N % 128 == 0 && T >= 1 && T <= 32 && out.size(0) >= T, "ofkr: K 1024, T <= 32");
const int nwg = (int)((pcap >> 8) & 0xff) == 2 ? 2 : 4;
const int pc = (int)(pcap & 0xff);
const int TN = T <= 8 ? 8 : T <= 16 ? 16 : 32;
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, TN, 16);
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
const int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* o = out.data_ptr<float>();
const int rr = (int)((pcap >> 16) & 0xff);
if (TN == 8) { if (nwg == 2) ofkr_launch<8, 2, 14>(xm3, wp, o, T, N, zp, zn4, pc); else ofkr_launch<8, 4, 14>(xm3, wp, o, T, N, zp, zn4, pc); }
else if (TN == 16) {
if (rr == 8) ofkr_launch<16, 2, 8>(xm3, wp, o, T, N, zp, zn4, pc);
else if (rr == 12) ofkr_launch<16, 2, 12>(xm3, wp, o, T, N, zp, zn4, pc);
else if (rr == 14) ofkr_launch<16, 2, 14>(xm3, wp, o, T, N, zp, zn4, pc);
else if (nwg == 2) ofkr_launch<16, 2, 10>(xm3, wp, o, T, N, zp, zn4, pc); else ofkr_launch<16, 4, 10>(xm3, wp, o, T, N, zp, zn4, pc);
} else {
if (rr == 10) ofkr_launch<32, 2, 10>(xm3, wp, o, T, N, zp, zn4, pc);
else if (rr == 12) ofkr_launch<32, 2, 12>(xm3, wp, o, T, N, zp, zn4, pc);
else if (nwg == 2) ofkr_launch<32, 2, 8>(xm3, wp, o, T, N, zp, zn4, pc); else ofkr_launch<32, 4, 8>(xm3, wp, o, T, N, zp, zn4, pc);
}
}
