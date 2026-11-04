// OFK: o-proj (BF16 128-row x 64-k tiles from _pack_tiles) with full-K 64-row CTAs.
// CTA b owns rows [64 b, 64 b + 64) (half b & 1 of row block b >> 1) for all OFK_KC k-chunks: no split-K, no
// red.add flush. Its W (OFK_KC 8 KB halves) is issued before the PDL wait (the first pcap chunks, or all when pcap is
// 0), x [T x K] arrives in one 3D TMA right after the wait (before any remaining W), NWG warpgroups split the
// k-chunks (SS wgmma m64nTNk16), the partials are summed in shared memory (aliasing the dead x tiles) and written with
// plain coalesced float4 stores. Two side warps: P issues the W chunks before the wait (pcap > 0: at most pcap 8 KB
// chunks in flight, as the wgemm's paced prefetch; pcap 0: all at once), X waits, issues x, unpaces P, issues the rest
// (chunks are claimed through a shared counter) and zeroes zbuf (the o-proj's side duty).
constexpr int OFK_KC = 16;
template <int TN, int NWG> constexpr int ofk_smem() { return 1024 + OFK_KC * 8192 + OFK_KC * TN * 128 + (OFK_KC + 1) * 8; }
template <int TN, int NWG>
__global__ void __launch_bounds__(64 + NWG * 128, 1)
ofk_kernel(const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk, float* __restrict__ out,
int T, int N, float4* __restrict__ zbuf, int zn4, int pcap) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
static_assert(OFK_KC % NWG == 0, "OFK: k-chunks per warpgroup");
static_assert(NWG * TN * 68 * 4 <= OFK_KC * TN * 128, "OFK: partials alias the x tiles");
constexpr int WH = 64 * 128, XT = TN * 128, KPW = OFK_KC / NWG, RS = 68;
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
unsigned char* wsm = smem;
unsigned char* xsm = smem + OFK_KC * WH;
uint64_t* wbar = (uint64_t*)(xsm + OFK_KC * XT);
uint64_t* xbar = wbar + OFK_KC;
float* red = (float*)xsm;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int rb = blockIdx.x >> 1, half = blockIdx.x & 1;
const unsigned char* wsrc = wpk + ((size_t)rb * OFK_KC * 128 + half * 64) * 128;
__shared__ int s_next, s_unp;
auto issue = [&](int i) {
const int kc = (i % NWG) * KPW + i / NWG;
const uint32_t wb = smem_u32(&wbar[kc]);
mbar_expect_tx(wb, WH);
bulk_g2s(smem_u32(wsm + kc * WH), wsrc + (size_t)kc * 128 * 128, WH, wb);
};
if (tid == 0) {
s_next = 0; s_unp = 0;
for (int i = 0; i < OFK_KC; i++) mbar_init(smem_u32(&wbar[i]), 1);
mbar_init(smem_u32(xbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == NWG * 4) {
if (lane == 0) {
for (;;) {
const int i = atomicAdd(&s_next, 1);
if (i >= OFK_KC) break;
if (pcap > 0 && i >= pcap) {
const int j = i - pcap;
const uint32_t pb = smem_u32(&wbar[(j % NWG) * KPW + j / NWG]);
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
*(volatile int*)&s_unp = 1;
const uint32_t xb = smem_u32(xbar);
mbar_expect_tx(xb, OFK_KC * XT);
tma_3d(smem_u32(xsm), &xmap3, 0, 0, 0, xb);
for (;;) {
const int i = atomicAdd(&s_next, 1);
if (i >= OFK_KC) break;
issue(i);
}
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
#pragma unroll
for (int c = 0; c < KPW; c++) mbar_wait(smem_u32(&wbar[wg * KPW + c]), 0);
wg_fence();
#pragma unroll
for (int c = 0; c < KPW; c++) {
const int kc = wg * KPW + c;
const uint32_t a0 = smem_u32(wsm + kc * WH), b0 = smem_u32(xsm + kc * XT);
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
}
wg_commit();
wg_wait<0>();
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
template <int TN, int NWG>
static void ofk_launch(const CUtensorMap& xm3, const unsigned char* wpk, float* out, int T, int N, float4* zp, int zn4, int pcap) {
constexpr int sm = ofk_smem<TN, NWG>();
auto k = ofk_kernel<TN, NWG>;
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; }
launch_pdl(k, dim3(N / 64), dim3(64 + NWG * 128), (size_t)sm, at::cuda::getCurrentCUDAStream(), xm3, wpk, out, T, N, zp, zn4, pcap);
}
void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap) {
const int nwg = (int)((pcap >> 8) & 0xff) == 2 ? 2 : 4;
pcap &= 0xff;
const int T = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
TORCH_CHECK(K == 64 * OFK_KC && N % 128 == 0 && T >= 1 && T <= 32 && out.size(0) >= T, "ofk: K 1024, N % 128, T <= 32");
const int TN = T <= 8 ? 8 : T <= 16 ? 16 : 32;
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, TN, OFK_KC);
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
const int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* o = out.data_ptr<float>();
if (nwg == 2) {
if (TN == 8) ofk_launch<8, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);
else if (TN == 16) ofk_launch<16, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);
else ofk_launch<32, 2>(xm3, wp, o, T, N, zp, zn4, (int)pcap);
} else {
if (TN == 8) ofk_launch<8, 4>(xm3, wp, o, T, N, zp, zn4, (int)pcap);
else if (TN == 16) ofk_launch<16, 4>(xm3, wp, o, T, N, zp, zn4, (int)pcap);
else ofk_launch<32, 4>(xm3, wp, o, T, N, zp, zn4, (int)pcap);
}
}
