
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1) OGL(256, 1, 1, 5, 1, 0, 1, 1)
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
namespace dg {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {
uint64_t d = 0;
d |= (uint64_t)((saddr >> 4) & 0x3FFF);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void cluster_sync() {
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV float4 ld_dsmem4(uint32_t a) {
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
return v;
}
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
"wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
: "l"(da), "l"(db), "r"(acc));
}
template <int MT, int NC, int CL, int STG, bool PUSH = false>
struct Geo {
static constexpr int XT = MT * 128;
static constexpr int WT = NC * 128;
static constexpr int STAGE = XT + WT;
static constexpr int RING = STG * STAGE;
static constexpr int TPR = MT / CL;
static constexpr int CHUNK = TPR * NC * 4;
static constexpr int RECV = (CL - 1) * CHUNK;
static constexpr int BODY = PUSH ? RING + RECV : (RING > (2 * CL - 1) * CHUNK ? RING : (2 * CL - 1) * CHUNK);
static constexpr int RECV0 = PUSH ? RING : CL * CHUNK;
static constexpr int SMEM = 1024 + BODY + (2 * STG + 1) * 8 + 64;
};
DEV void bulk_s2s(uint32_t dst_cluster, uint32_t src, uint32_t bytes, uint32_t bar_cluster) {
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst_cluster), "r"(src), "r"(bytes), "r"(bar_cluster) : "memory");
}
template <int MT, int NC, int CL, int STG, bool PUSH = false>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, __nv_bfloat16* __restrict__ out,
int m, int N, int KS, long long* dbg, int ntiles, int pk, int pdl) {
#define DG_TS(k) if (dbg && threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); dbg[blockIdx.x * 8 + (k)] = t_; }
#define DG_CK(k) if (dbg && threadIdx.x == 128) { dbg[2048 + blockIdx.x * 8 + (k)] = clock64(); }
DG_TS(0)
constexpr int NCW = MT / 64, NTH = (NCW + 1) * 128;
using GG = Geo<MT, NC, CL, STG, PUSH>;
constexpr int TPR = GG::TPR, NCH = NC / 8;
extern __shared__ __align__(1024) unsigned char smem_raw[];
unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
const uint32_t sb = s2u(smem);
uint64_t* full = (uint64_t*)(smem + GG::BODY);
uint64_t* empty = full + STG;
uint64_t* rbar = empty + STG;
const int tid = threadIdx.x, wgi = tid >> 7;
const int rank = blockIdx.x % CL, tile = (blockIdx.x / CL) % ntiles, t0 = (blockIdx.x / CL / ntiles) * MT;
const int kb0 = rank * KS, n0 = tile * NC;
auto issue = [&](int s) {
const int slot = s % STG;
const uint32_t bar = s2u(&full[slot]);
mbar_expect_tx(bar, GG::STAGE);
tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);
else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);
};
if (tid == 0) {
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
mbar_init(s2u(rbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
for (int s = 0; s < STG && s < KS; s++) issue(s);
if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);
}
__syncthreads();
if (PUSH && CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
float acc[NC / 2];
#pragma unroll
for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
if (wgi == 0) {
if (tid == 0) {
for (int s = STG; s < KS; s++) {
mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
issue(s);
}
}
} else {
const int cw = wgi - 1;
for (int s = 0; s < KS; s++) {
const int slot = s % STG;
mbar_wait(s2u(&full[slot]), (s / STG) & 1);
if (s == 0) { DG_TS(1) }
const uint32_t xa = sb + slot * GG::STAGE + cw * 64 * 128;
const uint32_t wa = sb + slot * GG::STAGE + GG::XT;
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_ss<NC>(acc, make_desc(xa + k * 32), make_desc(wa + k * 32), (s | k) != 0);
wg_commit();
wg_wait<1>();
if (s > 0 && (tid & 127) == 0) mbar_arrive(s2u(&empty[(s - 1) % STG]));
}
wg_wait<0>();
DG_TS(2)
}
if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int FR = NCH * 32 * 16;
const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
const int tw = cw * 64 + w * 16;
const int own = tw / TPR, wo = (tw - own * TPR) / 16;
if (PUSH && CL > 1) {
if (wgi > 0) {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (own != rank) {
const int slot = rank < own ? rank : rank - 1;
uint32_t dst, bar;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sb + GG::RECV0 + (uint32_t)(slot * GG::CHUNK + wo * FR + l * 16)), "r"(own));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(own));
#pragma unroll
for (int j = 0; j < NCH; j++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
} else {
mbar_wait(s2u(rbar), 0);
#pragma unroll
for (int q = 0; q < CL - 1; q++) {
const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
for (int j = 0; j < NCH; j++) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
}
}
}
}
}
if (!PUSH && CL > 1) {
if (wgi > 0) named_sync(1, NCW * 128);
if (wgi > 0 && own != rank) {
const uint32_t st = sb + (uint32_t)((own * (TPR / 16) + wo) * FR + l * 16);
#pragma unroll
for (int j = 0; j < NCH; j++)
asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(st + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]),
"f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__syncthreads();
DG_TS(3)
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (tid == 0) {
#pragma unroll
for (int q = 1; q < CL; q++) {
const int r = (rank + q) % CL;
const int slot = rank < r ? rank : rank - 1;
bulk_s2s(mapa(sb + GG::RECV0 + slot * GG::CHUNK, r), sb + r * GG::CHUNK, GG::CHUNK, mapa(s2u(rbar), r));
}
}
if (wgi > 0 && own == rank) {
mbar_wait(s2u(rbar), 0);
#pragma unroll
for (int q = 0; q < CL - 1; q++) {
const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
for (int j = 0; j < NCH; j++) {
float4 v;
asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
}
}
}
DG_TS(5)
if (wgi == 0 || own != rank) mbar_wait(s2u(rbar), 0);
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
if (wgi > 0 && own == rank) {
const int t = t0 + tw + (l >> 2);
#pragma unroll
for (int j = 0; j < NCH; j++) {
const int n = n0 + 8 * j + 2 * (l & 3);
if (n < N) {
__nv_bfloat162 h0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]), h1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
if (t < m) *(__nv_bfloat162*)(out + (size_t)t * N + n) = h0;
if (t + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t + 8) * N + n) = h1;
}
}
}
DG_TS(6)
if (!PUSH && CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
DG_TS(4)
DG_CK(7)
}
}
static PFN_cuTensorMapEncodeTiled_v12000 dg_get_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
}
return fn;
}
static CUtensorMap dg_map(const void* ptr, int rows, int K, int box_rows) {
CUtensorMap map;
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = dg_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
return map;
}
static int g_px_pdl = 0; void px_set_pdl(int64_t v) { g_px_pdl = (int)v; }
static int px_pdl_(cudaLaunchAttribute* a) { if (g_px_pdl & 1) { a->id = cudaLaunchAttributeProgrammaticStreamSerialization; a->val.programmaticStreamSerializationAllowed = 1; return 1; } return 0; }
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg) {
long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
const int m = x.size(0), K = x.size(1), N = out.size(1), pk = w.size(1) == 64 && K != 64 ? 1 : 0;
TORCH_CHECK(K % (64 * CL) == 0, "dg: K must split into CL ranges of whole k-blocks");
const int KS = K / 64 / (int)CL, ntiles = (N + (int)NC - 1) / (int)NC, ttiles = (m + (int)MT - 1) / (int)MT;
CUtensorMap xmap = dg_map(x.data_ptr(), m, K, (int)MT);
CUtensorMap wmap = pk ? dg_map(w.data_ptr(), (int)w.size(0), 64, (int)NC) : dg_map(w.data_ptr(), N, K, (int)NC);
auto st = at::cuda::getCurrentCUDAStream();
#define DGL(mt, nc, cl, stg) DGX(mt, nc, cl, stg, false, stg)
#define DGP(mt, nc, cl, stg) DGX(mt, nc, cl, stg, true, (stg + 100))
#define DGX(mt, nc, cl, stg, push, code)                                                                            \
if (MT == mt && NC == nc && CL == cl && STG == code) {                                                            \
using GG = dg::Geo<mt, nc, cl, stg, push>;                                                                      \
auto kf = dg::kern<mt, nc, cl, stg, push>;                                                                      \
static bool init = false;                                                                                       \
if (!init) {                                                                                                    \
cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                              \
if (cl > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                       \
init = true;                                                                                                  \
}                                                                                                               \
cudaLaunchConfig_t lc = {};                                                                                     \
lc.gridDim = dim3((unsigned)(ttiles * ntiles * cl)); lc.blockDim = dim3((mt / 64 + 1) * 128); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
lc.attrs = at; lc.numAttrs = 1 + px_pdl_(at + 1);                                                                                 \
cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, (__nv_bfloat16*)out.data_ptr(), m, N, KS, dbgp, ntiles, pk, g_px_pdl & 1);              \
TORCH_CHECK(e == cudaSuccess, "dg launch: ", cudaGetErrorString(e));                                            \
return;                                                                                                         \
}
DGP(128, 80, 4, 7)
TORCH_CHECK(false, "dg: no instantiation for MT=", MT, " NC=", NC, " CL=", CL, " STG=", STG);
}
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
namespace og {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"((uint64_t)src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {
uint64_t d = 0;
d |= (uint64_t)((saddr >> 4) & 0x3FFF);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t mask) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
DEV void mbar_arrive_remote(uint32_t bar, uint32_t rank) {
uint32_t rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(bar), "r"(rank));
asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb) : "memory");
}
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef OG_TL
#define TLON 1
#else
#define TLON 0
#endif
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int N> DEV void wgmma_ss(float* d, uint64_t da, uint64_t db, int acc);
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, int acc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
"wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
: "l"(da), "l"(db), "r"(acc));
}
template <int NT, int NWG, int KQ, int STG, int KB, int MW = 1>
struct Geo {
static constexpr int TN = NT / NWG;
static constexpr int NCW = MW * NWG * KQ;
static constexpr int THREADS = NCW * 128 + 32;
static constexpr int WT = MW * 64 * 128;
static constexpr int XT = NT * 128;
static constexpr int STAGE = WT + XT;
static constexpr int RING = STG * STAGE;
static constexpr int OUT = MW * NT * 128;
static constexpr int RED = (KQ - 1) * MW * NT * 64 * 4;
static constexpr int A0 = RING > RED ? RING : RED;
static constexpr bool SEP = 1024 + A0 + OUT + 2 * STG * 8 + 64 <= 232448;
static constexpr int OUT0 = SEP ? A0 : RED;
static constexpr int BODY = SEP ? A0 + OUT : (RING > RED + OUT ? RING : RED + OUT);
static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
static_assert(TN % 16 == 0 && TN <= 256 && NT <= 256, "NT");
static_assert(SMEM <= 232448, "shared memory");
static_assert(STG <= KB && KB % KQ == 0, "STG");
};
template <int NT, int NWG, int KQ, int STG, int KB, int WP, int abl, int MW, int CL>
__global__ void __launch_bounds__(Geo<NT, NWG, KQ, STG, KB, MW>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes, int pdl) {
using GG = Geo<NT, NWG, KQ, STG, KB, MW>;
constexpr int TN = GG::TN;
extern __shared__ __align__(1024) unsigned char smem_raw[];
unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
const uint32_t sb = s2u(smem);
uint64_t* full = (uint64_t*)(smem + GG::BODY);
uint64_t* empty = full + STG;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int cta = blockIdx.x, r0 = cta * 64 * MW, lc = (abl & 1) ? 0 : cta, lr0 = lc * 64 * MW, ty = blockIdx.y, t0 = ty * NT;
constexpr int PW = GG::NCW * 4;
long long t_start = 0;
if (TLON && dbg && tid == 0) t_start = gtime();
if (warp == PW && lane == 0) {
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
if (!WP) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
for (int s = 0; s < STG; s++) { mbar_init(s2u(&full[s]), 1); if (STG < KB) mbar_init(s2u(&empty[s]), MW * NWG * CL); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
for (int s = 0; s < STG; s++) {
const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE;
mbar_expect_tx(bar, GG::WT + xbytes);
if (WP) {
#pragma unroll
for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
} else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
if (CL == 1 && !pdl) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
}
if (pdl) { asm volatile("griddepcontrol.wait;" ::: "memory"); if (CL == 1) for (int s = 0; s < STG; s++) tma_2d(sb + s * GG::STAGE + GG::WT, &xmap, s * 64, t0, s2u(&full[s])); }
}
if (CL > 1) {
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (warp == PW && lane == 0) {
const uint32_t rk = cta_rank();
for (int s = 0; s < STG; s++) {
const uint32_t bar = s2u(&full[s]), dst = sb + s * GG::STAGE + GG::WT + rk * (xbytes / CL);
tma_2d_mc(dst, &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
}
}
} else {
__syncthreads();
}
if (warp == PW) {
if (STG < KB && lane == 0) {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
for (int s = STG; s < KB; s++) {
const int slot = s % STG;
mbar_wait(s2u(&empty[slot]), ((s / STG) - 1) & 1);
const uint32_t bar = s2u(&full[slot]), dst = sb + slot * GG::STAGE;
mbar_expect_tx(bar, GG::WT + xbytes);
if (WP) {
#pragma unroll
for (int mw = 0; mw < MW; mw++) bulk_g2s_h(dst + mw * 8192, wpk + ((size_t)(lc * MW + mw) * KB + s) * 4096, 8192, bar, pol);
} else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
else {
const uint32_t rk = cta_rank();
tma_2d_mc(dst + GG::WT + rk * (xbytes / CL), &xmap, s * 64, t0 + rk * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
}
}
}
return;
}
const int wg = warp >> 2, kq = wg / (NWG * MW), tq = (wg % (NWG * MW)) / MW, mw = wg % MW, ltid = tid & 127;
float acc[TN / 2];
#pragma unroll
for (int i = 0; i < TN / 2; i++) acc[i] = 0.f;
#pragma unroll 1
for (int it = 0; it < KB / KQ; it++) {
const int s = it * KQ + kq;
const int slot = s % STG;
mbar_wait(s2u(&full[slot]), (s / STG) & 1);
if (TLON && dbg && ltid == 0 && wg < 3) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 2 + wg * 16 + s % 16] = gtime();
const uint32_t wa = sb + slot * GG::STAGE + mw * 8192, xa = sb + slot * GG::STAGE + GG::WT + tq * TN * 128;
wg_fence();
if (!(abl & 2)) {
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_ss<TN>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32), 1);
}
wg_commit();
if (STG < KB) {
wg_wait<1>();
if (it > 0 && ltid == 0 && s - KQ < KB - STG) {
const uint32_t eb = s2u(&empty[(s - KQ) % STG]);
if (CL == 1) mbar_arrive(eb);
else {
#pragma unroll
for (int r = 0; r < CL; r++) mbar_arrive_remote(eb, r);
}
}
}
}
wg_wait<0>();
if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
if (TLON && dbg && ltid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 50 + wg] = gtime();
if (KQ > 1) {
named_sync(1, GG::NCW * 128);
float* red = (float*)smem;
if (kq > 0) {
float* p = red + ((size_t)(((kq - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
for (int i = 0; i < TN / 2; i++) p[i * 128] = acc[i];
}
named_sync(1, GG::NCW * 128);
if (kq > 0) return;
#pragma unroll
for (int q = 1; q < KQ; q++) {
const float* p = red + ((size_t)(((q - 1) * NWG + tq) * MW + mw) * (TN / 2)) * 128 + ltid;
#pragma unroll
for (int i = 0; i < TN / 2; i++) acc[i] += p[i * 128];
}
} else if (!GG::SEP) {
named_sync(1, GG::NCW * 128);
}
if (abl & 8) return;
unsigned char* ot = smem + GG::OUT0 + mw * NT * 128;
const int w4 = warp & 3, g = lane >> 2, odd = g & 1;
if (abl & 64) {
#pragma unroll
for (int j = 0; j < TN / 8; j++) {
#pragma unroll
for (int h = 0; h < 2; h++) {
const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];
const float rcv = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
const float lo = odd ? rcv : a0, hi = odd ? a1 : rcv;
const int t = tq * TN + 8 * j + 2 * (lane & 3) + odd, r = 16 * w4 + (g & ~1) + 8 * h;
uint32_t pk;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(hi), "f"(lo));
*(uint32_t*)(ot + t * 128 + ((((r >> 3) ^ (t & 7)) << 4) | ((r & 7) << 1))) = pk;
}
}
} else {
const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
#pragma unroll
for (int j = 0; j < TN / 8; j += 2) {
uint32_t p0, p1, p2, p3;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
const int t = tq * TN + 8 * (j + tb) + i8;
const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
named_sync(2, MW * NWG * 128);
if (TLON && dbg && tid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 60] = gtime();
if (tid == 0 && !(abl & 4)) {
#pragma unroll
for (int q = 0; q < MW; q++)
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(r0 + 64 * q), "r"(t0), "r"(sb + GG::OUT0 + q * NT * 128) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
if (abl & 32) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
else asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
if (TLON && dbg) { dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64] = t_start; dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 1] = gtime(); }
}
}
}
static PFN_cuTensorMapEncodeTiled_v12000 og_get_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
}
return fn;
}
static CUtensorMap og_map(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool swz) {
CUtensorMap map;
cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
cuuint32_t estr[2] = {1, 1};
CUresult r = og_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, swz ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
return map;
}
void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP,
torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL) {
const int m = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(N % (64 * MW) == 0 && K % 64 == 0 && (m <= NT || (MW > 1 && m % NT == 0)), "og: shape");
const int xrows = m >= NT ? (int)NT : ((m + 7) / 8) * 8;
TORCH_CHECK(CL == 1 || xrows == NT, "og: CL > 1 needs m == NT");
CUtensorMap xmap = og_map(x.data_ptr(), m, K, 64, xrows / (int)CL, true);
CUtensorMap wmap = WP ? xmap : og_map(w.data_ptr(), N, K, 64, 64 * (int)MW, true);
CUtensorMap omap = og_map(out.data_ptr(), m, N, 64, (int)NT, true);
long long* dp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
auto st = at::cuda::getCurrentCUDAStream();
#define OGL(nt, nwg, kq, stg, wp, ab, mw, cl)                                                                                  \
if (NT == nt && NWG == nwg && KQ == kq && STG == stg && WP == wp && abl == ab && MW == mw && CL == cl && K == 1024) {                                  \
using GG = og::Geo<nt, nwg, kq, stg, 16, mw>;                                                                       \
auto kf = og::kern<nt, nwg, kq, stg, 16, wp, ab, mw, cl>;                                                                   \
static bool init = false;                                                                                       \
if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
cudaLaunchConfig_t lc{};                                                                                        \
lc.gridDim = dim3(N / (64 * mw), (m + nt - 1) / nt); lc.blockDim = dim3(GG::THREADS); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
lc.attrs = at; lc.numAttrs = 1 + px_pdl_(at + 1);                                                                                 \
cudaLaunchKernelEx(&lc, kf, xmap, wmap, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128, g_px_pdl & 1);             \
cudaError_t e = cudaGetLastError();                                                                             \
TORCH_CHECK(e == cudaSuccess, "og launch: ", cudaGetErrorString(e));                                            \
return;                                                                                                         \
}
OG_LIST
TORCH_CHECK(false, "og: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
}
#ifndef RTWS_LIST
#define RTWS_LIST RTWL(128, 32, 8) RTWL(128, 16, 6) RTWL(64, 32, 8)
#endif
