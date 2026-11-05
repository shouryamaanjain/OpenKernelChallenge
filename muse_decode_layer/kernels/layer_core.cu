
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#include <utility>
#define DEV __device__ __forceinline__
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
extern int g_lc_pending;
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
cudaLaunchAttribute attr[1];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
static int nopdl = -1;
if (nopdl < 0) { const char* v = getenv("MUSE_NOPDL"); nopdl = (v && v[0] == '1') ? 1 : 0; }
cfg.attrs = attr; cfg.numAttrs = (nopdl || g_lc_pending) ? 0 : 1;
g_lc_pending = 0;
cudaError_t e = cudaLaunchKernelEx(&cfg, kern, std::forward<Args>(args)...);
TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
}
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV uint64_t pol_evict_first() {
uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol_evict_first()) : "memory");
}
DEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV float warp_sum(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
return v;
}
DEV float block_sum(float v, float* sh) {
v = warp_sum(v);
int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
__syncthreads();
if (lane == 0) sh[warp] = v;
__syncthreads();
float r = lane < (int)(blockDim.x >> 5) ? sh[lane] : 0.f;
return warp_sum(r);
}
__device__ __forceinline__ void l2_discard(const void* p) { asm volatile("discard.global.L2 [%0], 128;" :: "l"(p) : "memory"); }
__global__ void boundary1_kernel(const float* __restrict__ a, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta,
const float* __restrict__ gain, float* __restrict__ s_out,
__nv_bfloat16* __restrict__ h_out) {
__shared__ float sh[32];
const int t = blockIdx.x;
const int i0 = threadIdx.x * 8;
float al[8], be[8], gn[8], sv[8], av[8];
*(float4*)&al[0] = __ldg((const float4*)(alpha + i0)); *(float4*)&al[4] = __ldg((const float4*)(alpha + i0 + 4));
*(float4*)&be[0] = __ldg((const float4*)(beta + i0)); *(float4*)&be[4] = __ldg((const float4*)(beta + i0 + 4));
*(float4*)&gn[0] = __ldg((const float4*)(gain + i0)); *(float4*)&gn[4] = __ldg((const float4*)(gain + i0 + 4));
const float* sr = s + (size_t)t * 8192 + i0;
*(float4*)&sv[0] = __ldg((const float4*)sr); *(float4*)&sv[4] = __ldg((const float4*)(sr + 4));
PDL_WAIT(); PDL_TRIGGER();
const float* ar = a + (size_t)t * 8192 + i0;
*(float4*)&av[0] = __ldcg((const float4*)ar); *(float4*)&av[4] = __ldcg((const float4*)(ar + 4));
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) ss += av[k] * av[k];
const float ra = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
if ((threadIdx.x & 3) == 0) l2_discard(ar);
float ss2 = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
sv[k] = al[k] * sv[k] + be[k] * (av[k] * ra);
ss2 += sv[k] * sv[k];
}
const float rs = rsqrtf(block_sum(ss2, sh) * (1.f / 8192.f) + 1e-5f);
float* so = s_out + (size_t)t * 8192 + i0;
*(float4*)so = *(float4*)&sv[0]; *(float4*)(so + 4) = *(float4*)&sv[4];
__align__(16) __nv_bfloat162 hv[4];
#pragma unroll
for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[2 * k] * rs * gn[2 * k], sv[2 * k + 1] * rs * gn[2 * k + 1]);
*(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
}
__global__ void boundary2_kernel(const float* __restrict__ f, int nf, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta,
const float* __restrict__ gain_f, const float* __restrict__ gain_n,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float4* __restrict__ zp, int zn4) {
__shared__ float sh[32];
const int t = blockIdx.x;
const int i0 = threadIdx.x * 8;
float al[8], be[8], gf[8], gn[8], sv[8], fv[8];
*(float4*)&al[0] = __ldg((const float4*)(alpha + i0)); *(float4*)&al[4] = __ldg((const float4*)(alpha + i0 + 4));
*(float4*)&be[0] = __ldg((const float4*)(beta + i0)); *(float4*)&be[4] = __ldg((const float4*)(beta + i0 + 4));
*(float4*)&gf[0] = __ldg((const float4*)(gain_f + i0)); *(float4*)&gf[4] = __ldg((const float4*)(gain_f + i0 + 4));
*(float4*)&gn[0] = __ldg((const float4*)(gain_n + i0)); *(float4*)&gn[4] = __ldg((const float4*)(gain_n + i0 + 4));
const float* sr = s + (size_t)t * 8192 + i0;
*(float4*)&sv[0] = __ldcg((const float4*)sr); *(float4*)&sv[4] = __ldcg((const float4*)(sr + 4));
PDL_WAIT(); PDL_TRIGGER();
if (i0 < nf) {
const float* fr = f + (size_t)t * nf + i0;
*(float4*)&fv[0] = __ldcg((const float4*)fr); *(float4*)&fv[4] = __ldcg((const float4*)(fr + 4));
#pragma unroll
for (int k = 0; k < 8; k++) fv[k] *= gf[k];
} else {
#pragma unroll
for (int k = 0; k < 8; k++) fv[k] = 0.f;
}
float ss = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) ss += fv[k] * fv[k];
const float rf = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
float ss2 = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
sv[k] = al[k] * sv[k] + be[k] * (fv[k] * rf);
ss2 += sv[k] * sv[k];
}
const float rs = rsqrtf(block_sum(ss2, sh) * (1.f / 8192.f) + 1e-5f);
float* so = s_out + (size_t)t * 8192 + i0;
*(float4*)so = *(float4*)&sv[0]; *(float4*)(so + 4) = *(float4*)&sv[4];
__align__(16) __nv_bfloat162 hv[4];
#pragma unroll
for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[2 * k] * rs * gn[2 * k], sv[2 * k + 1] * rs * gn[2 * k + 1]);
*(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
constexpr int BND_CTAS = 64;
constexpr int BND_ELEMS = 8192 / BND_CTAS;
DEV uint32_t f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {
uint64_t d = 0;
d |= (uint64_t)((saddr >> 4) & 0x3FFF);
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}
DEV void wgmma_n8(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void wgmma_n96(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
}
return fn;
}
DEV void mbar_arrive_cta(uint32_t bar) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV uint64_t make_desc_k(uint32_t saddr) {
uint64_t d = 0;
d |= (uint64_t)((saddr >> 4) & 0x3FFF);
d |= (uint64_t)1 << 16;
d |= (uint64_t)(1024 >> 4) << 32;
d |= (uint64_t)1 << 62;
return d;
}
#define R4(i) "+f"(d[i]), "+f"(d[i+1]), "+f"(d[i+2]), "+f"(d[i+3])
template <int TN> struct WGS;
template <> struct WGS<8> {
static DEV void mma(float* d, uint64_t a, uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
: R4(0) : "l"(a), "l"(b));
}
};
template <> struct WGS<16> {
static DEV void mma(float* d, uint64_t a, uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
: R4(0), R4(4) : "l"(a), "l"(b));
}
};
template <> struct WGS<24> {
static DEV void mma(float* d, uint64_t a, uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
: R4(0), R4(4), R4(8) : "l"(a), "l"(b));
}
};
template <> struct WGS<32> {
static DEV void mma(float* d, uint64_t a, uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
: R4(0), R4(4), R4(8), R4(12) : "l"(a), "l"(b));
}
};
template <> struct WGS<64> {
static DEV void mma(float* d, uint64_t a, uint64_t b) {
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
: R4(0), R4(4), R4(8), R4(12), R4(16), R4(20), R4(24), R4(28) : "l"(a), "l"(b));
}
};
DEV void red_add4(float* p, float4 v) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
constexpr int FSTR = 132;
template <int TN> constexpr int fl_bytes() { return 32 + TN * FSTR * 4; }
constexpr int CT_GSTRIDE_W = 13312;
template <int TN> DEV void fl_stage(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane) {
uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
int* frb = (int*)(fl + 16);
float* fb = (float*)(fl + 32);
mbar_wait(smem_u32(fle), (nf & 1) ^ 1);
const int rowb = wg * 64 + wi * 16 + (lane >> 2);
#pragma unroll
for (int j = 0; j < TN / 8; j++) {
const int col = j * 8 + (lane & 3) * 2;
#pragma unroll
for (int h = 0; h < 2; h++) {
fb[col * FSTR + rowb + h * 8] = d[j * 4 + h * 2];
fb[(col + 1) * FSTR + rowb + h * 8] = d[j * 4 + h * 2 + 1];
}
}
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) { *frb = rb; mbar_arrive_cta(smem_u32(flf)); }
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
}
static int g_cdr = 0;
void cdr_set(int64_t v) { g_cdr = (int)v; }
DEV bool mbar_try1(uint32_t bar, uint32_t phase) {
uint32_t ok;
asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
return ok != 0;
}
template <int TN> DEV void fl_last(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane,
float* out0, float* out1, int T, int N0, int N1) {
uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
float* fb = (float*)(fl + 32);
mbar_wait(smem_u32(fle), (nf & 1) ^ 1);
const int rowb = wg * 64 + wi * 16 + (lane >> 2);
#pragma unroll
for (int j = 0; j < TN / 8; j++) {
const int col = j * 8 + (lane & 3) * 2;
#pragma unroll
for (int h = 0; h < 2; h++) {
fb[col * FSTR + rowb + h * 8] = d[j * 4 + h * 2];
fb[(col + 1) * FSTR + rowb + h * 8] = d[j * 4 + h * 2 + 1];
}
}
asm volatile("bar.sync 1, 256;" ::: "memory");
float* o; int ld, r0;
if (rb * 128 < N0) { o = out0; ld = N0; r0 = rb * 128; } else { o = out1; ld = N1; r0 = (rb * 128 - N0) % N1; }
for (int idx = tid * 4; idx < T * 128; idx += 256 * 4) {
const int col = idx >> 7, row = idx & 127;
red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);
}
}
template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,
unsigned long long cmask = ~0ull, int f0 = 0) {
uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
volatile int* frb = (volatile int*)(fl + 16);
const float* fb = (const float*)(fl + 32);
for (int f = 0; f < nseg; f++) {
mbar_wait(smem_u32(flf), (f + f0) & 1);
const int rb = *frb;
float* o; int ld, r0;
if (rb * 128 < N0) { o = out0; ld = N0; r0 = rb * 128; } else { o = out1; ld = N1; r0 = (rb * 128 - N0) % N1; }
for (int idx = lane * 4; idx < T * 128; idx += 128) {
const int col = idx >> 7, row = idx & 127;
if (!((cmask >> col) & 1ull)) continue;
red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);
}
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(fle));
}
}
template <int TN, int S, bool ZM = false, int ZMU = 4, bool ZP = false>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n,
const float* __restrict__ zr, const int* __restrict__ zids, const int* __restrict__ zls,
const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss, int cdr) {
extern __shared__ __align__(1024) unsigned char smem_raw[];
constexpr int ABYTES = 128 * 128;
constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = ABYTES + BBYTES;
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
uint64_t* full = (uint64_t*)(smem + S * STG);
uint64_t* empty = full + S;
uint64_t* wfull = empty + S;
unsigned char* fl = (unsigned char*)(wfull + S);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int zk_ = ZM ? ((prew >> 24) & 0xff) : (((prew >> 22) & 1) ? 4 : 0);
const int u0 = zk_ ? min(U, (int)blockIdx.x * zk_) : (int)((long)U * blockIdx.x / gridDim.x);
const int u1 = zk_ ? min(U, ((int)blockIdx.x + 1) * zk_) : (int)((long)U * (blockIdx.x + 1) / gridDim.x);
const int nu = u1 - u0;
const int pcap = (prew >> 8) & 0x7f;
const int pdec = (prew >> 15) & 1;
const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
constexpr bool zm = ZM;
__shared__ int s_unp[2];
if (tid == 0) {
s_unp[0] = 0; s_unp[1] = 0;
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), zm ? 2 : 1); mbar_init(smem_u32(&empty[i]), 2); mbar_init(smem_u32(&wfull[i]), 1); }
mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (warp == 8) {
if (zm && lane == 0) {
for (int i = 0; i < nu; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
}
if constexpr (zm && ZP) {
PDL_WAIT();
if (lane == 0) PDL_TRIGGER();
return;
}
if constexpr (zm) {
constexpr int MU = ZMU;
const int c = lane >> 2, q = lane & 3;
float* pws = reinterpret_cast<float*>(fl + fl_bytes<TN>());
if (c == 0) {
#pragma unroll
for (int i = 0; i < MU; i++) {
if (i < nu) {
const int kc = (u0 + i) % KC;
const float4* wp4 = reinterpret_cast<const float4*>(zpw + kc * 64 + q * 16);
float4* dst = reinterpret_cast<float4*>(pws + i * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) dst[jj] = __ldg(wp4 + jj);
}
}
}
const float gsl = __ldg(zgs2 + lane);
const int ls = *zls;
#pragma unroll
for (int i = 0; i < MU; i++) {
const int kc = (u0 + (i < nu ? i : 0)) % KC;
const float* zp1 = zr + (size_t)c * 4096 + kc * 64 + q * 16;
unsigned dmy0, dmy1;
asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(dmy0) : "l"(zp1) : "memory");
asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(dmy1) : "l"(zp1 + 8) : "memory");
}
PDL_WAIT();
if (lane == 0) PDL_TRIGGER();
const int idc = c < T ? __ldcg(zids + c) : -1;
float4 zv[MU][4];
#pragma unroll
for (int i = 0; i < MU; i++) {
const int kc = (u0 + (i < nu ? i : 0)) % KC;
const float4* zp4 = reinterpret_cast<const float4*>(zr + (size_t)c * 4096 + kc * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) zv[i][jj] = __ldcg(zp4 + jj);
}
const int e = idc - ls;
const bool loc = c < T && e >= 0 && e < 32;
const float gg = __shfl_sync(0xffffffffu, gsl, loc ? e : 0);
const float g = loc ? gg : 0.f;
#pragma unroll
for (int i = 0; i < MU; i++) {
if (i >= nu) break;
const int u = u0 + i, rb = u / KC;
unsigned char* bt = smem + i * STG + ABYTES;
float v[16];
if (i == 0) __syncwarp();
const float4* pw4 = reinterpret_cast<const float4*>(pws + i * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
const float4 w = pw4[jj];
v[4 * jj] = zv[i][jj].x * g * w.x; v[4 * jj + 1] = zv[i][jj].y * g * w.y;
v[4 * jj + 2] = zv[i][jj].z * g * w.z; v[4 * jj + 3] = zv[i][jj].w * g * w.w;
}
if (rb == 0) {
float ss = 0.f;
#pragma unroll
for (int jj = 0; jj < 16; jj++) ss += v[jj] * v[jj];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if (q == 0 && loc) atomicAdd(zss + c, ss);
}
uint32_t h[8];
#pragma unroll
for (int jj = 0; jj < 8; jj++) {
__nv_bfloat162 b2 = __floats2bfloat162_rn(v[2 * jj], v[2 * jj + 1]);
h[jj] = *reinterpret_cast<uint32_t*>(&b2);
}
*reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q) ^ (c & 7)) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
*reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q + 1) ^ (c & 7)) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&full[i]));
}
return;
}
if (lane == 0) {
const int npre = npre_;
if ((prew >> 16) & 0x3f) __nanosleep(((prew >> 16) & 0x3f) * 1000);
const int nw0 = nw0_;
for (int i = 0; i < (pdec ? 0 : nw0); i++) {
if (pcap) {
if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
} else {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
}
PDL_WAIT();
PDL_TRIGGER();
if (pdec && (cdr & 2)) *(volatile int*)&s_unp[1] = 1;
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {
for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + TN * 128);
for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
for (int i = nw0; i < npre; i++) bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, smem_u32(&full[i]));
} else {
for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}
}
if (pdec && (cdr & 2)) for (;;) {
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0) break;
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
}
for (int i = npre; i < nu; i++) {
const int slot = i % S;
mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
const int u = u0 + i, kc = u % KC;
const uint32_t fb = smem_u32(&full[slot]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);
tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);
}
}
return;
}
if (warp == 9) {
if (pdec && lane == 0) {
for (;;) {
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0_) break;
if (i >= pcap) { const uint32_t pb = smem_u32(&wfull[i - pcap]); while (!mbar_try1(pb, 0) && !*(volatile int*)&s_unp[1]) {} }
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
}
}
__syncwarp();
PDL_WAIT();
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
unsigned long long cm = ~0ull;
if constexpr (zm) {
const int ls = *zls;
unsigned long long m0 = 0ull;
for (int c = lane; c < T; c += 32) {
const int e = __ldg(zids + c) - ls;
if (e >= 0 && e < 32) m0 |= 1ull << c;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) m0 |= __shfl_xor_sync(0xffffffffu, m0, o);
cm = m0;
}
if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
return;
}
float4 zpw4_[4];
float zgs_ = 0.f;
int zls_ = 0;
if constexpr (ZM && ZP) {
if (warp < nu) {
const int q = lane & 3, kc = (u0 + warp) % KC;
const float4* wp4 = reinterpret_cast<const float4*>(zpw + kc * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) zpw4_[jj] = __ldg(wp4 + jj);
zgs_ = __ldg(zgs2 + lane);
zls_ = *zls;
}
}
PDL_WAIT();
if constexpr (ZM && ZP) {
if (warp < nu) {
const int i = warp, c = lane >> 2, q = lane & 3;
const int u = u0 + i, kc = u % KC, rb = u / KC;
const int idc = c < T ? __ldcg(zids + c) : -1;
const float4* zp4 = reinterpret_cast<const float4*>(zr + (size_t)c * 4096 + kc * 64 + q * 16);
float4 zv4[4];
#pragma unroll
for (int jj = 0; jj < 4; jj++) zv4[jj] = __ldcg(zp4 + jj);
const int e = idc - zls_;
const bool loc = c < T && e >= 0 && e < 32;
const float gg = __shfl_sync(0xffffffffu, zgs_, loc ? e : 0);
const float g = loc ? gg : 0.f;
float v[16];
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
const float4 w = zpw4_[jj];
v[4 * jj] = zv4[jj].x * g * w.x; v[4 * jj + 1] = zv4[jj].y * g * w.y;
v[4 * jj + 2] = zv4[jj].z * g * w.z; v[4 * jj + 3] = zv4[jj].w * g * w.w;
}
if (rb == 0) {
float ss = 0.f;
#pragma unroll
for (int jj = 0; jj < 16; jj++) ss += v[jj] * v[jj];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
if (q == 0 && loc) atomicAdd(zss + c, ss);
}
uint32_t h[8];
#pragma unroll
for (int jj = 0; jj < 8; jj++) {
__nv_bfloat162 b2 = __floats2bfloat162_rn(v[2 * jj], v[2 * jj + 1]);
h[jj] = *reinterpret_cast<uint32_t*>(&b2);
}
unsigned char* bt = smem + i * STG + ABYTES;
*reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q) ^ (c & 7)) << 4)) = make_uint4(h[0], h[1], h[2], h[3]);
*reinterpret_cast<uint4*>(bt + c * 128 + (((2 * q + 1) ^ (c & 7)) << 4)) = make_uint4(h[4], h[5], h[6], h[7]);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&full[i]));
}
}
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
template <int TN, int S, bool ZM = false, int ZMU = 4, bool ZP = false>
static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
int wm_G = 0, int wm_skip = 0, int wm_n = 0, const float* zr = nullptr, const int* zids = nullptr,
const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr) {
constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0);
auto k = wgemm_kernel<TN, S, ZM, ZMU, ZP>;
cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss, (ZM ? 0 : g_cdr));
}
void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb) {
const int T = (int)ids.size(0) * 8, K = 4096;
TORCH_CHECK(T == 8 && Y.size(0) >= T && Y.size(1) == N && ss.numel() >= T, "wgemmz: one token (8 route columns)");
const int zk = (int)((prew >> 24) & 0x0f);
const bool zpar = (prew >> 28) & 1;
TORCH_CHECK(zk == 0 ? (long)(N / 128) * (K / 64) <= 132L * 4 : (zk <= 8 && (long)(N / 128) * (K / 64) <= 132L * zk), "wgemmz: units per CTA");
CUtensorMap xm;
make_map_rows(&xm, z.data_ptr(), 64, 8192, 8);
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* yo = Y.data_ptr<float>();
const float* zr = z.data_ptr<float>(); const int* zi = ids.data_ptr<int>(); const int* zl = ls.data_ptr<int>();
const float* zg = gs2.data_ptr<float>(); const float* zw = pw.data_ptr<float>(); float* zs = ss.data_ptr<float>();
const int pr = (int)(prew & 0xff) | (zk << 24);
float4* zbp = zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr;
const int zbn = zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0;
if (zk > 4) wgemm_launch<8, 8, true, 8>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else if (zpar) wgemm_launch<8, 6, true, 4, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zbp, zbn, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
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
constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 16, CT_SLOT = 13312, CT_GSTRIDE = 13312;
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
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV void ct_decode_s(uint32_t tile, int w, int lane, uint32_t (&A)[4][4]) {
const uint4 c0 = lds128(tile + (w * 3 + 0) * 512 + lane * 16);
const uint4 c1 = lds128(tile + (w * 3 + 1) * 512 + lane * 16);
const uint4 cw = lds128(tile + (w * 3 + 2) * 512 + lane * 16);
const uint32_t b4 = lds32(tile + CT_DATA) * 0x01010101u;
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
void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap) { TORCH_CHECK(false, "ofk: non-ring variant stripped"); }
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
uint64_t* full2 = full + R;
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
const int TN = T <= 16 ? 16 : 32;
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, TN, 16);
float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
const int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
float* o = out.data_ptr<float>();
const int rr = (int)((pcap >> 16) & 0xff);
if (TN == 16) {
ofkr_launch<16, 2, 14>(xm3, wp, o, T, N, zp, zn4, pc);
} else {
ofkr_launch<32, 2, 10>(xm3, wp, o, T, N, zp, zn4, pc);
}
}
template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>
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
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), (MS || XM) ? 8 : 2); mbar_init(smem_u32(&wfull[i]), 1); }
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
if constexpr (XU && XM != 2) {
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
static_assert(!XM || (XU && TN == 8 && !MS), "XM: TN 8 with the resident x range");
float dk[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) { dk[s][0] = 0.f; dk[s][1] = 0.f; dk[s][2] = 0.f; dk[s][3] = 0.f; }
const uint32_t xm_a = (uint32_t)((lane & 7) * 128 + (((lane >> 3) ^ (lane & 7)) << 4)), xm_b = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) + 4) ^ (lane & 7)) << 4));
auto xm_sum = [&]() {
#pragma unroll
for (int j = 0; j < 4; j++) { d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]); dk[0][j] = 0.f; dk[1][j] = 0.f; dk[2][j] = 0.f; dk[3][j] = 0.f; }
};
auto flush = [&](int rb) { if constexpr (XM) xm_sum(); fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];
auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
const int slot = ii % S;
if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);
mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
const unsigned char* tp = smem + slot * STG;
if constexpr (XM) ct_decode_s(smem_u32(tp), warp, lane, A); else ct_decode(tp, warp, lane, A);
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
} else if constexpr (XM) {
uint32_t q[8];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(b0 + xm_a));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(q[4]), "=r"(q[5]), "=r"(q[6]), "=r"(q[7]) : "r"(b0 + xm_b));
#pragma unroll
for (int k = 0; k < 4; k++) mma16816(dk[k], make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]), q[2 * k], q[2 * k + 1]);
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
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
if constexpr (XM) {
} else if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
if ((cdr & 1) && !rsig && u >= ub && ub == last_end) { if constexpr (XM) xm_sum(); fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1); }
else flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);
}
template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>
static void wgemmc_launch(const CUtensorMap& xm, const CUtensorMap& xm3, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int BB = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + (XU ? 0 : BB);
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (XU ? 48 * BB + 16 : 0);
auto k = wgemmc_kernel<TN, S, MS, XU, XM>;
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
if (xu_ && ((prew >> 29) & 1)) wgemmc_launch<8, 8, false, true, 1>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 8) wgemmc_launch<8, 10>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 16 && ((prew >> 20) & 1)) wgemmc_launch<16, 10, true>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 24 && ((prew >> 20) & 1)) wgemmc_launch<24, 10, true>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 32 && ((prew >> 20) & 1)) wgemmc_launch<32, 10, true>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 16 && ssel == 1) wgemmc_launch<16, 12>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 16 && ssel == 2) wgemmc_launch<16, 6>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 16) wgemmc_launch<16, 10>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 24 && ssel == 1) wgemmc_launch<24, 8>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 24) wgemmc_launch<24, 10>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 32 && ssel == 1) wgemmc_launch<32, 8>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (TN == 32 && ssel == 2) wgemmc_launch<32, 6>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else wgemmc_launch<32, 10>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
}
void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,
torch::Tensor s_out, torch::Tensor h_out) {
int T = a.size(0);
launch_pdl(boundary1_kernel, dim3(T), dim3(1024), 0, at::cuda::getCurrentCUDAStream(),
a.data_ptr<float>(), s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(), gain.data_ptr<float>(),
s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr());
}
void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb) {
int T = s.size(0);
launch_pdl(boundary2_kernel, dim3(T), dim3(1024), 0, at::cuda::getCurrentCUDAStream(),
f.data_ptr<float>(), (int)f.size(1), s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
gain_f.data_ptr<float>(), gain_n.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(),
(float4*)zb.data_ptr(), (int)(zb.numel() / 4));
}
DEV uint32_t cl_mapa(uint32_t saddr, int rank) {
uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(saddr), "r"(rank)); return r;
}
DEV void cl_st(uint32_t addr, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory"); }
DEV int cl_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV void ld8(float* d, const float* p) { *(float4*)&d[0] = __ldg((const float4*)p); *(float4*)&d[4] = __ldg((const float4*)(p + 4)); }
DEV void ld8cg(float* d, const float* p) { *(float4*)&d[0] = __ldcg((const float4*)p); *(float4*)&d[4] = __ldcg((const float4*)(p + 4)); }
template <int TPC, bool BF = false, bool ZM = false>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(
float* b, int nb, const float* __restrict__ gb, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
float4* __restrict__ zp, int zn4, int disc, float* __restrict__ zY, float* __restrict__ zss,
const float* __restrict__ zwts, const int* __restrict__ zids, const int* __restrict__ zls,
float* __restrict__ zr) {
__shared__ __align__(16) float red[4][TPC * 4];
__shared__ float wred[8][TPC * 4];
__shared__ __align__(8) uint64_t rbar;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
if (disc & 16) PDL_TRIGGER();
const int rank = cl_rank();
if (tid == 0) {
mbar_init(smem_u32(&rbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cl_arrive_relaxed();
const int t0 = blockIdx.y * TPC;
const int e = rank * 2048 + tid * 8;
float al[8], be[8], gn[8], gv[8], sv[TPC][8], bv[TPC][8];
ld8(al, alpha + e); ld8(be, beta + e); ld8(gn, gnext + e);
if (gb) ld8(gv, gb + e);
else {
#pragma unroll
for (int k = 0; k < 8; k++) gv[k] = 1.f;
}
#pragma unroll
for (int j = 0; j < TPC; j++) {
if (t0 + j < T) ld8cg(sv[j], s + (size_t)(t0 + j) * 8192 + e);
else {
#pragma unroll
for (int k = 0; k < 8; k++) sv[j][k] = 0.f;
}
}
int idv[8]; float wv[8];
if constexpr (ZM) {
#pragma unroll
for (int sl = 0; sl < 8; sl++) { idv[sl] = __ldcg(zids + t0 * 8 + sl); wv[sl] = __ldcg(zwts + t0 * 8 + sl); }
}
PDL_WAIT(); if (!(disc & 16)) PDL_TRIGGER();
const bool hb = e < nb;
if constexpr (ZM) {
const int ls = *zls, t = t0;
float sv[8], y[8][8];
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
const int ex = idv[sl] - ls;
const bool lo = ex >= 0 && ex < 32;
sv[sl] = lo ? __ldcg(zss + t * 8 + sl) : 0.f;
if (hb && lo) ld8cg(y[sl], zY + (size_t)(t * 8 + sl) * nb + e);
else {
#pragma unroll
for (int k = 0; k < 8; k++) y[sl][k] = 0.f;
}
}
#pragma unroll
for (int k = 0; k < 8; k++) bv[0][k] = 0.f;
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
const int ex = idv[sl] - ls;
if (ex < 0 || ex >= 32) continue;
const float cf = wv[sl] * rsqrtf(sv[sl] * (1.f / 4096.f) + 1e-8f);
#pragma unroll
for (int k = 0; k < 8; k++) bv[0][k] += cf * y[sl][k];
if (hb) {
float4* yp = reinterpret_cast<float4*>(zY + (size_t)(t * 8 + sl) * nb + e);
yp[0] = make_float4(0.f, 0.f, 0.f, 0.f); yp[1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
if (e < 4096) {
float4* zp4 = reinterpret_cast<float4*>(zr + (size_t)(t * 8 + sl) * 4096 + e);
zp4[0] = make_float4(0.f, 0.f, 0.f, 0.f); zp4[1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
#pragma unroll
for (int k = 0; k < 8; k++) bv[0][k] *= gv[k];
} else {
#pragma unroll
for (int j = 0; j < TPC; j++) {
if (t0 + j < T && hb) {
if constexpr (BF) {
const uint4 u = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(b) + (size_t)(t0 + j) * nb + e));
const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
for (int k = 0; k < 4; k++) { const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[k])); bv[j][2 * k] = f2.x; bv[j][2 * k + 1] = f2.y; }
} else {
ld8cg(bv[j], b + (size_t)(t0 + j) * nb + e);
}
#pragma unroll
for (int k = 0; k < 8; k++) bv[j][k] *= gv[k];
} else {
#pragma unroll
for (int k = 0; k < 8; k++) bv[j][k] = 0.f;
}
}
}
float m[TPC * 4];
#pragma unroll
for (int j = 0; j < TPC; j++) {
float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
const float as = al[k] * sv[j][k], bb = be[k] * bv[j][k];
m0 += bv[j][k] * bv[j][k]; m1 += as * as; m2 += as * bb; m3 += bb * bb;
}
m[4 * j] = m0; m[4 * j + 1] = m1; m[4 * j + 2] = m2; m[4 * j + 3] = m3;
}
#pragma unroll
for (int i = 0; i < TPC * 4; i++) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) m[i] += __shfl_xor_sync(0xffffffffu, m[i], o);
}
if (lane == 0) {
#pragma unroll
for (int i = 0; i < TPC * 4; i++) wred[warp][i] = m[i];
}
__syncthreads();
if (BF) {
} else if ((disc & 15) == 1 && hb && (tid & 3) == 0) {
#pragma unroll
for (int j = 0; j < TPC; j++)
if (t0 + j < T) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (size_t)(t0 + j) * nb + e) : "memory");
} else if ((disc & 15) == 2 && hb) {
#pragma unroll
for (int j = 0; j < TPC; j++)
if (t0 + j < T) {
float4* bp = reinterpret_cast<float4*>(b + (size_t)(t0 + j) * nb + e);
bp[0] = make_float4(0.f, 0.f, 0.f, 0.f); bp[1] = make_float4(0.f, 0.f, 0.f, 0.f);
}
}
if (tid == 0) mbar_expect_tx(smem_u32(&rbar), 4 * TPC * 4 * 4);
cl_wait();
if (tid < TPC * 4) {
float v = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) v += wred[w][tid];
const uint32_t loc = smem_u32(&red[rank][tid]), lbar = smem_u32(&rbar);
#pragma unroll
for (int r = 0; r < 4; r++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
:: "r"(cl_mapa(loc, r)), "r"(__float_as_uint(v)), "r"(cl_mapa(lbar, r)) : "memory");
}
mbar_wait(smem_u32(&rbar), 0);
if (ZM && rank == 0 && tid < 8 * TPC && t0 + tid / 8 < T) zss[(t0 + tid / 8) * 8 + tid % 8] = 0.f;
#pragma unroll
for (int j = 0; j < TPC; j++) {
if (t0 + j >= T) break;
float M[4];
#pragma unroll
for (int k = 0; k < 4; k++) M[k] = (red[0][4 * j + k] + red[1][4 * j + k]) + (red[2][4 * j + k] + red[3][4 * j + k]);
const float rb = rsqrtf(M[0] * (1.f / 8192.f) + eps_b);
const float rs = rsqrtf((M[1] + 2.f * rb * M[2] + rb * rb * M[3]) * (1.f / 8192.f) + eps_s);
float o[8];
#pragma unroll
for (int k = 0; k < 8; k++) o[k] = al[k] * sv[j][k] + be[k] * bv[j][k] * rb;
float* so = s_out + (size_t)(t0 + j) * 8192 + e;
*(float4*)so = *(float4*)&o[0]; *(float4*)(so + 4) = *(float4*)&o[4];
__align__(16) __nv_bfloat162 hv[4];
#pragma unroll
for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(o[2 * k] * rs * gn[2 * k], o[2 * k + 1] * rs * gn[2 * k + 1]);
*(uint4*)(h_out + (size_t)(t0 + j) * 8192 + e) = *(uint4*)hv;
}
for (int i = (blockIdx.y * 4 + rank) * 256 + tid; i < zn4; i += gridDim.x * gridDim.y * 256) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
template <bool BF>
__device__ __forceinline__ float4 ldb(const float* br, int i) {
if constexpr (BF) {
const uint2 u = *(const uint2*)((const __nv_bfloat16*)br + i);
const float2 lo = __bfloat1622float2(*(const __nv_bfloat162*)&u.x), hi = __bfloat1622float2(*(const __nv_bfloat162*)&u.y);
return make_float4(lo.x, lo.y, hi.x, hi.y);
} else {
return *(const float4*)(br + i);
}
}
template <int TPC, bool BF>
__global__ void __launch_bounds__(512, TPC == 1 ? 2 : 1) bnd5_kernel(
const void* __restrict__ b_, int nb, const float* __restrict__ gb, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
float4* __restrict__ zp, int zn4, int disc) {
extern __shared__ __align__(128) float rows[];
__shared__ __align__(8) uint64_t bars[2 * TPC];
constexpr int EB = BF ? 2 : 4;
const char* b = (const char*)b_;
__shared__ float wred[16][TPC * 4];
__shared__ float tot[TPC * 4];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int e = tid * 4;
if (tid == 0) {
#pragma unroll
for (int i = 0; i < 2 * TPC; i++) mbar_init(smem_u32(&bars[i]), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
for (int j = 0; j < TPC; j++) {
const int t = blockIdx.x + j * gridDim.x;
if (t < T) {
const uint32_t bb = smem_u32(&bars[2 * j]);
mbar_expect_tx(bb, 32768);
bulk_g2s(smem_u32(rows + (size_t)j * 16384), s + (size_t)t * 8192, 32768, bb);
}
}
}
PDL_WAIT(); PDL_TRIGGER();
if (tid == 0) {
#pragma unroll
for (int j = 0; j < TPC; j++) {
const int t = blockIdx.x + j * gridDim.x;
if (t < T) {
const uint32_t bb = smem_u32(&bars[2 * j + 1]);
mbar_expect_tx(bb, (uint32_t)nb * EB);
bulk_g2s(smem_u32(rows + (size_t)j * 16384 + 8192), b + (size_t)t * nb * EB, (uint32_t)nb * EB, bb);
}
}
}
__syncthreads();
float m[TPC * 4];
#pragma unroll
for (int j = 0; j < TPC; j++) {
const int t = blockIdx.x + j * gridDim.x;
float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
if (t < T) {
mbar_wait(smem_u32(&bars[2 * j]), 0);
mbar_wait(smem_u32(&bars[2 * j + 1]), 0);
const float* sr = rows + (size_t)j * 16384 + e;
const float* br = rows + (size_t)j * 16384 + 8192;
#pragma unroll
for (int q = 0; q < 4; q++) {
const float4 al = __ldg((const float4*)(alpha + e + 2048 * q)), be = __ldg((const float4*)(beta + e + 2048 * q));
const float4 sv = *(const float4*)(sr + 2048 * q);
float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
if (gb) {
const float4 g = __ldg((const float4*)(gb + e + 2048 * q));
bv.x *= g.x; bv.y *= g.y; bv.z *= g.z; bv.w *= g.w;
}
const float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};
const float bq[4] = {bv.x, bv.y, bv.z, bv.w};
const float bb[4] = {be.x * bv.x, be.y * bv.y, be.z * bv.z, be.w * bv.w};
#pragma unroll
for (int k = 0; k < 4; k++) { m0 += bq[k] * bq[k]; m1 += as[k] * as[k]; m2 += as[k] * bb[k]; m3 += bb[k] * bb[k]; }
}
}
m[4 * j] = m0; m[4 * j + 1] = m1; m[4 * j + 2] = m2; m[4 * j + 3] = m3;
}
#pragma unroll
for (int i = 0; i < TPC * 4; i++) m[i] = warp_sum(m[i]);
if (lane == 0) {
#pragma unroll
for (int i = 0; i < TPC * 4; i++) wred[warp][i] = m[i];
}
__syncthreads();
if (disc == 1 && (tid & (BF ? 15 : 7)) == 0) {
#pragma unroll
for (int j = 0; j < TPC; j++) {
const int t = blockIdx.x + j * gridDim.x;
if (t < T) {
#pragma unroll
for (int q = 0; q < 4; q++)
if (e + 2048 * q < nb) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + ((size_t)t * nb + e + 2048 * q) * EB) : "memory");
}
}
}
if (warp == 0) {
#pragma unroll
for (int i = 0; i < TPC * 4; i++) {
const float v = warp_sum(lane < 16 ? wred[lane][i] : 0.f);
if (lane == 0) tot[i] = v;
}
}
__syncthreads();
#pragma unroll
for (int j = 0; j < TPC; j++) {
const int t = blockIdx.x + j * gridDim.x;
if (t >= T) break;
const float rb = rsqrtf(tot[4 * j] * (1.f / 8192.f) + eps_b);
const float rs = rsqrtf((tot[4 * j + 1] + 2.f * rb * tot[4 * j + 2] + rb * rb * tot[4 * j + 3]) * (1.f / 8192.f) + eps_s);
const float* sr = rows + (size_t)j * 16384 + e;
const float* br = rows + (size_t)j * 16384 + 8192;
float* so = s_out + (size_t)t * 8192 + e;
__nv_bfloat16* ho = h_out + (size_t)t * 8192 + e;
#pragma unroll
for (int q = 0; q < 4; q++) {
const float4 al = __ldg((const float4*)(alpha + e + 2048 * q)), be = __ldg((const float4*)(beta + e + 2048 * q));
const float4 gn = __ldg((const float4*)(gnext + e + 2048 * q));
const float4 sv = *(const float4*)(sr + 2048 * q);
float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
if (gb) {
const float4 g = __ldg((const float4*)(gb + e + 2048 * q));
bv.x *= g.x; bv.y *= g.y; bv.z *= g.z; bv.w *= g.w;
}
float4 o;
o.x = al.x * sv.x + be.x * bv.x * rb; o.y = al.y * sv.y + be.y * bv.y * rb;
o.z = al.z * sv.z + be.z * bv.z * rb; o.w = al.w * sv.w + be.w * bv.w * rb;
*(float4*)(so + 2048 * q) = o;
__align__(8) __nv_bfloat162 hv[2];
hv[0] = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
hv[1] = __floats2bfloat162_rn(o.z * rs * gn.z, o.w * rs * gn.w);
*(uint2*)(ho + 2048 * q) = *(uint2*)hv;
}
}
for (int i = blockIdx.x * 512 + tid; i < zn4; i += gridDim.x * 512) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
void bnd5(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {
const int T = s.size(0);
const int tpc = (disc & 2) ? 1 : (T + 131) / 132;
disc &= 1;
TORCH_CHECK(tpc <= 4, "bnd5: T <= 528");
const int G = (T + tpc - 1) / tpc;
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
__nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
float4* zp = (float4*)zb.data_ptr();
const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
const size_t sm = (size_t)tpc * 65536;
const bool bfb = b.scalar_type() == at::kBFloat16;
#define BND5_LAUNCH(P) { auto k = bfb ? bnd5_kernel<P, true> : bnd5_kernel<P, false>; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
launch_pdl(k, dim3(G), dim3(512), sm, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc); }
if (tpc == 1) BND5_LAUNCH(1)
else if (tpc == 2) BND5_LAUNCH(2)
else if (tpc == 3) BND5_LAUNCH(3)
else BND5_LAUNCH(4)
#undef BND5_LAUNCH
}
template <int NT, int RPC, bool BF, int MODE>
__global__ void __launch_bounds__(NT, NT == 512 ? 2 : 1) bnd7_kernel(
const void* __restrict__ b_, int nb, const float* __restrict__ gb, const float* __restrict__ s,
const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ gnext,
float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
float4* __restrict__ zp, int zn4, const float* __restrict__ s0, const float* __restrict__ a1,
const float* __restrict__ al1, const float* __restrict__ be1) {
constexpr int NC = 8192 / (NT * 4);
constexpr int EB = BF ? 2 : 4;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int t0 = blockIdx.x * RPC;
__shared__ float wred[NT / 32][4 * RPC];
__shared__ float tot[4 * RPC];
float4 sv[RPC][NC], bv[RPC][NC];
#pragma unroll
for (int r = 0; r < RPC; r++) {
const int t = min(t0 + r, T - 1);
if constexpr (MODE == 2) {
const float rb1 = __ldg(s + t);
#pragma unroll
for (int q = 0; q < NC; q++) {
const int e = (tid + q * NT) * 4;
float4 x = __ldg((const float4*)(s0 + (size_t)t * 8192) + tid + q * NT);
float4 y = ldb<true>(a1 + (size_t)t * 4096, e);
const float4 al = __ldg((const float4*)(al1 + e)), be = __ldg((const float4*)(be1 + e));
x.x *= al.x; x.y *= al.y; x.z *= al.z; x.w *= al.w;
y.x *= be.x; y.y *= be.y; y.z *= be.z; y.w *= be.w;
sv[r][q] = make_float4(__fmaf_rn(y.x, rb1, x.x), __fmaf_rn(y.y, rb1, x.y), __fmaf_rn(y.z, rb1, x.z), __fmaf_rn(y.w, rb1, x.w));
}
} else {
#pragma unroll
for (int q = 0; q < NC; q++) sv[r][q] = __ldg((const float4*)(s + (size_t)t * 8192) + tid + q * NT);
}
}
PDL_WAIT(); PDL_TRIGGER();
#pragma unroll
for (int r = 0; r < RPC; r++) {
const int t = min(t0 + r, T - 1);
const float* brow = (const float*)((const char*)b_ + (size_t)t * nb * EB);
#pragma unroll
for (int q = 0; q < NC; q++) {
const int e = (tid + q * NT) * 4;
bv[r][q] = e < nb ? ldb<BF>(brow, e) : make_float4(0.f, 0.f, 0.f, 0.f);
}
}
float m[4 * RPC];
#pragma unroll
for (int i = 0; i < 4 * RPC; i++) m[i] = 0.f;
#pragma unroll
for (int q = 0; q < NC; q++) {
const int e = (tid + q * NT) * 4;
float4 g = make_float4(1.f, 1.f, 1.f, 1.f);
if (gb) g = __ldg((const float4*)(gb + e));
const float4 al = __ldg((const float4*)(alpha + e)), be = __ldg((const float4*)(beta + e));
#pragma unroll
for (int r = 0; r < RPC; r++) {
float4& x = sv[r][q];
float4& y = bv[r][q];
y.x *= g.x; y.y *= g.y; y.z *= g.z; y.w *= g.w;
m[4 * r] += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
x.x *= al.x; x.y *= al.y; x.z *= al.z; x.w *= al.w;
y.x *= be.x; y.y *= be.y; y.z *= be.z; y.w *= be.w;
m[4 * r + 1] += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
m[4 * r + 2] += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
m[4 * r + 3] += y.x * y.x + y.y * y.y + y.z * y.z + y.w * y.w;
}
}
#pragma unroll
for (int i = 0; i < 4 * RPC; i++) m[i] = warp_sum(m[i]);
if (lane == 0) {
#pragma unroll
for (int i = 0; i < 4 * RPC; i++) wred[warp][i] = m[i];
}
__syncthreads();
if (warp == 0) {
#pragma unroll
for (int i = 0; i < 4 * RPC; i++) {
const float v = warp_sum(lane < NT / 32 ? wred[lane][i] : 0.f);
if (lane == 0) tot[i] = v;
}
}
__syncthreads();
float rb[RPC], rs[RPC];
#pragma unroll
for (int r = 0; r < RPC; r++) {
rb[r] = rsqrtf(tot[4 * r] * (1.f / 8192.f) + eps_b);
rs[r] = rsqrtf((tot[4 * r + 1] + 2.f * rb[r] * tot[4 * r + 2] + rb[r] * rb[r] * tot[4 * r + 3]) * (1.f / 8192.f) + eps_s);
}
#pragma unroll
for (int q = 0; q < NC; q++) {
const int e = (tid + q * NT) * 4;
const float4 gn = __ldg((const float4*)(gnext + e));
#pragma unroll
for (int r = 0; r < RPC; r++) {
const int t = t0 + r;
if (RPC > 1 && t >= T) break;
float4 o;
if constexpr (MODE == 1) {
o = make_float4(__fmaf_rn(bv[r][q].x, rb[r], sv[r][q].x), __fmaf_rn(bv[r][q].y, rb[r], sv[r][q].y),
__fmaf_rn(bv[r][q].z, rb[r], sv[r][q].z), __fmaf_rn(bv[r][q].w, rb[r], sv[r][q].w));
if (tid == 0 && q == 0) s_out[t] = rb[r];
} else {
o.x = sv[r][q].x + bv[r][q].x * rb[r]; o.y = sv[r][q].y + bv[r][q].y * rb[r];
o.z = sv[r][q].z + bv[r][q].z * rb[r]; o.w = sv[r][q].w + bv[r][q].w * rb[r];
*(float4*)(s_out + (size_t)t * 8192 + e) = o;
}
__align__(8) __nv_bfloat162 hv[2];
hv[0] = __floats2bfloat162_rn(o.x * rs[r] * gn.x, o.y * rs[r] * gn.y);
hv[1] = __floats2bfloat162_rn(o.z * rs[r] * gn.z, o.w * rs[r] * gn.w);
*(uint2*)(h_out + (size_t)t * 8192 + e) = *(uint2*)hv;
}
}
for (int i = blockIdx.x * NT + tid; i < zn4; i += gridDim.x * NT) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
void bnd7(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t nt,
int64_t mode, torch::Tensor s0, torch::Tensor a1, torch::Tensor al1, torch::Tensor be1) {
const int T = h_out.size(0);
TORCH_CHECK(mode != 2 || a1.scalar_type() == at::kBFloat16, "bnd7 S1R: bf16 attention branch");
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
__nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
float4* zp = (float4*)zb.data_ptr();
const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
const bool bfb = b.scalar_type() == at::kBFloat16;
TORCH_CHECK(nb % 4 == 0 && nb <= 8192, "bnd7: branch width");
const int rpc = nt >= 2048 ? 2 : 1;
#define BND7_LAUNCH(N, R) { auto k = mode == 1 ? (bfb ? bnd7_kernel<N, R, true, 1> : bnd7_kernel<N, R, false, 1>) : mode == 2 ? (bfb ? bnd7_kernel<N, R, true, 2> : bnd7_kernel<N, R, false, 2>) : (bfb ? bnd7_kernel<N, R, true, 0> : bnd7_kernel<N, R, false, 0>); \
launch_pdl(k, dim3((T + R - 1) / R), dim3(N), 0, st, (const void*)b.data_ptr(), nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(), \
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, \
mode == 2 ? s0.data_ptr<float>() : (const float*)nullptr, mode == 2 ? (const float*)a1.data_ptr() : (const float*)nullptr, \
mode == 2 ? al1.data_ptr<float>() : (const float*)nullptr, mode == 2 ? be1.data_ptr<float>() : (const float*)nullptr); }
if (rpc == 2) BND7_LAUNCH(1024, 2)
else if (nt == 1024) BND7_LAUNCH(1024, 1)
else BND7_LAUNCH(512, 1)
#undef BND7_LAUNCH
}
void bnd4z(torch::Tensor Y, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, torch::Tensor ss, torch::Tensor wts,
torch::Tensor ids, torch::Tensor ls, torch::Tensor z) {
const int T = s.size(0);
TORCH_CHECK(T == 1 && Y.size(0) >= 8, "bnd4z: T = 1");
const dim3 grid(4, T);
cudaStream_t st = at::cuda::getCurrentCUDAStream();
float4* zp = (float4*)zb.data_ptr();
const int zn4 = (int)(zb.numel() / 4), nb = (int)Y.size(1);
launch_pdl(bnd4_kernel<1, false, true>, grid, dim3(256), 0, st, Y.data_ptr<float>(), nb, (const float*)gb.data_ptr<float>(), s.data_ptr<float>(),
alpha.data_ptr<float>(), beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(),
T, (float)eps_b, (float)eps_s, zp, zn4, 0, Y.data_ptr<float>(), ss.data_ptr<float>(), (const float*)wts.data_ptr<float>(),
(const int*)ids.data_ptr<int>(), (const int*)ls.data_ptr<int>(), z.data_ptr<float>());
}
void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {
const int T = s.size(0);
const int tpc = T >= 128 ? 4 : (T >= 48 ? 2 : 1);
const dim3 grid(4, (T + tpc - 1) / tpc);
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const float* gbp = use_gb ? gb.data_ptr<float>() : (const float*)nullptr;
__nv_bfloat16* hp = (__nv_bfloat16*)h_out.data_ptr();
float4* zp = (float4*)zb.data_ptr();
const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);
const bool bfb = b.scalar_type() == at::kBFloat16;
float* bp = (float*)b.data_ptr();
if (tpc == 4)
launch_pdl(bfb ? bnd4_kernel<4, true> : bnd4_kernel<4, false>, grid, dim3(256), 0, st, bp, nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc,
(float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr);
else if (tpc == 2)
launch_pdl(bfb ? bnd4_kernel<2, true> : bnd4_kernel<2, false>, grid, dim3(256), 0, st, bp, nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc,
(float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr);
else
launch_pdl(bfb ? bnd4_kernel<1, true> : bnd4_kernel<1, false>, grid, dim3(256), 0, st, bp, nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc,
(float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr);
}
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }
__global__ void __launch_bounds__(512, 2) moeprep_kernel(float* p, int ldp, float* logits,
int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead, int clear,
const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget) {
__shared__ float sh[32];
const int tid = threadIdx.x;
if ((int)blockIdx.x < T) {
const int t = blockIdx.x, nh = 512 / (int)blockDim.x;
float4 g[2][2];
#pragma unroll
for (int h = 0; h < 2; h++)
if (h < nh) { const int i0 = tid * 8 + h * 2048; g[h][0] = __ldg((const float4*)(gain + i0)); g[h][1] = __ldg((const float4*)(gain + i0 + 4)); }
if (clear & 2) PDL_TRIGGER();
PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER();
float v[2][8];
float ss = 0.f;
#pragma unroll
for (int h = 0; h < 2; h++)
if (h < nh) {
const float* pr = p + (size_t)t * ldp + tid * 8 + h * 2048;
*(float4*)&v[h][0] = __ldcg((const float4*)pr); *(float4*)&v[h][4] = __ldcg((const float4*)(pr + 4));
#pragma unroll
for (int k = 0; k < 8; k++) ss += v[h][k] * v[h][k];
}
const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
if (hdead && tid < 128) l2_discard(hdead + (size_t)t * 8192 + tid * 64);
#pragma unroll
for (int h = 0; h < 2; h++)
if (h < nh) {
const int i0 = tid * 8 + h * 2048;
float* pr = p + (size_t)t * ldp + i0;
if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
else if ((tid & 3) == 0) l2_discard(pr);
const float4 g0 = g[h][0], g1 = g[h][1];
__align__(16) __nv_bfloat162 hv[4];
hv[0] = __floats2bfloat162_rn(v[h][0] * r * g0.x, v[h][1] * r * g0.y);
hv[1] = __floats2bfloat162_rn(v[h][2] * r * g0.z, v[h][3] * r * g0.w);
hv[2] = __floats2bfloat162_rn(v[h][4] * r * g1.x, v[h][5] * r * g1.y);
hv[3] = __floats2bfloat162_rn(v[h][6] * r * g1.z, v[h][7] * r * g1.w);
*(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
}
return;
}
const int lane = tid & 31, gw = ((int)blockIdx.x - T) * ((int)blockDim.x >> 5) + (tid >> 5);
if (gw >= T) { if (clear & 2) PDL_TRIGGER(); PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); return; }
float bi[8];
#pragma unroll
for (int k = 0; k < 8; k++) bi[k] = __ldg(bias + k * 32 + lane);
#pragma unroll 1
for (int pass = (clear & 4) ? 1 : 0; pass < 2; pass++) {
if (pass == 0 && (clear & 2)) PDL_TRIGGER();
if (pass == 1 && (clear & 8)) {
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(rcnt) : "memory");
if (f >= rtarget) break;
__nanosleep(64);
}
}
__syncwarp();
} else if (pass == 1) { PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); }
float lg[8];
#pragma unroll
for (int k = 0; k < 8; k++) {
const float* lr = logits + (size_t)gw * ldl + k * 32 + lane;
lg[k] = lo_off ? __ldcg(lr) + __ldcg(lr + lo_off) : __ldcg(lr);
}
float sc[8]; uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
#pragma unroll
for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-lg[k] * 0.1767766952966369f));
k0 = (f2ord(sc[0] + bi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
k1 = (f2ord(sc[1] + bi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
k2 = (f2ord(sc[2] + bi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
k3 = (f2ord(sc[3] + bi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
k4 = (f2ord(sc[4] + bi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
k5 = (f2ord(sc[5] + bi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
k6 = (f2ord(sc[6] + bi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
k7 = (f2ord(sc[7] + bi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k1, k2) MP_CAS(k5, k6)
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k2, k4) MP_CAS(k3, k5)
MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
for (int s = 1; s < 32; s <<= 1) {
const uint32_t o0 = __shfl_xor_sync(0xffffffffu, k7, s), o1 = __shfl_xor_sync(0xffffffffu, k6, s);
const uint32_t o2 = __shfl_xor_sync(0xffffffffu, k5, s), o3 = __shfl_xor_sync(0xffffffffu, k4, s);
const uint32_t o4 = __shfl_xor_sync(0xffffffffu, k3, s), o5 = __shfl_xor_sync(0xffffffffu, k2, s);
const uint32_t o6 = __shfl_xor_sync(0xffffffffu, k1, s), o7 = __shfl_xor_sync(0xffffffffu, k0, s);
k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
uint32_t mine = k0;
mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
mine = lane == 7 ? k7 : mine;
const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
float sv = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
const float x = __shfl_sync(0xffffffffu, sc[k], owner);
sv = slot == k ? x : sv;
}
float tot = lane < 8 ? sv : 0.f;
tot += __shfl_xor_sync(0xffffffffu, tot, 1);
tot += __shfl_xor_sync(0xffffffffu, tot, 2);
tot += __shfl_xor_sync(0xffffffffu, tot, 4);
if (pass == 1 && (clear & 1)) {
#pragma unroll
for (int k = 0; k < 8; k++) logits[(size_t)gw * ldl + k * 32 + lane] = 0.f;
}
if (pass == 1 && lane < 8) {
ids[gw * 8 + lane] = e;
wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
}
if (pass == 1 && (clear & 8)) {
__threadfence();
__syncwarp();
if (lane == 0) atomicAdd(rflag, 1);
}
}
}
void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
torch::Tensor rfl, int64_t rtarget) {
TORCH_CHECK(!(clear & 8) || (route && rfl.numel() >= 2), "moeprep early routing: flags");
int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;
const int mpn = (clear & 32) ? 256 : 512, mpw = mpn / 32;
launch_pdl(moeprep_kernel, dim3(T + (route ? (T + mpw - 1) / mpw : 0)), dim3(mpn), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),
(int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
(__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)(clear & 31),
(const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget);
}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <set>
#include <tuple>
#include <vector>
#include <array>
namespace lts {
static cublasLtHandle_t handle() {
static cublasLtHandle_t h = nullptr;
if (!h) TORCH_CHECK(cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS, "cublasLtCreate failed");
return h;
}
struct Desc {
cublasLtMatmulDesc_t op = nullptr;
cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;
};
static Desc& desc(int m, int n, int k, int layout, int odt) {
static std::map<std::tuple<int, int, int, int, int>, Desc> cache;
auto key = std::make_tuple(m, n, k, layout, odt);
const cudaDataType_t dt = odt ? CUDA_R_32F : CUDA_R_16BF;
auto it = cache.find(key);
if (it != cache.end()) return it->second;
Desc d;
cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
const bool row = (layout & 3) >= 2, packed = layout & 1;
const int nb = layout >> 4 > 1 ? layout >> 4 : 1;
cublasOperation_t ta, tb;
if (!row) {
ta = packed ? CUBLAS_OP_N : CUBLAS_OP_T; tb = CUBLAS_OP_N;
const int nn = n / nb;
if (packed) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, nn, k, n);
else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, nn, k);
cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
cublasLtMatrixLayoutCreate(&d.d, dt, nn, m, n);
if (nb > 1) {
const int32_t cnt = nb;
const int64_t sa = packed ? (int64_t)nn : (int64_t)k * nn, sb = 0, sd = nn;
cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt));
cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt));
cublasLtMatrixLayoutSetAttribute(d.d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt));
cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
cublasLtMatrixLayoutSetAttribute(d.d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sd, sizeof(sd));
}
} else {
ta = CUBLAS_OP_N; tb = packed ? CUBLAS_OP_N : CUBLAS_OP_T;
cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, m, k, k);
if (packed) cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, n, n);
else cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, n, k, k);
cublasLtMatrixLayoutCreate(&d.d, dt, m, n, n);
cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
for (auto l : {d.a, d.b, d.d}) cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order));
}
cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
cache[key] = d;
return cache[key];
}
using Cfg = std::array<int64_t, 9>;
static bool set_attr(cublasLtMatmulAlgo_t& a, int attr, int64_t v) {
if (attr >= 7) { uint16_t x = (uint16_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS; }
uint32_t x = (uint32_t)v; return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &x, sizeof(x)) == CUBLAS_STATUS_SUCCESS;
}
static Cfg get_cfg(const cublasLtMatmulAlgo_t& a) {
Cfg c{};
for (int i = 0; i < 9; i++) {
size_t w = 0;
if (i >= 7) { uint16_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); c[i] = v; }
else { uint32_t v = 0; cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w); c[i] = v; }
}
return c;
}
static std::vector<uint32_t> caps(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
size_t bytes = 0;
cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
if (!bytes) return {0};
std::vector<uint32_t> v(bytes / 4);
if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, v.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS) return {0};
return v;
}
static uint32_t cap1(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
uint32_t v = 0; size_t w = 0; cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &w); return v;
}
static bool make_algo(const Cfg& c, cublasLtMatmulAlgo_t& a, int odt) {
const cudaDataType_t dt = odt ? CUDA_R_32F : CUDA_R_16BF;
if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, dt, dt,
(int)c[0], &a) != CUBLAS_STATUS_SUCCESS) return false;
for (int i = 1; i < 9; i++) if (!set_attr(a, i, c[i]) && c[i] != 0) return false;
return true;
}
static int64_t check(Desc& d, const cublasLtMatmulAlgo_t& a, int64_t wsmax) {
const Cfg c = get_cfg(a);
if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return -1;
uint64_t flags = 0; size_t w = 0;
if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags), &w) != CUBLAS_STATUS_SUCCESS) return -1;
if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) return -1;
if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return -1;
cublasLtMatmulHeuristicResult_t r{};
if (cublasLtMatmulAlgoCheck(handle(), d.op, d.a, d.b, d.d, d.d, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
if (r.state != CUBLAS_STATUS_SUCCESS || (int64_t)r.workspaceSize > wsmax) return -1;
return (int64_t)r.workspaceSize;
}
static torch::Tensor pack(const std::vector<Cfg>& cs, const std::vector<int64_t>& wss) {
auto t = torch::zeros({(int64_t)cs.size(), 10}, torch::kInt64);
for (size_t i = 0; i < cs.size(); i++) { for (int j = 0; j < 9; j++) t[i][j] = cs[i][j]; t[i][9] = wss[i]; }
return t;
}
}
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout) {
const int m = x.size(0), k = x.size(1), n = out.size(1);
const int odt = out.scalar_type() == at::kFloat ? 1 : 0;
auto& d = lts::desc(m, n, k, (int)layout, odt);
static std::map<std::pair<lts::Cfg, int>, cublasLtMatmulAlgo_t> algos;
lts::Cfg c; auto cc = cfg.data_ptr<int64_t>();
for (int j = 0; j < 9; j++) c[j] = cc[j];
auto it = algos.find(std::make_pair(c, odt));
if (it == algos.end()) {
cublasLtMatmulAlgo_t a{};
if (!lts::make_algo(c, a, odt)) return -1;
it = algos.emplace(std::make_pair(c, odt), a).first;
}
const float alpha = 1.f, beta = 0.f;
const bool row = (layout & 3) >= 2;
const void* A = row ? x.data_ptr() : w.data_ptr();
const void* B = row ? w.data_ptr() : x.data_ptr();
return (int64_t)cublasLtMatmul(lts::handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d,
&it->second, ws.data_ptr(), (size_t)cc[9], at::cuda::getCurrentCUDAStream());
}
int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }
torch::Tensor lts_heur(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt) {
auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout, (int)odt);
cublasLtMatmulPreference_t pref;
cublasLtMatmulPreferenceCreate(&pref);
uint64_t wsb = (uint64_t)wsmax;
cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
torch::Tensor out = torch::zeros({0}, torch::kInt64);
if (cublasLtMatmulAlgoGetHeuristic(lts::handle(), d.op, d.a, d.b, d.d, d.d, pref, 8, res, &got) == CUBLAS_STATUS_SUCCESS) {
for (int i = 0; i < got; i++) {
if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
const int64_t ws = lts::check(d, res[i].algo, wsmax);
if (ws < 0) continue;
lts::Cfg c = lts::get_cfg(res[i].algo);
cublasLtMatmulAlgo_t b{};
if (!lts::make_algo(c, b, (int)odt) || lts::check(d, b, wsmax) < 0) continue;
out = lts::pack({c}, {ws});
break;
}
}
cublasLtMatmulPreferenceDestroy(pref);
return out;
}
torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt) {
auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout, (int)odt);
cublasLtMatmulAlgo_t a{};
auto wc = words.cpu();
for (int j = 0; j < 8; j++) a.data[j] = (uint64_t)wc[j].item<int64_t>();
const int64_t ws = lts::check(d, a, wsmax);
if (ws < 0) return torch::zeros({0}, torch::kInt64);
lts::Cfg c = lts::get_cfg(a);
cublasLtMatmulAlgo_t b{};
if (!lts::make_algo(c, b, (int)odt) || lts::check(d, b, wsmax) < 0) return torch::zeros({0}, torch::kInt64);
return lts::pack({c}, {ws});
}
int g_lc_pending = 0;
int64_t lc_edge(int64_t arm) {
cudaStream_t st = at::cuda::getCurrentCUDAStream();
cudaStreamCaptureStatus cs; const cudaGraphNode_t* deps = nullptr; const cudaGraphEdgeData* ed = nullptr; size_t nd = 0;
if (cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, &ed, &nd) != cudaSuccess || cs != cudaStreamCaptureStatusActive || nd == 0)
return 0;
std::vector<cudaGraphNode_t> d(deps, deps + nd);
std::vector<cudaGraphEdgeData> nde(nd);
int64_t n = 0;
for (size_t i = 0; i < nd; i++) {
if (ed) nde[i] = ed[i]; else memset(&nde[i], 0, sizeof(cudaGraphEdgeData));
cudaGraphNodeType ty;
if (cudaGraphNodeGetType(d[i], &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
memset(&nde[i], 0, sizeof(cudaGraphEdgeData));
nde[i].from_port = cudaGraphKernelNodePortLaunchCompletion;
nde[i].type = cudaGraphDependencyTypeProgrammatic;
n++;
}
}
if (n == 0) return 0;
TORCH_CHECK(cudaStreamUpdateCaptureDependencies(st, d.data(), nde.data(), nd, cudaStreamSetCaptureDependencies) == cudaSuccess,
"lc_edge: cudaStreamUpdateCaptureDependencies");
g_lc_pending = (int)arm;
return n;
}
