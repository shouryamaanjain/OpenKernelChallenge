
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

int g_lc_pending = 0;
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
template <int TN, int S, bool ZM = false, int ZMU = 4>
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
constexpr int OFK_KC = 16;
template <int TN, int NWG> constexpr int ofk_smem() { return 1024 + OFK_KC * 8192 + OFK_KC * TN * 128 + (OFK_KC + 1) * 8; }
template <int TN, int NWG, bool OBF>
__global__ void __launch_bounds__(64 + NWG * 128, 1)
ofk_kernel(const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk, void* __restrict__ outv,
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
if constexpr (OBF) {
const __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y), h1 = __floats2bfloat162_rn(v.z, v.w);
*(uint2*)((__nv_bfloat16*)outv + (size_t)c * N + blockIdx.x * 64 + r4) = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
} else *(float4*)((float*)outv + (size_t)c * N + blockIdx.x * 64 + r4) = v;
}
}
template <int TN, int NWG, bool OBF>
static void ofk_launch(const CUtensorMap& xm3, const unsigned char* wpk, void* out, int T, int N, float4* zp, int zn4, int pcap) {
constexpr int sm = ofk_smem<TN, NWG>();
auto k = ofk_kernel<TN, NWG, OBF>;
static bool attr = false;
if (!attr) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm); attr = true; }
launch_pdl(k, dim3(N / 64), dim3(64 + NWG * 128), (size_t)sm, at::cuda::getCurrentCUDAStream(), xm3, wpk, out, T, N, zp, zn4, pcap);
}
void ofk_run(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t pcap) {
const int T = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
TORCH_CHECK(K == 64 * OFK_KC && N % 128 == 0 && T >= 1 && T <= 32 && out.size(0) >= T && x.is_contiguous() && out.is_contiguous(), "ofk_run");
const int TN = T <= 8 ? 8 : T <= 16 ? 16 : 32;
CUtensorMap xm3;
make_map_x3(&xm3, x.data_ptr(), T, K, TN, OFK_KC);
const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
void* o = out.data_ptr();
if (out.scalar_type() == at::kBFloat16) {
if (TN == 8) ofk_launch<8, 4, true>(xm3, wp, o, T, N, nullptr, 0, (int)pcap);
else if (TN == 16) ofk_launch<16, 4, true>(xm3, wp, o, T, N, nullptr, 0, (int)pcap);
else ofk_launch<32, 4, true>(xm3, wp, o, T, N, nullptr, 0, (int)pcap);
} else {
if (TN == 8) ofk_launch<8, 4, false>(xm3, wp, o, T, N, nullptr, 0, (int)pcap);
else if (TN == 16) ofk_launch<16, 4, false>(xm3, wp, o, T, N, nullptr, 0, (int)pcap);
else ofk_launch<32, 4, false>(xm3, wp, o, T, N, nullptr, 0, (int)pcap);
}
}
