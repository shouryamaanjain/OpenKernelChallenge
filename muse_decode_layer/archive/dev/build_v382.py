"""v382 = v375 + UTAIL (knob _UTAIL, default 1): fused T = 1 tail for the z-mode chain (moe8 -> z).
One kernel (utail1, 128 CTAs x 256 threads) replaces the z-mode unpooler (wgemmz) + final boundary (bnd4z):
  pre-wait: bulk-load its 8 unpooler-slice rows (64 KB, plain row-major copy st["ut_U"]), per-column vectors for its 64
            output columns (8 low = its rows, 56 of the 7168 zero-f columns), ids / wts / gs2 / post-expert gains;
  post-wait: bulk-stage the local slots' z rows (16 KB each), every CTA recomputes each slot's post-expert RMS over all
            4096 values (redundant, no dependency), moe = sum_s w_s r_s gs_s pw * z_s in fp32, its 8 f rows complete
            (full K in-CTA, no split-K), one grid reduction of 4 scalars (A = sum (a2 s1)^2 over all 8192 columns,
            B = sum a2 s1 b2 f', C = sum (b2 f')^2, D = sum f'^2 over the 1024 low columns) with red.add.v4 +
            release counter + acquire poll, then writes its 64 columns of s2 / hidden; clears z, the attention's ws0
            counters and its own accumulators (last reader) for the next replay.
usage: python dev/build_v382.py SRC OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


KERNEL = r'''
constexpr int UT_THR = 256;
__global__ void __launch_bounds__(256, 1) utail1_kernel(
const __nv_bfloat16* __restrict__ U, float* __restrict__ z, const int* __restrict__ ids, const float* __restrict__ wts,
const int* __restrict__ zls, const float* __restrict__ gs2, const float* __restrict__ pw, const float* __restrict__ gb,
const float* __restrict__ s1, const float* __restrict__ alpha, const float* __restrict__ beta,
const float* __restrict__ gnext, float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float* __restrict__ acc,
float4* __restrict__ zp, int zn4, unsigned long long* __restrict__ dbg) {
extern __shared__ __align__(1024) unsigned char ut_smem[];
#define UTS(i) do { if (dbg && tid == 0) { unsigned long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); dbg[blockIdx.x * 8 + (i)] = t_; } } while (0)
unsigned char* ub = ut_smem;
float* zs = reinterpret_cast<float*>(ut_smem + 65536);
uint64_t* bars = reinterpret_cast<uint64_t*>(ut_smem + 65536 + 131072);
__shared__ float red1[8][8], red2[8][8], red3[2][4], bc[4];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.x;
const uint32_t bu = smem_u32(&bars[0]), bz = smem_u32(&bars[1]);
UTS(0);
if (tid == 0) {
mbar_init(bu, 1); mbar_init(bz, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (tid == 0) {
mbar_expect_tx(bu, 65536);
bulk_g2s(smem_u32(ub), U + (size_t)b * 8 * 4096, 65536, bu);
}
float pwv[16];
#pragma unroll
for (int j = 0; j < 4; j++) {
const float4 v = __ldg(reinterpret_cast<const float4*>(pw + 1024 * j + 4 * tid));
pwv[4 * j] = v.x; pwv[4 * j + 1] = v.y; pwv[4 * j + 2] = v.z; pwv[4 * j + 3] = v.w;
}
const int ls = *zls;
float wv[8], gsv[8];
unsigned lmask = 0u;
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
const int e = __ldcg(ids + sl) - ls;
const bool loc = e >= 0 && e < 32;
wv[sl] = __ldcg(wts + sl);
gsv[sl] = loc ? __ldg(gs2 + e) : 0.f;
lmask |= (loc ? 1u : 0u) << sl;
}
const int col = tid < 8 ? b * 8 + tid : 1024 + b * 56 + (tid - 8);
float s1v = 0.f, av = 0.f, bv = 0.f, gnv = 0.f, gbv = 0.f;
if (tid < 64) {
s1v = __ldcg(s1 + col); av = __ldg(alpha + col); bv = __ldg(beta + col); gnv = __ldg(gnext + col);
if (tid < 8) gbv = __ldg(gb + col);
}
PDL_WAIT();
UTS(1);
if (tid == 0) {
mbar_expect_tx(bz, (uint32_t)__popc(lmask) * 16384u);
#pragma unroll 1
for (int sl = 0; sl < 8; sl++)
if ((lmask >> sl) & 1u) bulk_g2s(smem_u32(zs + sl * 4096), z + (size_t)sl * 4096, 16384, bz);
}
for (int i = b * UT_THR + tid; i < zn4; i += gridDim.x * UT_THR) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
mbar_wait(bz, 0);
UTS(2);
float ssq[8];
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
float a = 0.f;
if ((lmask >> sl) & 1u) {
#pragma unroll
for (int j = 0; j < 4; j++) {
const float4 q = *reinterpret_cast<const float4*>(zs + sl * 4096 + 1024 * j + 4 * tid);
const float v0 = q.x * pwv[4 * j], v1 = q.y * pwv[4 * j + 1], v2 = q.z * pwv[4 * j + 2], v3 = q.w * pwv[4 * j + 3];
a += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
}
a *= gsv[sl] * gsv[sl];
}
ssq[sl] = a;
}
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ssq[sl] += __shfl_xor_sync(0xffffffffu, ssq[sl], o);
}
if (lane == 0) {
#pragma unroll
for (int sl = 0; sl < 8; sl++) red1[warp][sl] = ssq[sl];
}
__syncthreads();
float cs[8];
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
float t = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) t += red1[w][sl];
cs[sl] = ((lmask >> sl) & 1u) ? wv[sl] * rsqrtf(t * (1.f / 4096.f) + 1e-8f) * gsv[sl] : 0.f;
}
float mo[16];
#pragma unroll
for (int j = 0; j < 16; j++) mo[j] = 0.f;
#pragma unroll
for (int sl = 0; sl < 8; sl++) {
if (!((lmask >> sl) & 1u)) continue;
#pragma unroll
for (int j = 0; j < 4; j++) {
const float4 q = *reinterpret_cast<const float4*>(zs + sl * 4096 + 1024 * j + 4 * tid);
mo[4 * j] += cs[sl] * q.x; mo[4 * j + 1] += cs[sl] * q.y; mo[4 * j + 2] += cs[sl] * q.z; mo[4 * j + 3] += cs[sl] * q.w;
}
}
#pragma unroll
for (int j = 0; j < 16; j++) mo[j] *= pwv[j];
mbar_wait(bu, 0);
UTS(3);
float fp[8];
#pragma unroll
for (int r = 0; r < 8; r++) {
uint32_t uw[8];
#pragma unroll
for (int j = 0; j < 4; j++) {
const uint2 u2 = *reinterpret_cast<const uint2*>(ub + r * 8192 + (1024 * j + 4 * tid) * 2);
uw[2 * j] = u2.x; uw[2 * j + 1] = u2.y;
}
float a = 0.f;
#pragma unroll
for (int j = 0; j < 8; j++) {
const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[j]));
a += f2.x * mo[2 * j] + f2.y * mo[2 * j + 1];
}
fp[r] = a;
}
#pragma unroll
for (int r = 0; r < 8; r++) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) fp[r] += __shfl_xor_sync(0xffffffffu, fp[r], o);
}
if (lane == 0) {
#pragma unroll
for (int r = 0; r < 8; r++) red2[warp][r] = fp[r];
}
__syncthreads();
float fpr = 0.f, pA = 0.f, pB = 0.f, pC = 0.f, pD = 0.f;
if (tid < 64) {
const float as = av * s1v;
pA = as * as;
if (tid < 8) {
float f = 0.f;
#pragma unroll
for (int w = 0; w < 8; w++) f += red2[w][tid];
fpr = f * gbv;
const float bb = bv * fpr;
pB = as * bb; pC = bb * bb; pD = fpr * fpr;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
pA += __shfl_xor_sync(0xffffffffu, pA, o); pB += __shfl_xor_sync(0xffffffffu, pB, o);
pC += __shfl_xor_sync(0xffffffffu, pC, o); pD += __shfl_xor_sync(0xffffffffu, pD, o);
}
if (lane == 0) { red3[warp][0] = pA; red3[warp][1] = pB; red3[warp][2] = pC; red3[warp][3] = pD; }
}
__syncthreads();
if (tid == 0) {
unsigned* cnt = reinterpret_cast<unsigned*>(acc + 8);
unsigned* done = reinterpret_cast<unsigned*>(acc + 9);
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(acc), "f"(red3[0][0] + red3[1][0]),
"f"(red3[0][1] + red3[1][1]), "f"(red3[0][2] + red3[1][2]), "f"(red3[0][3] + red3[1][3]) : "memory");
asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(cnt) : "memory");
unsigned c;
for (;;) {
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(c) : "l"(cnt) : "memory");
if (c >= gridDim.x) break;
__nanosleep(32);
}
UTS(4);
float4 tot;
asm volatile("ld.relaxed.gpu.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(tot.x), "=f"(tot.y), "=f"(tot.z), "=f"(tot.w) : "l"(acc) : "memory");
bc[0] = tot.x; bc[1] = tot.y; bc[2] = tot.z; bc[3] = tot.w;
unsigned old;
asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(done) : "memory");
if (old == gridDim.x - 1) {
*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
*cnt = 0u; *done = 0u;
}
}
__syncthreads();
const float rf = rsqrtf(bc[3] * (1.f / 8192.f) + 1e-8f);
const float rs = rsqrtf((bc[0] + 2.f * rf * bc[1] + rf * rf * bc[2]) * (1.f / 8192.f) + 1e-5f);
if (tid < 64) {
const float o = av * s1v + (tid < 8 ? bv * fpr * rf : 0.f);
s_out[col] = o;
h_out[col] = __float2bfloat16_rn(o * rs * gnv);
}
for (int i = b * UT_THR + tid; i < 8 * 4096; i += gridDim.x * UT_THR) z[i] = 0.f;
UTS(5);
#undef UTS
}
void utail1(torch::Tensor U, torch::Tensor z, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor gs2,
torch::Tensor pw, torch::Tensor gb, torch::Tensor s1, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
torch::Tensor s_out, torch::Tensor h_out, torch::Tensor acc, torch::Tensor zb, torch::Tensor dbg) {
TORCH_CHECK(U.size(0) == 1024 && U.size(1) == 4096 && ids.numel() == 8 && acc.numel() >= 16, "utail1: T = 1 only");
const size_t sm = 65536 + 131072 + 64;
static bool attr_set = false;
if (!attr_set) { cudaFuncSetAttribute(utail1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); attr_set = true; }
launch_pdl(utail1_kernel, dim3(128), dim3(256), sm, at::cuda::getCurrentCUDAStream(),
(const __nv_bfloat16*)U.data_ptr(), z.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), ls.data_ptr<int>(),
gs2.data_ptr<float>(), pw.data_ptr<float>(), gb.data_ptr<float>(), s1.data_ptr<float>(), alpha.data_ptr<float>(),
beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(),
acc.data_ptr<float>(), (float4*)zb.data_ptr(), (int)(zb.numel() / 4),
dbg.numel() >= 1024 ? (unsigned long long*)dbg.data_ptr() : nullptr);
}
"""

CPP_SRC = """'''

rep('g_lc_pending = (int)arm;\nreturn n;\n}\n"""\n\nCPP_SRC = """', 'g_lc_pending = (int)arm;\nreturn n;\n}\n' + KERNEL.lstrip("\n"))
rep('void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,\n            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew);\n',
    'void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,\n            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew);\n'
    'void utail1(torch::Tensor U, torch::Tensor z, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor gs2,\n'
    '            torch::Tensor pw, torch::Tensor gb, torch::Tensor s1, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,\n'
    '            torch::Tensor s_out, torch::Tensor h_out, torch::Tensor acc, torch::Tensor zb, torch::Tensor dbg);\n')
rep('_ext = load_inline("muse_layer_v297", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,\n                           functions=["wgemmc", ',
    '_ext = load_inline("muse_layer_v382", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,\n                           functions=["utail1", "wgemmc", ')
# prepare: row-major unpooler slice + accumulators
rep('        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)\n',
    '        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)\n'
    '        st["ut_U"] = weights["unpooler"][:1024].contiguous()\n'
    '        st["ut_acc"] = torch.zeros((16,), dtype=torch.float32, device=dev)\n'
    '        st["ut_dbg"] = torch.zeros((1024 if os.environ.get("MUSE_UTDBG") else 0,), dtype=torch.int64, device=dev)\n')
# kernel_fn: unpooler skipped and final boundary replaced when UTAIL
rep('    if T <= 8 and ucz:\n        ext.wgemmz(', '    if T <= 8 and ucz and _UTAIL:\n        pass\n    elif T <= 8 and ucz:\n        ext.wgemmz(')
rep('    if T <= 8 and ucz:\n        ext.bnd4z(',
    '    if T <= 8 and ucz and _UTAIL:\n        ext.utail1(st["ut_U"], st["m8z"], ids, wts, data["local_start"], st["mgs2"], st["post_w32"], st["g_postffn"],\n'
    '                   s1, st["a2"], st["b2"], st["g_next"], s2, hid, st["ut_acc"], ws0, st["ut_dbg"])\n'
    '    elif T <= 8 and ucz:\n        ext.bnd4z(')
rep('_UCZ = int(os.environ.get("MUSE_UCZ", "1"))\n', '_UCZ = int(os.environ.get("MUSE_UCZ", "1"))\n_UTAIL = int(os.environ.get("MUSE_UTAIL", "1"))   # v382: fused T = 1 tail\n')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
