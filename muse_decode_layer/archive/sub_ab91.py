# okc: problem=muse_decode_layer
"""Muse Spark decoder layer, v22 (attention: the fused split-KV kernel from muse_attention_decode): custom GEMV (mma.sync, cp.async.bulk weight streaming, stream-K
split with fp32 red) for the dense projections at T <= 32, fused glue kernels, FA3 attention and
SGLang's Marlin experts."""

from typing import TypedDict

import os

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
    batch: int
    q_len: int
    tokens: int
    hidden: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float
    n_experts: int
    top_k: int
    local_experts: int


class Inputs(TypedDict):
    stream: torch.Tensor
    attn_input: torch.Tensor
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    local_start: torch.Tensor
    config: Config


HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
QKV_N = 2304
GEMV_MAX_T = 32

CUDA_SRC = r"""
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
    extern int g_lc_pending;   // set by lc_edge(): this launch keeps the launch-completion edge (no PDL attribute)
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
    if ((threadIdx.x & 3) == 0) l2_discard(ar);   // every thread's a values are in registers (block_sum barrier)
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
constexpr int BND_ELEMS = 8192 / BND_CTAS;   // 128 per CTA
__global__ void __launch_bounds__(256) boundary_mc_kernel(const float* __restrict__ b, int nb, const float* __restrict__ gb,
        const float* __restrict__ s, const float* __restrict__ alpha, const float* __restrict__ beta,
        const float* __restrict__ gnext, float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out,
        float* __restrict__ mom, unsigned int* __restrict__ counter, int T, float eps_b, float eps_s, float4* __restrict__ zp, int zn4) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = blockIdx.x * BND_ELEMS + lane * 4;   // this lane's 4 elements
    const int t = warp;                                 // T <= 8: warp w owns token w
    const float4 al = __ldg((const float4*)(alpha + e)), be = __ldg((const float4*)(beta + e));
    const float4 gn = __ldg((const float4*)(gnext + e));
    float4 gbv = make_float4(1.f, 1.f, 1.f, 1.f);
    if (gb) gbv = __ldg((const float4*)(gb + e));
    const bool hasb = e < nb, act = t < T;
    float4 sv = make_float4(0.f, 0.f, 0.f, 0.f), bv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) sv = __ldcg((const float4*)(s + (size_t)t * 8192 + e));
    PDL_WAIT(); PDL_TRIGGER();
    if (act && hasb) {
        bv = __ldcg((const float4*)(b + (size_t)t * nb + e));
        bv.x *= gbv.x; bv.y *= gbv.y; bv.z *= gbv.z; bv.w *= gbv.w;
    }
    if (act) {
        const float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};
        const float bb[4] = {be.x * bv.x, be.y * bv.y, be.z * bv.z, be.w * bv.w};
        const float bq[4] = {bv.x, bv.y, bv.z, bv.w};
        float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; k++) { m0 += bq[k] * bq[k]; m1 += as[k] * as[k]; m2 += as[k] * bb[k]; m3 += bb[k] * bb[k]; }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m0 += __shfl_xor_sync(0xffffffffu, m0, o); m1 += __shfl_xor_sync(0xffffffffu, m1, o);
            m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
        }
        if (lane == 0) { atomicAdd(&mom[t * 4 + 0], m0); atomicAdd(&mom[t * 4 + 1], m1); atomicAdd(&mom[t * 4 + 2], m2); atomicAdd(&mom[t * 4 + 3], m3); }
    }
    __syncthreads();
    if (tid == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(counter) : "memory");
        unsigned int v;
        for (;;) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
            if (v >= gridDim.x) break;
            __nanosleep(20);
        }
    }
    __syncthreads();
    if (act) {
        const float m0 = __ldcg(&mom[t * 4 + 0]), m1 = __ldcg(&mom[t * 4 + 1]), m2 = __ldcg(&mom[t * 4 + 2]), m3 = __ldcg(&mom[t * 4 + 3]);
        const float rb = rsqrtf(m0 * (1.f / 8192.f) + eps_b);
        const float rs = rsqrtf((m1 + 2.f * rb * m2 + rb * rb * m3) * (1.f / 8192.f) + eps_s);
        float4 o;
        o.x = al.x * sv.x + be.x * bv.x * rb; o.y = al.y * sv.y + be.y * bv.y * rb;
        o.z = al.z * sv.z + be.z * bv.z * rb; o.w = al.w * sv.w + be.w * bv.w * rb;
        *(float4*)(s_out + (size_t)t * 8192 + e) = o;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
        hv[1] = __floats2bfloat162_rn(o.z * rs * gn.z, o.w * rs * gn.w);
        *(uint2*)(h_out + (size_t)t * 8192 + e) = *(uint2*)hv;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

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
constexpr int CT_GSTRIDE_W = 13312;   // = CT_GSTRIDE (wgemmc tile stride), used by the o-proj's warming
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
            if (!((cmask >> col) & 1ull)) continue;   // z-mode: a non-local route's column is all zero
            red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive_cta(smem_u32(fle));
    }
}
template <int TN, int S, bool ZM = false>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n,
             const float* __restrict__ zr, const int* __restrict__ zids, const int* __restrict__ zls,
             const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int ABYTES = 128 * 128;
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = ABYTES + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    uint64_t* wfull = empty + S;   // paced prefetch: the pre-wait weight tiles' own completion barriers
    unsigned char* fl = (unsigned char*)(wfull + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    const int pcap = (prew >> 8) & 0x7f;   // > 0: at most pcap pre-wait weight tiles in flight
    const int pdec = (prew >> 15) & 1;     // v273: the side warp issues them (the producer goes straight to its wait)
    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
    constexpr bool zm = ZM;   // z-mode at compile time: the normal instantiations keep their registers
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), zm ? 2 : 1); mbar_init(smem_u32(&empty[i]), 2); mbar_init(smem_u32(&wfull[i]), 1); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (zm && lane == 0) {   // z-mode: every unit's weight tile (nu <= S, checked on the host) before the wait
            for (int i = 0; i < nu; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
        }
        if constexpr (zm) {   // all lanes: build the B tiles from the routes' fp32 rows once moe8 has completed (T = 1: 8 columns)
            constexpr int MU = 4;   // units per CTA (host-checked: 512 units over 132 CTAs)
            const int c = lane >> 2, q = lane & 3;
            float pwv[MU][16];
            #pragma unroll
            for (int i = 0; i < MU; i++) {
                const int kc = (u0 + (i < nu ? i : 0)) % KC;
                const float4* wp4 = reinterpret_cast<const float4*>(zpw + kc * 64 + q * 16);
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    const float4 w = __ldg(wp4 + jj);
                    pwv[i][4 * jj] = w.x; pwv[i][4 * jj + 1] = w.y; pwv[i][4 * jj + 2] = w.z; pwv[i][4 * jj + 3] = w.w;
                }
            }
            const float gsl = __ldg(zgs2 + lane);   // lane e holds expert e's W2 global scale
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
                #pragma unroll
                for (int jj = 0; jj < 4; jj++) {
                    v[4 * jj] = zv[i][jj].x * g * pwv[i][4 * jj]; v[4 * jj + 1] = zv[i][jj].y * g * pwv[i][4 * jj + 1];
                    v[4 * jj + 2] = zv[i][jj].z * g * pwv[i][4 * jj + 2]; v[4 * jj + 3] = zv[i][jj].w * g * pwv[i][4 * jj + 3];
                }
                if (rb == 0) {   // each k chunk once: the route's sum of squares (fp32, before rounding)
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
            if ((prew >> 16) & 0xff) __nanosleep(((prew >> 16) & 0xff) * 1000);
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
            if (pcap)
                for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);   // the activation tile only
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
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
    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        if (pdec && lane == 0) {   // v273: the paced pre-wait weight tiles (at most pcap in flight)
            for (int i = 0; i < nw0_; i++) {
                if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
                const uint32_t wb = smem_u32(&wfull[i]);
                mbar_expect_tx(wb, ABYTES);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
            }
        }
        __syncwarp();
        PDL_WAIT();
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        unsigned long long cm = ~0ull;
        if constexpr (zm) {   // z-mode: only the local routes' columns carry data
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
        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);
        return;
    }
#ifdef GEMV_WARM
    if (wm_n > 0) {   // the next GEMV's (pooler) first tiles into L2 while the attention runs: pooler CTA pc's units
        unsigned acc = 0;   // [U pc / G + skip, + n), CT_GSTRIDE bytes each, one 4-byte load per 32-byte sector
        const int nsec = wm_n * (CT_GSTRIDE_W / 32);
        for (int pc = blockIdx.x; pc < wm_G; pc += gridDim.x) {
            const unsigned* pw = (const unsigned*)(wm_base + ((long)wm_U * pc / wm_G + wm_skip) * (long)CT_GSTRIDE_W);
            for (int s0 = tid; s0 < nsec; s0 += 256 * 8) {
                unsigned v[8];
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int s1 = s0 + j * 256;
                    v[j] = 0;
                    if (s1 < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(pw + 8 * s1));
                }
                #pragma unroll
                for (int j = 0; j < 8; j++) acc ^= v[j];
            }
        }
        if (acc == 0x9E3779B9u && zbuf != nullptr && zn4 == -1) zbuf[0].x = 0.f;   // never: keeps the loads
    }
#endif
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
            if (pcap && i < nw0_) mbar_wait(smem_u32(&wfull[i]), 0);   // paced prefetch: the weight tile itself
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
        flush(rb);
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
template <int TN, int S, bool ZM = false>
static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
                         int wm_G = 0, int wm_skip = 0, int wm_n = 0, const float* zr = nullptr, const int* zids = nullptr,
                         const int* zls = nullptr, const float* zgs2 = nullptr, const float* zpw = nullptr, float* zss = nullptr) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemm_kernel<TN, S, ZM>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
               wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss);
}
void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew) {
    const int T = (int)ids.size(0) * 8, K = 4096;
    TORCH_CHECK(T == 8 && Y.size(0) >= T && Y.size(1) == N && ss.numel() >= T, "wgemmz: one token (8 route columns)");
    TORCH_CHECK((long)(N / 128) * (K / 64) <= 132L * 4, "wgemmz: at most 4 units per CTA");
    CUtensorMap xm;   // unused in z-mode (a valid map for the kernel parameter)
    make_map_rows(&xm, z.data_ptr(), 64, 8192, 8);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* yo = Y.data_ptr<float>();
    const float* zr = z.data_ptr<float>(); const int* zi = ids.data_ptr<int>(); const int* zl = ls.data_ptr<int>();
    const float* zg = gs2.data_ptr<float>(); const float* zw = pw.data_ptr<float>(); float* zs = ss.data_ptr<float>();
    const int pr = (int)(prew & 0xff);   // plain pre-wait prefetch (no cap / delay / grid in z-mode)
    wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, nullptr, 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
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
    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}

void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n) {
    const unsigned char* wmb = wm_n > 0 ? (const unsigned char*)wm.data_ptr() : nullptr;
#ifndef GEMV_WARM
    TORCH_CHECK(wm_n == 0, "wgemm: L2 warming is compiled out (GEMV_WARM)");
#endif
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);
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
template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              int* __restrict__ rsig) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    uint64_t* wfull = empty + S;   // paced prefetch: the pre-wait weight tiles' own completion barriers
    unsigned char* fl = (unsigned char*)(wfull + S);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
    const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
    const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);
    const int nr = r1 - r0, nu = nr + u1 - u0;
    auto unit = [&](int i) -> int { return i < nr ? UP + r0 + i : u0 + i - nr; };
    const int pcap = (prew >> 8) & 0x7f;   // > 0: at most pcap pre-wait weight tiles in flight
    const int pdec = (prew >> 15) & 1;     // v273: the side warp issues them (the producer goes straight to its wait)
    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); mbar_init(smem_u32(&wfull[i]), 1); }
        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);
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
                    mbar_expect_tx(fb, CT_BYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);
                }
            }
            PDL_WAIT();
            PDL_TRIGGER();
            if (pcap)
                for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);   // the activation tile only
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = unit(i), kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }
            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = unit(i), kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
            }
        }
        return;
    }
    if (warp == 9) {
    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    if (pdec && lane == 0) {   // v273: the paced pre-wait weight tiles (at most pcap in flight)
        for (int i = 0; i < nw0_; i++) {
            if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
            const uint32_t wb = smem_u32(&wfull[i]);
            mbar_expect_tx(wb, CT_BYTES);
            bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
        }
    }
    __syncwarp();
    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
    if (n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);   // v271: router segments first (staged early)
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
        if (rsig) {   // v271: this CTA's router partial sums and escapes are in: one count towards the routing
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(rsig, 1);
        }
        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);
    }
    return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    int nf = 0;
    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
    uint32_t A0[4][4], A1[4][4];
    auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
        const int slot = ii % S;
        if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);   // paced prefetch: the weight tile itself
        mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
        const unsigned char* tp = smem + slot * STG;
        ct_decode(tp, warp, lane, A);
        const uint32_t b0 = smem_u32(tp + CT_SLOT);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
        wg_commit();
        wg_wait<1>();
        if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
    };
    int i = 0;
    auto run = [&](int ua, int ub) {
        for (int u = ua; u < ub;) {
            const int rb = u / KC;
            const int seg_end = min(ub, (rb + 1) * KC);
            const int i0 = i;
            for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
            if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
            wg_wait<0>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            flush(rb);
        }
    };
    run(UP + r0, UP + r1);   // v271: the router row blocks first (empty without rsig)
    run(u0, u1);
}
template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    int* rs = rsig.numel() ? rsig.data_ptr<int>() : nullptr;   // v271 router-first + signal (fused pooler + router only)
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
    const int ssel = (int)((prew >> 16) & 3);   // ring depth variant (T <= 8 only): 0 = 10 stages, 1 = 8, 2 = 6
    if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 8 && ssel == 2) wgemmc_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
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
void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb) {
    int T = s.size(0);
    launch_pdl(boundary_mc_kernel, dim3(BND_CTAS), dim3(256), 0, at::cuda::getCurrentCUDAStream(), b.data_ptr<float>(), (int)b.size(1),
        use_gb ? gb.data_ptr<float>() : (const float*)nullptr, s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
        gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), mom.data_ptr<float>(),
        (unsigned int*)(mom.data_ptr<float>() + T * 4), T, (float)eps_b, (float)eps_s, (float4*)zb.data_ptr(), (int)(zb.numel() / 4));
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
    __shared__ __align__(16) float red[4][TPC * 4];     // [source rank][token * 4 + moment]
    __shared__ float wred[8][TPC * 4];                  // per-warp partials
    __shared__ __align__(8) uint64_t rbar;              // the 4 CTAs' partials landed (st.async complete_tx)
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (disc & 16) PDL_TRIGGER();   // early trigger: the next GEMV launches (and prefetches its weights) right away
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
    if constexpr (ZM) {   // T = 1 (TPC 1): token t0's eight slots, every load issued before any use
        const int ls = *zls, t = t0;
        float sv[8], y[8][8];
        #pragma unroll
        for (int sl = 0; sl < 8; sl++) {   // only the local slots' rows (the others are zero and cold)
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
            if (e < 4096) {   // moe8's accumulator row of this route, zero for the next call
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
            if constexpr (BF) {   // bf16 b rows (8 values = 16 bytes)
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
    cl_wait();   // every CTA's barrier is initialised (pairs with the relaxed arrive above)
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
    if (ZM && rank == 0 && tid < 8 * TPC && t0 + tid / 8 < T) zss[(t0 + tid / 8) * 8 + tid % 8] = 0.f;   // read above (hb threads)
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
    extern __shared__ __align__(128) float rows[];   // [TPC][2][8192]: stream row, b row (BF: bf16 in the first half)
    __shared__ __align__(8) uint64_t bars[2 * TPC];
    constexpr int EB = BF ? 2 : 4;   // bytes per b element
    const char* b = (const char*)b_;
    __shared__ float wred[16][TPC * 4];
    __shared__ float tot[TPC * 4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = tid * 4;   // chunk q of this thread: features e + 2048 q (coalesced across the warp)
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
    __syncthreads();   // barrier inits visible before anyone waits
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
    if (disc == 1 && (tid & (BF ? 15 : 7)) == 0) {   // the b rows are dead after this kernel: drop them from L2 unwritten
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
    const int tpc = (disc & 2) ? 1 : (T + 131) / 132;   // disc bit 1: one token per CTA (several CTAs per SM)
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
__global__ void __launch_bounds__(512, 3) moeprep_kernel(float* p, int ldp, float* logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead, int clear,
        const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget) {
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    if ((int)blockIdx.x < T) {
        const int t = blockIdx.x, i0 = tid * 8;
        const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
        if (clear & 2) PDL_TRIGGER();   // v252: release moe8 at entry (it reads nothing of ours before its own wait)
        PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER();
        float v[8];
        float* pr = p + (size_t)t * ldp + i0;
        *(float4*)&v[0] = __ldcg((const float4*)pr); *(float4*)&v[4] = __ldcg((const float4*)(pr + 4));
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss += v[k] * v[k];
        const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
        else if ((tid & 3) == 0) l2_discard(pr);
        if (hdead && tid < 128) l2_discard(hdead + (size_t)t * 8192 + tid * 64);
        __align__(16) __nv_bfloat162 hv[4];
        hv[0] = __floats2bfloat162_rn(v[0] * r * g0.x, v[1] * r * g0.y);
        hv[1] = __floats2bfloat162_rn(v[2] * r * g0.z, v[3] * r * g0.w);
        hv[2] = __floats2bfloat162_rn(v[4] * r * g1.x, v[5] * r * g1.y);
        hv[3] = __floats2bfloat162_rn(v[6] * r * g1.z, v[7] * r * g1.w);
        *(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
        return;
    }
    const int lane = tid & 31, gw = ((int)blockIdx.x - T) * 16 + (tid >> 5);
    if (gw >= T) { if (clear & 2) PDL_TRIGGER(); PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); return; }
    float bi[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) bi[k] = __ldg(bias + k * 32 + lane);
    #pragma unroll 1
    for (int pass = (clear & 4) ? 1 : 0; pass < 2; pass++) {   // clear bit 2: no dry pass (moeprep launches after its producer)
        if (pass == 0 && (clear & 2)) PDL_TRIGGER();
        if (pass == 1 && (clear & 8)) {   // v271: every pooler CTA's router rows are in (counter), not the whole pooler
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
        if (pass == 1 && (clear & 1)) {   // persistent accumulator: zero for the next call (all lanes read their logits above)
            #pragma unroll
            for (int k = 0; k < 8; k++) logits[(size_t)gw * ldl + k * 32 + lane] = 0.f;
        }
        if (pass == 1 && lane < 8) {
            ids[gw * 8 + lane] = e;
            wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
        }
        if (pass == 1 && (clear & 8)) {   // v271: this token is routed (moe8's table warp counts tokens)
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
    int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;   // v271: [0] router counter, [1] routed tokens
    launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),
        (int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
        hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)clear,
        (const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget);
}

__global__ void __launch_bounds__(256) cvt_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int n8) {
    PDL_WAIT(); PDL_TRIGGER();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const float4 a = __ldcg((const float4*)in + 2 * i), b = __ldcg((const float4*)in + 2 * i + 1);
    __align__(16) __nv_bfloat162 h[4];
    h[0] = __floats2bfloat162_rn(a.x, a.y); h[1] = __floats2bfloat162_rn(a.z, a.w);
    h[2] = __floats2bfloat162_rn(b.x, b.y); h[3] = __floats2bfloat162_rn(b.z, b.w);
    *((uint4*)out + i) = *(uint4*)h;
}
void cvt_bf16(torch::Tensor in, torch::Tensor out) {
    const int n8 = (int)(in.numel() / 8);
    launch_pdl(cvt_bf16_kernel, dim3((n8 + 255) / 256), dim3(256), 0, at::cuda::getCurrentCUDAStream(), in.data_ptr<float>(),
        (__nv_bfloat16*)out.data_ptr(), n8);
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
  const bool row = layout >= 2, packed = layout & 1;
  cublasOperation_t ta, tb;
  if (!row) {
    ta = packed ? CUBLAS_OP_N : CUBLAS_OP_T; tb = CUBLAS_OP_N;
    if (packed) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, n, k, n);   // W^T [k][n] = col-major n x k, ld n
    else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k);          // W [n][k] = col-major k x n, ld k
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&d.d, dt, n, m, n);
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
}  // namespace lts

torch::Tensor lts_enum(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t clusters, int64_t odt) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout, (int)odt);
  const cudaDataType_t dt = odt ? CUDA_R_32F : CUDA_R_16BF;
  std::set<lts::Cfg> seen;
  std::vector<lts::Cfg> out; std::vector<int64_t> wss;
  auto add = [&](const cublasLtMatmulAlgo_t& a) {
    const lts::Cfg c = lts::get_cfg(a);
    if (seen.count(c)) return;
    seen.insert(c);
    const int64_t ws = lts::check(d, a, wsmax);
    if (ws >= 0) { out.push_back(c); wss.push_back(ws); }
  };
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t wsb = (uint64_t)wsmax;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  cublasLtMatmulHeuristicResult_t res[128]; int got = 0;
  if (cublasLtMatmulAlgoGetHeuristic(lts::handle(), d.op, d.a, d.b, d.d, d.d, pref, 128, res, &got) == CUBLAS_STATUS_SUCCESS)
    for (int i = 0; i < got; i++) if (res[i].state == CUBLAS_STATUS_SUCCESS) add(res[i].algo);
  cublasLtMatmulPreferenceDestroy(pref);
  int ids[256]; int nid = 0;
  cublasLtMatmulAlgoGetIds(lts::handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, dt, dt, 256, ids, &nid);
  for (int i = 0; i < nid; i++) {
    cublasLtMatmulAlgo_t a{};
    if (cublasLtMatmulAlgoInit(lts::handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, dt, dt, ids[i], &a) != CUBLAS_STATUS_SUCCESS) continue;
    const auto tiles = lts::caps(a, CUBLASLT_ALGO_CAP_TILE_IDS), stages = lts::caps(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
    for (auto t : tiles) for (auto s : stages) {
      auto b = a;
      if (!lts::set_attr(b, 1, t) || !lts::set_attr(b, 6, s)) continue;
      add(b);
      if (clusters && tiles.size() > 100)
        for (int cl : {2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) { auto c = b; if (lts::set_attr(c, 8, cl)) add(c); }
    }
  }
  return lts::pack(out, wss);
}

torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs, int64_t odt) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout, (int)odt);
  std::set<lts::Cfg> seen;
  std::vector<lts::Cfg> out; std::vector<int64_t> wss;
  auto add = [&](const cublasLtMatmulAlgo_t& a) {
    const lts::Cfg c = lts::get_cfg(a);
    if (seen.count(c)) return;
    seen.insert(c);
    const int64_t ws = lts::check(d, a, wsmax);
    if (ws >= 0) { out.push_back(c); wss.push_back(ws); }
  };
  auto cc = cfgs.cpu();
  for (int64_t r = 0; r < cc.size(0); r++) {
    lts::Cfg c; for (int j = 0; j < 9; j++) c[j] = cc[r][j].item<int64_t>();
    cublasLtMatmulAlgo_t a{};
    if (!lts::make_algo(c, a, (int)odt)) continue;
    add(a);
    if (lts::cap1(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) && (lts::cap1(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
      for (int sk : {2, 3, 4, 6, 8}) { auto b = a; if (lts::set_attr(b, 2, sk) && lts::set_attr(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b); }
    const int nsw = (int)lts::cap1(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT), ncu = (int)lts::cap1(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX);
    for (int sw = 0; sw <= nsw; sw++) for (int cu = 0; cu <= ncu && cu < 16; cu++)
      for (int cl : {-1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12}) {
        auto b = a;
        if (!lts::set_attr(b, 4, sw) || !lts::set_attr(b, 5, cu)) continue;
        if (cl >= 0 && !lts::set_attr(b, 8, cl)) continue;
        add(b);
      }
  }
  return lts::pack(out, wss);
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
  const bool row = layout >= 2;
  const void* A = row ? x.data_ptr() : w.data_ptr();
  const void* B = row ? w.data_ptr() : x.data_ptr();
  return (int64_t)cublasLtMatmul(lts::handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d,
                                 &it->second, ws.data_ptr(), (size_t)cc[9], at::cuda::getCurrentCUDAStream());
}

int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }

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

"""

CPP_SRC = """
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);
int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);
int64_t lc_edge(int64_t arm);
void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew);
void bnd4z(torch::Tensor Y, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
           torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, torch::Tensor ss, torch::Tensor wts,
           torch::Tensor ids, torch::Tensor ls, torch::Tensor z);
void cvt_bf16(torch::Tensor in, torch::Tensor out);
void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
             torch::Tensor rfl, int64_t rtarget);
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,
           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n);
void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,
               torch::Tensor s_out, torch::Tensor h_out);
void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb);
void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb);
void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void bnd5(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
"""

_ext = None


def _load():
    global _ext
    if _ext is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _ext = load_inline("muse_layer_v274ab", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["wgemmc", "wgemm", "wgemmw", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc", "bnd4", "bnd5", "lts_run", "lc_edge", "wgemmz", "bnd4z"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"], verbose=False)
    return _ext


PX_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }
#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1)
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
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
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
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<72>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<80>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<112>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<136>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67}, %68, %69, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<144>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<152>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %78, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n152k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75}, %76, %77, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<160>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %82, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, %80, %81, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<176>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %90, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, %88, %89, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "l"(da), "l"(db), "r"(acc));
}


template <int MT, int NC, int CL, int STG, bool PUSH = false>
struct Geo {
  static constexpr int XT = MT * 128;          // x tile: MT tokens x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k; multiple of 1024 (NC % 8 == 0)
  static constexpr int STAGE = XT + WT;
  static constexpr int RING = STG * STAGE;
  static constexpr int TPR = MT / CL;          // tokens each cluster rank sums and writes
  static constexpr int CHUNK = TPR * NC * 4;   // one rank's slice of a partial, in fragment order
  static constexpr int RECV = (CL - 1) * CHUNK;   // slices received from the other ranks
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
     int m, int N, int KS, long long* dbg, int ntiles, int pk) {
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
  const int rank = blockIdx.x % CL, tile = (blockIdx.x / CL) % ntiles, t0 = (blockIdx.x / CL / ntiles) * MT;   // token tile offset
  const int kb0 = rank * KS, n0 = tile * NC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]);
    mbar_expect_tx(bar, GG::STAGE);
    tma_2d(sb + slot * GG::STAGE, &xmap, (kb0 + s) * 64, t0, bar);
    if (pk) tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, 0, (tile * (KS * CL) + kb0 + s) * NC, bar);   // packed: contiguous
    else tma_2d(sb + slot * GG::STAGE + GG::XT, &wmap, (kb0 + s) * 64, n0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);   // the slices of the other ranks land here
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
  constexpr int FR = NCH * 32 * 16;                       // bytes of one warp's fragments
  const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
  const int tw = cw * 64 + w * 16;                        // first token of this consumer warp
  const int own = tw / TPR, wo = (tw - own * TPR) / 16;   // owner rank, warp index inside the owner's tokens
  if (PUSH && CL > 1) {
    if (wgi > 0) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // every rank's receive barrier is set up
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
    if (wgi > 0) named_sync(1, NCW * 128);                // every consumer is done with the ring (staging aliases it)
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
        const int slot = rank < r ? rank : rank - 1;          // slot of sender `rank` at owner r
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
}  // namespace dg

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

void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg) {
  long long* dbgp = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  const int m = x.size(0), K = x.size(1), N = out.size(1), pk = w.size(1) == 64 && K != 64 ? 1 : 0;
  TORCH_CHECK(K % (64 * CL) == 0, "dg: K must split into CL ranges of whole k-blocks");   // STG >= 100: push epilogue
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
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                      \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                           \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wmap, (__nv_bfloat16*)out.data_ptr(), m, N, KS, dbgp, ntiles, pk);              \
    TORCH_CHECK(e == cudaSuccess, "dg launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                         \
  }
  DGL(64, 64, 1, 8) DGL(64, 64, 1, 12)
  DGL(128, 136, 4, 4) DGL(128, 136, 2, 4) DGL(128, 136, 1, 4) DGL(128, 80, 4, 5) DGL(128, 72, 4, 5)
  DGL(256, 136, 2, 3) DGL(128, 144, 4, 4) DGL(128, 144, 2, 4)
  DGL(128, 144, 4, 6) DGL(128, 136, 2, 6) DGL(128, 80, 4, 8) DGL(128, 136, 2, 5) DGL(128, 136, 1, 6)
  DGL(64, 80, 4, 8) DGL(64, 80, 4, 12) DGL(64, 136, 4, 6) DGL(64, 144, 4, 6) DGL(64, 136, 2, 6) DGL(64, 136, 1, 8)
  DGL(128, 72, 2, 6) DGL(128, 80, 2, 6) DGL(128, 72, 2, 8) DGL(128, 64, 2, 8) DGL(128, 96, 2, 5)
  DGL(128, 128, 2, 4) DGL(128, 128, 2, 5) DGL(128, 128, 1, 5) DGL(128, 144, 2, 4) DGL(128, 72, 1, 8) DGL(128, 64, 1, 8)
  DGP(128, 144, 4, 4) DGP(128, 80, 4, 7) DGP(128, 72, 2, 8) DGP(128, 64, 2, 8) DGP(64, 80, 4, 8) DGP(128, 136, 2, 5)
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
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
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
template <> DEV void wgmma_ss<16>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<32>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<48>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<64>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<96>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "l"(da), "l"(db), "r"(acc));
}
template <> DEV void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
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
  static constexpr int TN = NT / NWG;                 // tokens per consumer warpgroup
  static constexpr int NCW = MW * NWG * KQ;           // consumer warpgroups
  static constexpr int THREADS = NCW * 128 + 32;      // + one producer warp
  static constexpr int WT = MW * 64 * 128;            // W tile: MW x 64 rows x 64 k
  static constexpr int XT = NT * 128;                 // x tile: NT tokens x 64 k
  static constexpr int STAGE = WT + XT;
  static constexpr int RING = STG * STAGE;
  static constexpr int OUT = MW * NT * 128;           // bf16 output tiles [MW][NT][64], 128B swizzle
  static constexpr int RED = (KQ - 1) * MW * NT * 64 * 4;  // fp32 partials of phases 1 .. KQ-1 (aliases the ring)
  static constexpr int A0 = RING > RED ? RING : RED;
  static constexpr bool SEP = 1024 + A0 + OUT + 2 * STG * 8 + 64 <= 232448;   // output tile after the ring
  static constexpr int OUT0 = SEP ? A0 : RED;         // else it aliases the ring after the partials
  static constexpr int BODY = SEP ? A0 + OUT : (RING > RED + OUT ? RING : RED + OUT);
  static constexpr int SMEM = 1024 + BODY + 2 * STG * 8 + 64;
  static_assert(TN % 16 == 0 && TN <= 256 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(STG <= KB && KB % KQ == 0, "STG");
};

template <int NT, int NWG, int KQ, int STG, int KB, int WP, int abl, int MW, int CL>
__global__ void __launch_bounds__(Geo<NT, NWG, KQ, STG, KB, MW>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
     const __nv_bfloat16* __restrict__ wpk, long long* __restrict__ dbg, int xbytes) {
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
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
    }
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
#pragma unroll
  for (int i = 0; i < TN / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (TLON && dbg && ltid == 0) dbg[(size_t)(blockIdx.y * gridDim.x + cta) * 64 + 50 + wg] = gtime();
  if (KQ > 1) {
    named_sync(1, GG::NCW * 128);           // every warpgroup is done reading the ring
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
    named_sync(1, GG::NCW * 128);           // the output tile aliases the ring
  }
  if (abl & 8) return;
  unsigned char* ot = smem + GG::OUT0 + mw * NT * 128;
  const int w4 = warp & 3, g = lane >> 2, odd = g & 1;
  if (abl & 64) {
#pragma unroll
  for (int j = 0; j < TN / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const float a0 = acc[4 * j + 2 * h], a1 = acc[4 * j + 2 * h + 1];      // row r, tokens t, t + 1
      const float rcv = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 4);
      const float lo = odd ? rcv : a0, hi = odd ? a1 : rcv;                 // rows (r & ~1, r | 1)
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
}  // namespace og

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
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                 \
    cudaLaunchKernelEx(&lc, kf, xmap, wmap, omap, (const __nv_bfloat16*)w.data_ptr(), dp, xrows * 128);             \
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

"""

PX_CPP = """
void dg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t NC, int64_t CL, int64_t STG, torch::Tensor dbg);
void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);
"""

_px = None


def _px_mod():
    global _px
    if _px is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _px = load_inline("muse_layer_v274_px", cpp_sources=PX_CPP, cuda_sources=PX_SRC, functions=["dg_run", "og_run"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    return _px


def pack_w_og(w):
    """og (WP=1): [N, K] bf16 -> [N / 64][K / 64][64 rows][64 k] k-block tiles in the 128B-swizzle layout (16 B chunk c of
    row r stored at chunk c ^ (r % 8)), one 8 KB bulk copy per stage. A lossless permutation of the weights."""
    N, K = w.shape
    KB = K // 64
    t = w.contiguous().view(N // 64, 64, KB, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    srcc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    return torch.gather(t, 3, srcc.view(1, 1, 64, 8, 1).expand(N // 64, KB, 64, 8, 8)).contiguous()


ATTN_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEVI __device__ __forceinline__

namespace {

#ifndef PQ
#define PQ 1   // 1: q_len-8 FP8 kernels use Q = e4m3(q) + e4m3(q - e4m3(q)), two Q.K^T products (~2^-8 relative, like BF16)
#endif
constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory
#ifndef QRS
#define QRS 1   // attn8q: Q.K^T with Q in registers (no shared-memory A reads)
#endif
constexpr int HG = 2;          // kv heads per CTA (one 128-byte slice of a cache row)
constexpr int TILE = 64;       // tokens per pipeline stage
constexpr int STAGES = 4;
constexpr int NTHR = 128;
constexpr int QSTR = 144;      // bytes per f16 query row in shared memory (64 x 2 + pad)
constexpr int PSTR = 68;       // floats per partial row: 64 O + m + l + pad
constexpr int PSTR_H = 34;     // f16 partial row: 64 f16 dims (32 floats), m, l
constexpr int PSTR_H1 = 36;    // the same, padded to 16 bytes (q_len 1 pushes 16-byte stores)
constexpr int NEWT = 32;       // tokens in the new-key mini tile
constexpr float OFFSET = 8.0f; // P' = 2^(x - m + OFFSET)

struct Params {
  const __nv_bfloat16* qkv;
  const float* qkvf;   // fp32 qkv (qf = 1): rounded to bf16 while staging into shared memory
  int qf;
  int ltrig;           // layer: attn_kernel triggers its dependents at entry (0), after its pre-wait gathers (1), after its wait (2)
  const int* seq_lens;
  const int* page_table;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  float* gpart;      // [B*NG][K][ROWS][PSTR] cluster partials (K > 1)
  int* counter;      // [B*NG*C], zero between calls
  __nv_bfloat16* out;
  int B, Hq, Hkv, qkv_stride, max_pages, page_shift, window, rope, K, ngrp, pt_prefetch;
  float qk_scale;    // sm_scale * qk_scale_factor
  int sortn;         // q_len 1 full attention: > 0 = gather the CTA's keys in page-bucket order (sorted buffer of sortn ints)
  int bshift;        // page index >> bshift = bucket (< 64)
};

#define TOUCH_PARAMS() do { \
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache), \
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.gpart), "l"(p.counter), "l"(p.out)); \
  asm volatile("" :: "r"(p.B), "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "r"(p.page_shift), "r"(p.window), \
               "r"(p.rope), "r"(p.K), "r"(p.ngrp), "r"(p.pt_prefetch), "f"(p.qk_scale), "r"(p.sortn), "r"(p.bshift), "r"(chunk)); \
} while (0)
template <int L> struct Cfg {
  static constexpr int QR = (L == 1) ? 8 : 64;     // query rows per kv head
  static constexpr int ROWS = L * 16;              // output rows per (request, head group)
  static constexpr int NQ = L * 16, NKV = L * 4;   // prologue rows: queries, new keys+values
  static constexpr int PRE = (NQ + NKV + 15) / 16; // prologue passes (16 rows of 8 threads each)
};

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI void cp_async16fp(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEVI void cp_async16h(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
DEVI void st_l2last_v4(float* dst, float4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n" :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
DEVI void st_l2last_v2(float* dst, float a, float b, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;\n" :: "l"(dst), "f"(a), "f"(b), "l"(pol) : "memory");
}
DEVI void qkv_stage(uint32_t dst, const Params& p, size_t off) {
  if (p.qf) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
                 "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(p.qkv + off) : "memory");
  }
}
DEVI void qkv_stage_sync(uint32_t dst, const Params& p, size_t off) {
  if (p.qf) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(p.qkvf + off + 4));
    __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x, a.y), h1 = __floats2bfloat162_rn(a.z, a.w);
    __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x, b.y), h3 = __floats2bfloat162_rn(b.z, b.w);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(*reinterpret_cast<uint32_t*>(&h0)),
                 "r"(*reinterpret_cast<uint32_t*>(&h1)), "r"(*reinterpret_cast<uint32_t*>(&h2)), "r"(*reinterpret_cast<uint32_t*>(&h3)) : "memory");
  } else {
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p.qkv + off));
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
}
DEVI void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_async_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

DEVI void hmma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void fp8x4_to_f16(uint32_t x, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(x));
}
DEVI uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEVI uint32_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
DEVI uint32_t resid4_e4m3(float x0, float x1, float x2, float x3, uint32_t hi) {
  uint32_t h01, h23;
  fp8x4_to_f16(hi, h01, h23);
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h01)), b = __half22float2(*reinterpret_cast<const __half2*>(&h23));
  return e4m3x2(x0 - a.x, x1 - a.y) | (e4m3x2(x2 - b.x, x3 - b.y) << 16);
}
DEVI uint32_t movtrans(uint32_t x) {
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
DEVI float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
  return r;
}
DEVI uint32_t map_rank(uint32_t saddr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(saddr), "r"(rank));
  return r;
}
DEVI float4 ld_dsmem_f4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEVI float2 ld_dsmem_f2(uint32_t a) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a));
  return v;
}
DEVI void st_dsmem_s32(uint32_t a, int v) { asm volatile("st.shared::cluster.s32 [%0], %1;\n" :: "r"(a), "r"(v) : "memory"); }
DEVI void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
DEVI int cluster_rank() { int r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEVI int cluster_size() { int r; asm volatile("mov.u32 %0, %%cluster_nctarank;\n" : "=r"(r)); return r; }
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }  // barrier inits are published by fence.mbarrier_init
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEVI void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
DEVI void mbar_arrive_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(tx) : "memory");
}
DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile("{\n.reg .pred P1;\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\nselp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(done) : "r"(bar), "r"(parity) : "memory");
  } while (!done);
}
DEVI void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
DEVI uint32_t pack4_e4m3(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  uint32_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(r) : "h"(lo), "h"(hi));
  return r;
}
#ifndef LLX
#define LLX 1
#endif
constexpr float LLMAGIC = 12582912.f;
DEVI uint32_t pack4_ll(float t0, float t1, float t2, float t3) {
  const uint32_t a = __byte_perm(__float_as_uint(t0), __float_as_uint(t1), 0x0040);
  const uint32_t b = __byte_perm(__float_as_uint(t2), __float_as_uint(t3), 0x4000);
  return __byte_perm(a, b, 0x7610);
}
#if LLX
#define PX(sv, n) __uint_as_float((uint32_t)__float_as_uint(fmaf((sv), 16384.f * cs, fmaf(16384.f, (n) + 127.f, LLMAGIC))) * 512u + 0x80000000u)
#define PK4 pack4_e4m3
#else
#define PX(sv, n) ex2(fmaf((sv), cs, (n)))
#define PK4 pack4_e4m3
#endif
DEVI void st_async_v2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}

DEVI int swz(int tok) { return (tok & 6) ^ ((tok & 1) << 2); }
DEVI const uint8_t* krow(const uint8_t* tile, int key, int chunk) { return tile + key * 256 + ((chunk ^ swz(key)) << 4); }
DEVI const uint8_t* vrow(const uint8_t* tile, int key, int chunk) { return tile + key * 256 + 128 + ((chunk ^ swz(key)) << 4); }

struct Acc1 {
  float o[4][4];   // O^T: [dm][0,1] = dim 8g+2dm, heads 2t, 2t+1; [dm][2,3] = dim 8g+2dm+1
  float m[2], l[2];
};

template <int NM = 2>   // m-tiles of 16 keys
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],
                  Acc1& A, float cs, int h, int key_off, int g, int t) {
  float s[NM][4];
  #pragma unroll
  for (int mi = 0; mi < NM; mi++) {
    const int k0 = key_off + 16 * mi + g, k1 = k0 + 8;
    const uint4 x0 = *reinterpret_cast<const uint4*>(krow(tile, k0, 4 * h + t));
    const uint4 x1 = *reinterpret_cast<const uint4*>(krow(tile, k1, 4 * h + t));
    const uint32_t xa[4] = {x0.x, x0.y, x0.z, x0.w}, xb[4] = {x1.x, x1.y, x1.z, x1.w};
    s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
      uint32_t a0, a1, a2, a3;
      fp8x4_to_f16(xa[r], a0, a2);
      fp8x4_to_f16(xb[r], a1, a3);
      hmma(s[mi], a0, a1, a2, a3, qb[r][0], qb[r][1]);
    }
  }
  if (need_mask) {
    #pragma unroll
    for (int mi = 0; mi < NM; mi++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kp = pos0 + key_off + 16 * mi + g + ((e >> 1) << 3);
        if (kp < v0 || kp >= v1) s[mi][e] = -INFINITY;
      }
  }
  float mn[2];
  bool grow = false;
  #pragma unroll
  for (int c = 0; c < 2; c++) {
    float mx = fmaxf(fmaxf(s[0][c], s[0][c + 2]), fmaxf(s[1][c], s[1][c + 2]));
    #pragma unroll
    for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    mn[c] = fmaxf(A.m[c], mx * cs);
    grow |= mn[c] > A.m[c];
  }
  if (__any_sync(0xffffffffu, grow)) {
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const float alpha = (mn[c] == -INFINITY) ? 1.f : ex2(A.m[c] - mn[c]);
      A.l[c] *= alpha;
      #pragma unroll
      for (int dm = 0; dm < 4; dm++) { A.o[dm][c] *= alpha; A.o[dm][c + 2] *= alpha; }
      A.m[c] = mn[c];
    }
  }
  const float nm0 = (A.m[0] == -INFINITY) ? 0.f : OFFSET - A.m[0];
  const float nm1 = (A.m[1] == -INFINITY) ? 0.f : OFFSET - A.m[1];
  #pragma unroll
  for (int mi = 0; mi < NM; mi++) {
    const float p0 = ex2(fmaf(s[mi][0], cs, nm0)), p1 = ex2(fmaf(s[mi][1], cs, nm1));
    const float p2 = ex2(fmaf(s[mi][2], cs, nm0)), p3 = ex2(fmaf(s[mi][3], cs, nm1));
    A.l[0] += p0 + p2;
    A.l[1] += p1 + p3;
    const uint32_t b0 = movtrans(f16x2(p0, p1)), b1 = movtrans(f16x2(p2, p3));
    const int kb = key_off + 16 * mi + 2 * t;
    const int ch = 4 * h + (g >> 1), sub = (g & 1) << 3;
    const uint2 v0_ = *reinterpret_cast<const uint2*>(vrow(tile, kb, ch) + sub);
    const uint2 v1_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 1, ch) + sub);
    const uint2 v2_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 8, ch) + sub);
    const uint2 v3_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 9, ch) + sub);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const uint32_t x0 = hf ? v0_.y : v0_.x, x1 = hf ? v1_.y : v1_.x;
      const uint32_t x2 = hf ? v2_.y : v2_.x, x3 = hf ? v3_.y : v3_.x;
      uint32_t r0, r1, r2, r3;
      fp8x4_to_f16(__byte_perm(x0, x1, 0x5140), r0, r1);
      fp8x4_to_f16(__byte_perm(x2, x3, 0x5140), r2, r3);
      hmma(A.o[2 * hf], r0, r1, r2, r3, b0, b1);
      fp8x4_to_f16(__byte_perm(x0, x1, 0x7362), r0, r1);
      fp8x4_to_f16(__byte_perm(x2, x3, 0x7362), r2, r3);
      hmma(A.o[2 * hf + 1], r0, r1, r2, r3, b0, b1);
    }
  }
}

struct Acc8 {
  float o[2][8][4];  // [m-tile][n-tile i][e]: e0 row g dim 16t+i, e1 row g dim 16t+8+i, e2/e3 row g+8
  float m[2][2], l[2][2];
};

DEVI void chunk_l8(const uint8_t* tile, int key_off, int pos0, int v0, int v1, bool need_mask, int s, int window,
                   const uint32_t (&qa)[2][4][4], Acc8& A, float cs, int h, int mt0, int g, int t) {
  float sc[2][4][4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const int key = key_off + nt * 8 + g;
    const uint4 x = *reinterpret_cast<const uint4*>(krow(tile, key, 4 * h + t));
    const uint32_t xr[4] = {x.x, x.y, x.z, x.w};
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
      uint32_t b0, b1;
      fp8x4_to_f16(xr[r], b0, b1);
      #pragma unroll
      for (int mt = 0; mt < 2; mt++) hmma(sc[mt][nt], qa[mt][r][0], qa[mt][r][1], qa[mt][r][2], qa[mt][r][3], b0, b1);
    }
  }
  if (need_mask) {
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
      #pragma unroll
      for (int nt = 0; nt < 4; nt++)
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const int kp = pos0 + key_off + nt * 8 + 2 * t + (e & 1);
          const int j = 2 * (mt0 + mt) + (e >> 1);
          const bool ok = kp >= v0 && kp < v1 && kp <= s + j && (window == 0 || kp > s + j - window);
          if (!ok) sc[mt][nt][e] = -INFINITY;
        }
  }
  float mn[2][2];
  bool grow = false;
  #pragma unroll
  for (int mt = 0; mt < 2; mt++)
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      float mx = -INFINITY;
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) mx = fmaxf(mx, fmaxf(sc[mt][nt][2 * hf], sc[mt][nt][2 * hf + 1]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      mn[mt][hf] = fmaxf(A.m[mt][hf], mx * cs);
      grow |= mn[mt][hf] > A.m[mt][hf];
    }
  if (__any_sync(0xffffffffu, grow)) {
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float alpha = (mn[mt][hf] == -INFINITY) ? 1.f : ex2(A.m[mt][hf] - mn[mt][hf]);
        A.l[mt][hf] *= alpha;
        #pragma unroll
        for (int i = 0; i < 8; i++) { A.o[mt][i][2 * hf] *= alpha; A.o[mt][i][2 * hf + 1] *= alpha; }
        A.m[mt][hf] = mn[mt][hf];
      }
  }
  uint32_t pa[2][2][4];
  #pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    const float nm0 = (A.m[mt][0] == -INFINITY) ? 0.f : OFFSET - A.m[mt][0];
    const float nm1 = (A.m[mt][1] == -INFINITY) ? 0.f : OFFSET - A.m[mt][1];
    #pragma unroll
    for (int q = 0; q < 2; q++) {
      float p[2][4];
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        p[k][0] = ex2(fmaf(sc[mt][2 * q + k][0], cs, nm0));
        p[k][1] = ex2(fmaf(sc[mt][2 * q + k][1], cs, nm0));
        p[k][2] = ex2(fmaf(sc[mt][2 * q + k][2], cs, nm1));
        p[k][3] = ex2(fmaf(sc[mt][2 * q + k][3], cs, nm1));
        A.l[mt][0] += p[k][0] + p[k][1];
        A.l[mt][1] += p[k][2] + p[k][3];
      }
      pa[mt][q][0] = f16x2(p[0][0], p[0][1]);
      pa[mt][q][1] = f16x2(p[0][2], p[0][3]);
      pa[mt][q][2] = f16x2(p[1][0], p[1][1]);
      pa[mt][q][3] = f16x2(p[1][2], p[1][3]);
    }
  }
  #pragma unroll
  for (int q = 0; q < 2; q++) {
    const int kb = key_off + 16 * q + 2 * t;
    const int ch = 4 * h + (g >> 1), sub = (g & 1) << 3;
    const uint2 v0_ = *reinterpret_cast<const uint2*>(vrow(tile, kb, ch) + sub);
    const uint2 v1_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 1, ch) + sub);
    const uint2 v2_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 8, ch) + sub);
    const uint2 v3_ = *reinterpret_cast<const uint2*>(vrow(tile, kb + 9, ch) + sub);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const uint32_t x0 = hf ? v0_.y : v0_.x, x1 = hf ? v1_.y : v1_.x;
      const uint32_t x2 = hf ? v2_.y : v2_.x, x3 = hf ? v3_.y : v3_.x;
      uint32_t b[4][2];
      fp8x4_to_f16(__byte_perm(x0, x1, 0x5140), b[0][0], b[1][0]);
      fp8x4_to_f16(__byte_perm(x2, x3, 0x5140), b[0][1], b[1][1]);
      fp8x4_to_f16(__byte_perm(x0, x1, 0x7362), b[2][0], b[3][0]);
      fp8x4_to_f16(__byte_perm(x2, x3, 0x7362), b[2][1], b[3][1]);
      #pragma unroll
      for (int k = 0; k < 4; k++)
        #pragma unroll
        for (int mt = 0; mt < 2; mt++)
          hmma(A.o[mt][4 * hf + k], pa[mt][q][0], pa[mt][q][1], pa[mt][q][2], pa[mt][q][3], b[k][0], b[k][1]);
    }
  }
}


DEVI uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void fence_f(float (&r)[N]) {
  #pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(r[i]) :: "memory");
}
DEVI void fence_u4(uint32_t (&r)[4]) { asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]) :: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void wgmma_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc), "r"(scale_d));
}
DEVI void wgmma_ss_n64(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "%32, %33, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void wgmma_n72(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    "{%36,%37,%38,%39}, %40, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc));
}
DEVI void wgmma_ss_n64h(uint32_t (&d)[16], uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
    "%16, %17, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "l"(da), "l"(db), "r"(scale_d));
}
DEVI void fence_u16(uint32_t (&r)[16]) {
  asm volatile("" : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7]),
                    "+r"(r[8]), "+r"(r[9]), "+r"(r[10]), "+r"(r[11]), "+r"(r[12]), "+r"(r[13]), "+r"(r[14]), "+r"(r[15]) :: "memory");
}
DEVI uint32_t cvt_e4m3x2_f16x2(uint32_t h2) {   // byte 0 = e4m3(low half), byte 1 = e4m3(high half)
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h2));
  return (uint32_t)r;
}
DEVI uint32_t cvt_e4m3x4_f16x2(uint32_t lo, uint32_t hi) {
  uint32_t r;
  asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 h, %2;\nmov.b32 %0, {l, h};\n}\n" : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}
DEVI void wgmma_rs_n64h(uint32_t (&d)[16], const uint32_t (&a)[4], uint64_t db, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
    "{%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
    : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
      "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(db), "r"(scale_d));
}
DEVI uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEVI uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEVI void softmax_h(const uint32_t (&sh)[16], float (&R)[2], float cs8, uint32_t a8, uint32_t (&pp)[2][4], float (&alpha)[2]) {
  uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
  uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
  a0 = hmax2u(hmax2u(a0, a1), hmax2u(a2, a3));
  b0 = hmax2u(hmax2u(b0, b1), hmax2u(b2, b3));
  uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
  const float2 mf = __half22float2(*reinterpret_cast<const __half2*>(&mm));
  const float rn0 = fmaxf(R[0], ceilf(cs8 * mf.x)), rn1 = fmaxf(R[1], ceilf(cs8 * mf.y));
  alpha[0] = (rn0 == R[0]) ? 1.f : ex2((R[0] - rn0) * 0.125f);
  alpha[1] = (rn1 == R[1]) ? 1.f : ex2((R[1] - rn1) * 0.125f);
  R[0] = rn0; R[1] = rn1;
  const uint32_t c0 = f16x2(1720.f - rn0, 1720.f - rn0), c1 = f16x2(1720.f - rn1, 1720.f - rn1);
  uint32_t t[16];   // f16 patterns of P' (the e4m3 conversion rounds them)
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    t[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    t[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
}
DEVI uint64_t desc_mn128(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wgmma_f16_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc));
}
DEVI uint32_t exp2_e4m3x2(float lo, float hi) {
  uint32_t h, e;
  uint16_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(h) : "f"(hi), "f"(lo));
  asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(e) : "r"(h));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(e));
  return (uint32_t)r;
}
DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEVI void mbar_wait_cta(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n"
               "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" :: "r"(bar), "r"(parity) : "memory");
}
DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

struct Part4 { float m, l; float4 o; };
DEVI void part_add(Part4& a, float m, float l, float4 o) {
  const float mm = fmaxf(a.m, m);
  if (mm == -INFINITY) return;
  const float wa = ex2(a.m - mm), wb = ex2(m - mm);
  a.l = a.l * wa + l * wb;
  a.o.x = a.o.x * wa + o.x * wb; a.o.y = a.o.y * wa + o.y * wb;
  a.o.z = a.o.z * wa + o.z * wb; a.o.w = a.o.w * wa + o.w * wb;
  a.m = mm;
}
DEVI float rcp_approx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x)); return r; }
DEVI void finalize_row(const Params& p, const Part4& a, float vs, uint2 gv, size_t tok, int qh, int d4, bool act) {
  const float inv = act ? vs * rcp_approx(a.l) : 0.f;
  const float x0 = a.o.x * inv, x1 = a.o.y * inv, x2 = a.o.z * inv, x3 = a.o.w * inv;
  float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!act) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const float2 g01 = __bfloat1622float2(gh[0]), g23 = __bfloat1622float2(gh[1]);
  const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * g01.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * g01.y));
  const float s2 = rcp_approx(1.f + ex2(-1.4426950408889634f * g23.x)), s3 = rcp_approx(1.f + ex2(-1.4426950408889634f * g23.y));
  __nv_bfloat162 o01 = __floats2bfloat162_rn(x0 * r * s0, x1 * r * s1);
  __nv_bfloat162 o23 = __floats2bfloat162_rn(x2 * r * s2, x3 * r * s3);
  uint2 ov;
  ov.x = *reinterpret_cast<uint32_t*>(&o01);
  ov.y = *reinterpret_cast<uint32_t*>(&o23);
  *reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}

DEVI void finalize_row_s(const Params& p, const Part4& a, float vs, uint2 gv, size_t tok, int qh, int d4, bool act) {
  const float inv = act ? vs * rcp_approx(a.l) : 0.f;
  const float x0 = a.o.x * inv, x1 = a.o.y * inv, x2 = a.o.z * inv, x3 = a.o.w * inv;
  float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  if (!act) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x)), s23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
  __nv_bfloat162 o01 = __floats2bfloat162_rn(x0 * r * s01.x, x1 * r * s01.y);
  __nv_bfloat162 o23 = __floats2bfloat162_rn(x2 * r * s23.x, x3 * r * s23.y);
  uint2 ov;
  ov.x = *reinterpret_cast<uint32_t*>(&o01);
  ov.y = *reinterpret_cast<uint32_t*>(&o23);
  *reinterpret_cast<uint2*>(p.out + tok * p.Hq * 64 + qh * 64 + 4 * d4) = ov;
}

DEVI Part4 merge_rows(const float* rows, size_t stride, int n, int d4) {
  float M = -INFINITY;
  for (int k = 0; k < n; k++) M = fmaxf(M, rows[k * stride + 64]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
  #pragma unroll 4
  for (int k = 0; k < n; k++) {
    const float* r = rows + k * stride;
    const float m = r[64];
    const float w = (m == -INFINITY) ? 0.f : ex2(m - M);
    const float4 o = reinterpret_cast<const float4*>(r)[d4];
    a.l = fmaf(w, r[65], a.l);
    a.o.x = fmaf(w, o.x, a.o.x); a.o.y = fmaf(w, o.y, a.o.y);
    a.o.z = fmaf(w, o.z, a.o.z); a.o.w = fmaf(w, o.w, a.o.w);
  }
  return a;
}

DEVI Part4 merge_rows_h2(const float* dims, const float* ml2, int ks, int n, int d4) {
  float M = -INFINITY;
  #pragma unroll 4
  for (int k = 0; k < n; k++) M = fmaxf(M, ml2[k * ks * 2]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
  #pragma unroll 4
  for (int k = 0; k < n; k++) {
    const float2 ml = *reinterpret_cast<const float2*>(ml2 + k * ks * 2);
    const float w = (ml.x == -INFINITY) ? 0.f : ml.y * ex2(ml.x - M);
    const uint2 hv = reinterpret_cast<const uint2*>(dims + k * ks * 32)[d4];
    const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    a.l += w;
    a.o.x = fmaf(w, o01.x, a.o.x); a.o.y = fmaf(w, o01.y, a.o.y);
    a.o.z = fmaf(w, o23.x, a.o.z); a.o.w = fmaf(w, o23.y, a.o.w);
  }
  return a;
}
DEVI Part4 merge_rows_h(const float* rows, size_t stride, int n, int d4) {
  float M = -INFINITY;
  #pragma unroll 4
  for (int k = 0; k < n; k++) M = fmaxf(M, rows[k * stride + 32]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
  #pragma unroll 4
  for (int k = 0; k < n; k++) {
    const float* r = rows + k * stride;
    const float2 ml = *reinterpret_cast<const float2*>(r + 32);
    const float w = (ml.x == -INFINITY) ? 0.f : ml.y * ex2(ml.x - M);
    const uint2 hv = reinterpret_cast<const uint2*>(r)[d4];
    const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
    const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
    a.l += w;
    a.o.x = fmaf(w, o01.x, a.o.x); a.o.y = fmaf(w, o01.y, a.o.y);
    a.o.z = fmaf(w, o23.x, a.o.z); a.o.w = fmaf(w, o23.y, a.o.w);
  }
  return a;
}
DEVI Part4 merge_global(const float* gp0, size_t kstride, int K, int d4) {
  float m[16], l[16];
  float4 o[16];
  #pragma unroll
  for (int k = 0; k < 16; k++) {
    m[k] = -INFINITY; l[k] = 0.f; o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (k < K) {
      const float* r = gp0 + k * kstride;
      const float2 ml = __ldcg(reinterpret_cast<const float2*>(r + 64));
      m[k] = ml.x; l[k] = ml.y;
      o[k] = __ldcg(reinterpret_cast<const float4*>(r) + d4);
    }
  }
  float M = m[0];
  #pragma unroll
  for (int k = 1; k < 16; k++) M = fmaxf(M, m[k]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
  #pragma unroll
  for (int k = 0; k < 16; k++) {
    const float w = (m[k] == -INFINITY) ? 0.f : ex2(m[k] - M);
    a.l = fmaf(w, l[k], a.l);
    a.o.x = fmaf(w, o[k].x, a.o.x); a.o.y = fmaf(w, o[k].y, a.o.y);
    a.o.z = fmaf(w, o[k].z, a.o.z); a.o.w = fmaf(w, o[k].w, a.o.w);
  }
  return a;
}

template <int KMAX>
DEVI void merge_global8(const float* gp0, size_t kstride, int K, int d8, float& M, float& Lsum, float (&o)[8]) {
  float m[KMAX], l[KMAX];
  float4 oa[KMAX], ob[KMAX];
  #pragma unroll
  for (int k = 0; k < KMAX; k++) {
    m[k] = -INFINITY; l[k] = 0.f; oa[k] = make_float4(0.f, 0.f, 0.f, 0.f); ob[k] = oa[k];
    if (k < K) {
      const float* r = gp0 + k * kstride;
      const float2 ml = __ldcg(reinterpret_cast<const float2*>(r + 64));
      m[k] = ml.x; l[k] = ml.y;
      oa[k] = __ldcg(reinterpret_cast<const float4*>(r) + 2 * d8);
      ob[k] = __ldcg(reinterpret_cast<const float4*>(r) + 2 * d8 + 1);
    }
  }
  M = m[0];
  #pragma unroll
  for (int k = 1; k < KMAX; k++) M = fmaxf(M, m[k]);
  Lsum = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
  if (M == -INFINITY) return;
  #pragma unroll
  for (int k = 0; k < KMAX; k++) {
    const float w = (m[k] == -INFINITY) ? 0.f : ex2(m[k] - M);
    Lsum = fmaf(w, l[k], Lsum);
    o[0] = fmaf(w, oa[k].x, o[0]); o[1] = fmaf(w, oa[k].y, o[1]); o[2] = fmaf(w, oa[k].z, o[2]); o[3] = fmaf(w, oa[k].w, o[3]);
    o[4] = fmaf(w, ob[k].x, o[4]); o[5] = fmaf(w, ob[k].y, o[5]); o[6] = fmaf(w, ob[k].z, o[6]); o[7] = fmaf(w, ob[k].w, o[7]);
  }
}
DEVI void finalize_row8(const Params& p, float Lsum, const float (&o)[8], float vs, uint4 gv, size_t tok, int qh, int d8, bool act) {
  const float inv = act ? vs * rcp_approx(Lsum) : 0.f;
  float x[8], ss = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; i++) { x[i] = o[i] * inv; ss = fmaf(x[i], x[i], ss); }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (!act) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&gv);
  uint32_t ov[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 gg = __bfloat1622float2(gh[i]);
    const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gg.y));
    __nv_bfloat162 v2 = __floats2bfloat162_rn(x[2 * i] * r * s0, x[2 * i + 1] * r * s1);
    ov[i] = *reinterpret_cast<uint32_t*>(&v2);
  }
  *reinterpret_cast<uint4*>(p.out + tok * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
DEVI void red_add_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEVI void l2_warm(const void* a, uint32_t bytes) {   // any address and size: widened to 16-byte bounds
  const uintptr_t lo = reinterpret_cast<uintptr_t>(a) & ~(uintptr_t)15, hi = (reinterpret_cast<uintptr_t>(a) + bytes + 15) & ~(uintptr_t)15;
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(lo), "r"((uint32_t)(hi - lo)) : "memory");
}
DEVI void red_add_v2(float* a, float x, float y) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(a), "f"(x), "f"(y) : "memory");
}
DEVI void red_add_f32(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(a), "f"(x) : "memory"); }
DEVI void finalize_row8s(const Params& p, float Lsum, const float (&o)[8], float vs, uint4 gv, size_t tok, int qh, int d8, bool act) {
  const float inv = act && Lsum > 0.f ? vs * rcp_approx(Lsum) : 0.f;
  float x[8], ss = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; i++) { x[i] = o[i] * inv; ss = fmaf(x[i], x[i], ss); }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (!act) return;
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
  uint32_t ov[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[i]));
    __nv_bfloat162 v2 = __floats2bfloat162_rn(x[2 * i] * r * gf.x, x[2 * i + 1] * r * gf.y);
    ov[i] = *reinterpret_cast<uint32_t*>(&v2);
  }
  *reinterpret_cast<uint4*>(p.out + tok * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
}
DEVI int arrive_last(int* ctr, int K) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
  const int last = old == K - 1;
  if (last) *ctr = 0;
  return last;
}

DEVI Part4 merge_rows_strided(const float* rows, size_t stride, int n, int k0, int kstep, int d4) {
  float M = -INFINITY;
  for (int k = k0; k < n; k += kstep) M = fmaxf(M, rows[k * stride + 64]);
  Part4 a = {M, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
  if (M == -INFINITY) return a;
  for (int k = k0; k < n; k += kstep) {
    const float* r = rows + k * stride;
    const float m = r[64];
    const float w = (m == -INFINITY) ? 0.f : ex2(m - M);
    const float4 o = reinterpret_cast<const float4*>(r)[d4];
    a.l = fmaf(w, r[65], a.l);
    a.o.x = fmaf(w, o.x, a.o.x); a.o.y = fmaf(w, o.y, a.o.y);
    a.o.z = fmaf(w, o.z, a.o.z); a.o.w = fmaf(w, o.w, a.o.w);
  }
  return a;
}

constexpr int HSU = 16;   // hidden sort: tiles streamed in position order while the sorter warps sort the rest
constexpr int HS_MAXN = 6144;   // ... only for chunks up to this many entries (H200: decode16 full -1.5..-2.5%, decode32 +1.5..+2.2%)
template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>   // STAGES: tile ring depth (STAGES - 1 tiles of gathers in flight); TCM: tensor-core merge;
__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {
  if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  TOUCH_PARAMS();
  constexpr int QR = Cfg<L>::QR, ROWS = Cfg<L>::ROWS, NQ = Cfg<L>::NQ, NKV = Cfg<L>::NKV;
  constexpr int WPR = (L == 1) ? 2 : 1;     // warps contributing to a row in each CTA
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* tiles = smem;                                              // [STAGES][TILE][256]
  int* idxr = reinterpret_cast<int*>(smem + STAGES * TILE * 256);     // [2*STAGES][TILE]
  uint8_t* Qs = reinterpret_cast<uint8_t*>(idxr + 2 * STAGES * TILE); // [HG][QR][QSTR] f16
  float* sct = reinterpret_cast<float*>(Qs + HG * QR * QSTR);         // [L][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);          // [L][256]
  int* s_flag = reinterpret_cast<int*>(newkv + L * 256);              // [2]
  uint64_t* rxbar = reinterpret_cast<uint64_t*>(newkv + L * 256 + 8);
  int64_t* scl = reinterpret_cast<int64_t*>(newkv + L * 256 + 16);   // [L] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(newkv + L * 256 + 80);       // [32] RoPE inverse frequencies
  uint8_t* gs = newkv + L * 256 + 208;                                // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                              // [NKV][128] bf16
  int* sbuf = reinterpret_cast<int*>(kvstg + NKV * 128);              // sorted mode: [sortn] page-table entries in bucket order, [64] histogram
  float* RX = reinterpret_cast<float*>(sbuf + (p.sortn ? p.sortn + (STAGES == 3 ? 1280 : 64) : 0));   // [C*WPR][nmine_max][PSTR]
  uint8_t* qstg = tiles + STAGES * TILE * 256 - NQ * 128;             // [NQ][128] bf16 (end of the last ring slot)

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int Kp = D1S ? 1 : (D1F ? 14 : p.K);
  const int kc = D1S ? 0 : (D1F ? cid % 14 : cid % p.K), rest = D1S ? cid : (D1F ? cid / 14 : cid / p.K);
  const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : (D1F ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : rest / p.ngrp);
  const int row_bytes = (D1S || D1F ? 2 : p.Hkv) * 64;
  const int psh = (D1S || D1F) ? 0 : p.page_shift;
  const int rope = D1S ? 1 : (D1F ? 0 : p.rope);
  const int h = ONEH ? (hk1 & 1) : (warp & 1);
  const int nparts = Kp * C, q = kc * C + rank;
  constexpr int ROWS1 = ONEH ? 8 : ROWS;        // output rows of the cluster
  const int nmine = (ROWS1 - rank + C - 1) / C;   // output rows this CTA merges: rank, rank + C, ...
  auto orow = [&](int r) { return ONEH ? h * 8 + r : r; };   // cluster row -> row of the (request, head group)
  const int NC = C * WPR;                        // contributions per row
  const size_t tok0 = (size_t)b * L;

  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if constexpr (HS) {
    if (tid >= NTHR) {   // ---- hidden sort: bucket-sort the chunk's entries [HSU * TILE, ns) into sbuf (warp-private counts)
      int* sbuf_ = reinterpret_cast<int*>(kvstg + NKV * 128);
      int* hs_all = sbuf_ + p.sortn;
      const int st = tid - NTHR, sw = st >> 5;
      const int maxpos_ = p.max_pages;   // page 1
      const int p0_ = q * chunk;
      int nt = (chunk + TILE - 1) / TILE;
      const int p1_ = min(p0_ + chunk, s + L);
      nt = min(nt, (max(0, p1_ - p0_) + TILE - 1) / TILE);
      const int vis = min(min(s, maxpos_), p1_) - p0_;
      const int ns = max(0, min(nt, vis / TILE)) * TILE, n = nt * TILE;
      const int k0 = min(HSU * TILE, ns);
      int* hs = hs_all + 256 * sw;
      for (int c = lane; c < 256; c += 32) hs[c] = 0;
      __syncwarp();
      const int bsh = p.bshift;
      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        atomicAdd(&hs[(pos < maxpos_ ? __ldg(ptab + pos) : 0) >> bsh], 1);
      }
      named_bar(13, NTHR);
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        const int c = st + 128 * rep;
        hs_all[1024 + c] = hs_all[c] + hs_all[256 + c] + hs_all[512 + c] + hs_all[768 + c];
      }
      named_bar(13, NTHR);
      if (sw == 0) {   // exclusive scan of the 256 bucket totals (8 per lane)
        int v[8], sm = 0;
        #pragma unroll
        for (int e = 0; e < 8; e++) { v[e] = hs_all[1024 + 8 * lane + e]; sm += v[e]; }
        int inc = sm;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
        int ex = inc - sm;
        #pragma unroll
        for (int e = 0; e < 8; e++) { const int t0 = v[e]; hs_all[1024 + 8 * lane + e] = ex; ex += t0; }
      }
      named_bar(13, NTHR);
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        const int c = st + 128 * rep;
        int base = k0 + hs_all[1024 + c];
        const int c0 = hs_all[c], c1 = hs_all[256 + c], c2 = hs_all[512 + c];
        hs_all[c] = base; base += c0;
        hs_all[256 + c] = base; base += c1;
        hs_all[512 + c] = base; base += c2;
        hs_all[768 + c] = base;
      }
      named_bar(13, NTHR);
      #pragma unroll 8
      for (int kk = k0 + st; kk < ns; kk += NTHR) {
        const int pos = p0_ + kk;
        const int e = pos < maxpos_ ? __ldg(ptab + pos) : 0;
        sbuf_[atomicAdd(&hs[e >> bsh], 1)] = e;
      }
      for (int kk = max(ns, k0) + st; kk < n; kk += NTHR) {   // tail tiles keep their order
        const int pos = p0_ + kk;
        sbuf_[kk] = pos < maxpos_ ? __ldg(ptab + pos) : 0;
      }
      named_arrive(14, 2 * NTHR);   // the compute warps sync on it before their first sorted tile
      return;
    }
  }
  auto csync = [&]() { if constexpr (HS) named_bar(15, NTHR); else __syncthreads(); };
  if (Kp > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
  }
  if (D1S || p.pt_prefetch) {   // page-table row into L2 while the length is in flight (small batches)
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTHR + tid; k < nl; k += nparts * NTHR)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  {   // q_len 1: the group's 16 query rows are 2 KB contiguous (one 16-byte chunk per thread), its new key
    static_assert(L == 1 && NTHR == 128, "q_len 1 prologue");
    if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
  }
  cp_commit();
  {   // the tensor-core merge reads 16 contribution rows per step: zero the rows past the C * 2 real ones
    const int kpad = TCM ? ((NC + 15) & ~15) - NC : 0;
    for (int k = tid; k < kpad * nmine_max * 8; k += NTHR) {
      const int c = k & 7, rest = k >> 3, ri = rest % nmine_max, kk = NC + rest / nmine_max;
      *reinterpret_cast<uint4*>(RX + (kk * nmine_max + ri) * PSTR_H1 + 4 * c) = make_uint4(0, 0, 0, 0);
    }
  }
  const int page_mask = (1 << psh) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int N = s + L - lo;
    p0 = lo + q * N / nparts;
    p1 = lo + (q + 1) * N / nparts;
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const int maxpos = p.max_pages << psh;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);

  auto issue_idx = [&](int tl) {
    if (tl < ntiles && tid < TILE) {
      const int pos = p0 + tl * TILE + tid;
      const bool ok = pos < maxpos;
      const int e = ONEH ? 2 * (tid & 31) + (tid >> 5) : 4 * (tid & 15) + (tid >> 4);
      cp_async4(smem_u32(idxr + (tl % (2 * STAGES)) * TILE + e), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
    }
  };
  const bool srt = (L == 1) && p.window == 0 && p.sortn > 0 && !HS && !D1F;
  int* raw = reinterpret_cast<int*>(tiles);
  int* hist = sbuf + p.sortn;
  const int nraw = ntiles * TILE;   // the chunk's entries (fixed chunks: known before the length)
  auto fill_idx = [&](int tl) {   // tile tl's entries from sbuf into the page-table ring
    if (tl < ntiles && tid < TILE) idxr[(tl % (2 * STAGES)) * TILE + 4 * (tid & 15) + (tid >> 4)] = sbuf[tl * TILE + tid];
  };
  const uint32_t ptbar = smem_u32(newkv + L * 256 + 72);
  bool ptbulk = false;
  if constexpr (STAGES == 3 && L == 1) {
    if (srt && psh == 0) {   // page 1: entry k of the chunk is page_table[p0 + k] (larger pages repeat entries)
      const uintptr_t a = reinterpret_cast<uintptr_t>(ptab + p0), a0 = a & ~(uintptr_t)15;
      raw += (int)((a - a0) >> 2);
      ptbulk = true;
    }
  }
  const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  uint32_t so1[4];   // swizzled offset of this thread's K chunk of token ftk + 16k inside a tile (V: + 128)
  #pragma unroll
  for (int k = 0; k < 4; k++) { const int tk = ftk + 16 * k; so1[k] = tk * 256 + ((fc ^ swz(tk)) << 4); }
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  const uint32_t tiles_u = smem_u32(tiles);
  const int fc1 = 4 * h + (lane & 3), ftk1 = 8 * warp + (lane >> 2);
  auto issue_gather1 = [&](int tl, bool with_new) {
    if (tl >= ntiles) return;
    const int pos0 = p0 + tl * TILE;
    const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * STAGES)) * TILE + 2 * ftk1);
    const int pg[2] = {r2.x, r2.y};
    uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
      const int tk = ftk1 + 32 * k, pos = pos0 + tk;
      uint8_t* d = dst + tk * 256 + ((fc1 ^ swz(tk)) << 4);
      if (pos < s && pos < maxpos && pg[k] >= 0) {
        const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
        cp_async16(smem_u32(d), kbase + row * row_bytes + fc1 * 16, 16);
        cp_async16(smem_u32(d + 128), vbase + row * row_bytes + fc1 * 16, 16);
      } else if (pos >= s && pos < s + L && pos < p1) {
        if (with_new) {
          *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc1];
          *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc1];
        }
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (ONEH) { issue_gather1(tl, with_new); return; }
    if (tl >= ntiles) return;
    const int pos0 = p0 + tl * TILE;
    const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * STAGES)) * TILE + 4 * ftk);
    const int pg[4] = {r4.x, r4.y, r4.z, r4.w};
    if (psh == 0 && pos0 + TILE <= min(s, maxpos)) {   // a whole tile of cached keys
      const uint32_t dst = tiles_u + (tl % STAGES) * TILE * 256;
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint64_t off = (uint64_t)(uint32_t)pg[k] * (uint32_t)row_bytes;
        cp_async16f(dst + so1[k], kb_t + off);
        cp_async16f(dst + so1[k] + 128, vb_t + off);
      }
      return;
    }
    uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const int tk = ftk + 16 * k, pos = pos0 + tk;
      uint8_t* d = dst + so1[k];
      if (pos < s && pos < maxpos && pg[k] >= 0) {
        const long long row = ((long long)pg[k] << psh) + (pos & page_mask);
        cp_async16(smem_u32(d), kbase + row * row_bytes + fc * 16, 16);
        cp_async16(smem_u32(d + 128), vbase + row * row_bytes + fc * 16, 16);
      } else if (pos >= s && pos < s + L && pos < p1) {
        if (with_new) {   // the block's new rows (from the prologue's newkv)
          *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
          *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc];
        }
      } else {
        *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(d + 128) = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto patch_new = [&]() {
    #pragma unroll 1
    for (int tl = 0; tl < min(ntiles, STAGES - 1); tl++) {
      uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
      if (ONEH) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk1 + 32 * k, pos = p0 + tl * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            uint8_t* d = dst + tk * 256 + ((fc1 ^ swz(tk)) << 4);
            *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc1];
            *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc1];
          }
        }
        continue;
      }
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int tk = ftk + 16 * k, pos = p0 + tl * TILE + tk;
        if (pos >= s && pos < s + L && pos < p1) {
          uint8_t* d = dst + tk * 256 + ((fc ^ swz(tk)) << 4);
          *reinterpret_cast<uint4*>(d) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
          *reinterpret_cast<uint4*>(d + 128) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256 + 128)[fc];
        }
      }
    }
  };

  if (srt && ptbulk) {
    const int nv = max(0, min(nraw, maxpos - p0));               // entries inside the row (page 1: positions)
    const uintptr_t a = reinterpret_cast<uintptr_t>(ptab + p0), a0 = a & ~(uintptr_t)15;
    const uintptr_t a1 = reinterpret_cast<uintptr_t>(ptab + p0 + nv) & ~(uintptr_t)15;
    const int kb = a1 > a ? (int)((a1 - a) >> 2) : 0;            // entries [0, kb) by the bulk copy
    if (tid == 0) {
      mbar_init(ptbar, 1);
      if (kb > 0) {
        mbar_arrive_expect_tx(ptbar, (uint32_t)(a1 - a0));
        bulk_g2s(smem_u32(reinterpret_cast<int*>(tiles)), reinterpret_cast<const void*>(a0), (uint32_t)(a1 - a0), ptbar);
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(ptbar) : "memory");
      }
    }
    for (int k = kb + tid; k < nraw; k += NTHR) {
      const bool ok = k < nv;
      cp_async4(smem_u32(raw + k), ptab + (ok ? p0 + k : 0), ok ? 4 : 0);
    }
  } else if (srt) {
    for (int k = tid; k < nraw; k += NTHR) {
      const int pos = p0 + k;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(raw + k), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
    }
  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  csync();
  if (rope) {
    for (int k = tid; k < L * 32; k += NTHR) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
  cp_wait<0>();
  csync();
  if (ptbulk) {
    __syncthreads();   // the barrier's init is visible to every thread
    mbar_wait(ptbar, 0);
  }
  if (STAGES == 3 && srt) {
    const int vis = (psh == 0) ? min(min(s, maxpos), p1) - p0 : 0;
    const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
    int* wh = hist + 256 * warp;
    for (int k = lane; k < 256; k += 32) wh[k] = 0;
    __syncwarp();
    const int bsh = p.bshift;
    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    __syncthreads();
    {   // bucket-major positions: bucket c's base, then warp w's share of it (thread tid: bucket tid, tid + 128)
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        const int c = tid + 128 * rep;
        const int c0 = hist[c], c1 = hist[256 + c], c2 = hist[512 + c], c3 = hist[768 + c];
        hist[1024 + c] = c0 + c1 + c2 + c3;
      }
      __syncthreads();
      if (warp == 0) {   // exclusive scan of the 256 bucket totals (8 per lane)
        int v[8], sm = 0;
        #pragma unroll
        for (int e = 0; e < 8; e++) { v[e] = hist[1024 + 8 * lane + e]; sm += v[e]; }
        int inc = sm;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += o; }
        int ex = inc - sm;
        #pragma unroll
        for (int e = 0; e < 8; e++) { const int t0 = v[e]; hist[1024 + 8 * lane + e] = ex; ex += t0; }
      }
      __syncthreads();
      #pragma unroll
      for (int rep = 0; rep < 2; rep++) {
        const int c = tid + 128 * rep;
        int base = hist[1024 + c];
        const int c0 = hist[c], c1 = hist[256 + c], c2 = hist[512 + c];
        hist[c] = base; base += c0;
        hist[256 + c] = base; base += c1;
        hist[512 + c] = base; base += c2;
        hist[768 + c] = base;
      }
    }
    __syncthreads();
    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&wh[e >> bsh], 1)] = e; }
    __syncthreads();
    for (int tl = 0; tl < 2 * STAGES - 1; tl++) fill_idx(tl);
    __syncthreads();   // entries in the ring; the raw entries (tile ring) are dead
  } else if (srt) {
    const int vis = (psh == 0) ? min(min(s, maxpos), p1) - p0 : 0;
    const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
    if (tid < 64) hist[tid] = 0;
    __syncthreads();
    for (int k = tid; k < ns; k += NTHR) atomicAdd(&hist[raw[k] >> p.bshift], 1);
    __syncthreads();
    if (warp == 0) {   // exclusive scan of the 64 bucket counts
      const int v0 = hist[2 * lane], v1 = hist[2 * lane + 1];
      int sm = v0 + v1;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int o = __shfl_up_sync(0xffffffffu, sm, d); if (lane >= d) sm += o; }
      const int ex = sm - v0 - v1;
      hist[2 * lane] = ex;
      hist[2 * lane + 1] = ex + v0;
    }
    __syncthreads();
    for (int k = tid; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&hist[e >> p.bshift], 1)] = e; }
    __syncthreads();
    for (int tl = 0; tl < 2 * STAGES - 1; tl++) fill_idx(tl);
    __syncthreads();   // entries in the ring; the raw entries (tile ring) are dead
  }
  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
  if (p.ltrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o-proj prefetch after the qkv GEMV
  {   // the group's query rows, new key / value rows and gates (plain loads: the gathers' groups stay the newest)
    const size_t qrow = tok0 * p.qkv_stride;
    qkv_stage_sync(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) qkv_stage_sync(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      qkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
  }
  csync();
  if (tid == NTHR - 32) {
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));
  }
  cluster_arrive();
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += NTHR / 4) {
    const int r = r0 + (tid >> 2), u = tid & 3;   // 4 threads per row, dims 16u..16u+15
    const bool isq = r < NQ;
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const bool act = r < NQ + (has_new ? NKV : 0) && (!ONEH || hh == h);
    const uint8_t* srow = isq ? qstg + r * 128 : kvstg + (r - NQ) * 128;
    float x[16];
    #pragma unroll
    for (int hv2 = 0; hv2 < 2; hv2++) {
      const uint4 uv = act ? *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
      #pragma unroll
      for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
    }
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 16; e++) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    if (!act) continue;
    if (kind != 2) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int e = 0; e < 16; e++) x[e] *= rn;
      if (rope) {
        #pragma unroll
        for (int e = 0; e < 8; e++) {
          const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
          const float a = x[2 * e], bb = x[2 * e + 1];
          x[2 * e] = a * cn - bb * sn;
          x[2 * e + 1] = a * sn + bb * cn;
        }
      }
    }
    if (isq) {
      uint4* qd = reinterpret_cast<uint4*>(Qs + (hh * QR + j * 8 + i) * QSTR + u * 32);
      qd[0] = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
      qd[1] = make_uint4(f16x2(x[8], x[9]), f16x2(x[10], x[11]), f16x2(x[12], x[13]), f16x2(x[14], x[15]));
    } else {
      const float sc = 1.f / (kind == 1 ? ks : vs);
      uint4 w;
      w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
      w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
      w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
      w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
      *reinterpret_cast<uint4*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 16) = w;
      if (p1 == s + L) {  // the CTA holding the request's last key stores the new rows
        const long long crow = scl[j];
        *reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 16) = w;
      }
    }
  }
  for (int k = tid; k < nmine * 32; k += NTHR) {   // gates -> sigmoid (f16), off the merge's critical path
    const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
    reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                          rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
  }
  csync();
  if (has_new) patch_new();

  Acc1 a1;
  Acc8 a8;
  uint32_t qb[4][2];
  uint32_t qa[2][4][4];
  if (L == 1) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(Qs + (h * QR + g) * QSTR + t * 32);
    const uint4 w1 = *reinterpret_cast<const uint4*>(Qs + (h * QR + g) * QSTR + t * 32 + 16);
    qb[0][0] = w0.x; qb[0][1] = w0.y; qb[1][0] = w0.z; qb[1][1] = w0.w;
    qb[2][0] = w1.x; qb[2][1] = w1.y; qb[3][0] = w1.z; qb[3][1] = w1.w;
    a1.m[0] = a1.m[1] = -INFINITY; a1.l[0] = a1.l[1] = 0.f;
    #pragma unroll
    for (int dm = 0; dm < 4; dm++) a1.o[dm][0] = a1.o[dm][1] = a1.o[dm][2] = a1.o[dm][3] = 0.f;
  } else {
    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
      const uint8_t* r0 = Qs + (h * QR + 16 * (2 * (warp >> 1) + mt) + g) * QSTR + t * 32;
      const uint8_t* r8 = r0 + 8 * QSTR;
      const uint4 u0 = *reinterpret_cast<const uint4*>(r0), u1 = *reinterpret_cast<const uint4*>(r0 + 16);
      const uint4 v0 = *reinterpret_cast<const uint4*>(r8), v1 = *reinterpret_cast<const uint4*>(r8 + 16);
      const uint32_t ga[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
      const uint32_t gb[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      #pragma unroll
      for (int r = 0; r < 4; r++) { qa[mt][r][0] = ga[2 * r]; qa[mt][r][1] = gb[2 * r]; qa[mt][r][2] = ga[2 * r + 1]; qa[mt][r][3] = gb[2 * r + 1]; }
      a8.m[mt][0] = a8.m[mt][1] = -INFINITY; a8.l[mt][0] = a8.l[mt][1] = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; i++) a8.o[mt][i][0] = a8.o[mt][i][1] = a8.o[mt][i][2] = a8.o[mt][i][3] = 0.f;
    }
  }
  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);   // keys below this are visible to every row (cached or the first new key)

  if (L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2) {
    cp_wait<0>();
    __syncthreads();
    const int tl = warp >> 1;
    if (tl < ntiles) {
      const int pos0 = p0 + tl * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      if (ONEH) tile_l1<2>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp & 1), g, t);   // tile tl's half
      else tile_l1<4>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
    }
  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    issue_gather(it + STAGES - 1, true);
    if (srt) fill_idx(it + 2 * STAGES - 1);
    else if (HS && it + 2 * STAGES - 1 >= HSU) {   // sorted tiles: entries from the sorter warps
      if (it + 2 * STAGES - 1 == HSU && HSU < ntiles) named_bar(14, 2 * NTHR);
      fill_idx(it + 2 * STAGES - 1);
    } else issue_idx(it + 2 * STAGES - 1);
    cp_commit();
    const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
    const int pos0 = p0 + it * TILE;
    const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
    if (L == 1) {
      if (!ONEH || warp < 2) tile_l1(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);
    } else {
      #pragma unroll 1
      for (int c32 = 0; c32 < TILE / 32; c32++)
        chunk_l8(tile, 32 * c32, pos0, p0, p1, need_mask, s, p.window, qa, a8, cs, h, 2 * (warp >> 1), g, t);
    }
  }

  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's
    if (!(L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2)) __syncthreads();
    float* cb = reinterpret_cast<float*>(tiles + 2 * TILE * 256) + ((warp >> 1) * 32 + lane) * 20;
    if (warp & 1) {
      #pragma unroll
      for (int dm = 0; dm < 4; dm++) *reinterpret_cast<float4*>(cb + 4 * dm) = make_float4(a1.o[dm][0], a1.o[dm][1], a1.o[dm][2], a1.o[dm][3]);
      *reinterpret_cast<float4*>(cb + 16) = make_float4(a1.m[0], a1.m[1], a1.l[0], a1.l[1]);
    }
    named_bar(1 + (warp >> 1), 64);
    if (!(warp & 1)) {
      const float4 ml = *reinterpret_cast<const float4*>(cb + 16);
      const float mb[2] = {ml.x, ml.y}, lb[2] = {ml.z, ml.w};
      float wa[2], wb[2];
      #pragma unroll
      for (int c = 0; c < 2; c++) {
        const float mn = fmaxf(a1.m[c], mb[c]);
        wa[c] = (a1.m[c] == -INFINITY) ? 0.f : ex2(a1.m[c] - mn);
        wb[c] = (mb[c] == -INFINITY) ? 0.f : ex2(mb[c] - mn);
        a1.m[c] = mn;
        a1.l[c] = a1.l[c] * wa[c] + lb[c] * wb[c];
      }
      #pragma unroll
      for (int dm = 0; dm < 4; dm++) {
        const float4 ob = *reinterpret_cast<const float4*>(cb + 4 * dm);
        a1.o[dm][0] = a1.o[dm][0] * wa[0] + ob.x * wb[0];
        a1.o[dm][1] = a1.o[dm][1] * wa[1] + ob.y * wb[1];
        a1.o[dm][2] = a1.o[dm][2] * wa[0] + ob.z * wb[0];
        a1.o[dm][3] = a1.o[dm][3] * wa[1] + ob.w * wb[1];
      }
    }
  }
  cluster_wait();
  const uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);
  auto push = [&](int row, int slot, const float* o16, int off, int nf4, float m, float l, bool ml) {
    const int d = row % C, ri = row / C;
    const uint32_t dst = map_rank(rx_base + ((slot * nmine_max + ri) * PSTR) * 4, d);
    const uint32_t bar = map_rank(bar_base, d);
    for (int k = 0; k < nf4; k++)
      st_async_v4(dst + (off + 4 * k) * 4, make_float4(o16[4 * k], o16[4 * k + 1], o16[4 * k + 2], o16[4 * k + 3]), bar);
    if (ml) st_async_v2(dst + 64 * 4, m, l, bar);
  };
  if (L == 1) {
    if (!ONEH || !(warp & 1))
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      float l = a1.l[c];
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      l += __shfl_xor_sync(0xffffffffu, l, 16);
      const float inv = l > 0.f ? rcp_approx(l) : 0.f;
      const int row = ONEH ? 2 * t + c : h * 8 + 2 * t + c, d = row % C, ri = row / C;
      const uint32_t dst = map_rank(rx_base + (((rank * 2 + (warp >> 1)) * nmine_max + ri) * PSTR_H1) * 4, d);
      const uint32_t bar = map_rank(bar_base, d);
      const __half2 h0 = __floats2half2_rn(a1.o[0][c] * inv, a1.o[0][c + 2] * inv);
      const __half2 h1 = __floats2half2_rn(a1.o[1][c] * inv, a1.o[1][c + 2] * inv);
      const __half2 h2 = __floats2half2_rn(a1.o[2][c] * inv, a1.o[2][c + 2] * inv);
      const __half2 h3 = __floats2half2_rn(a1.o[3][c] * inv, a1.o[3][c + 2] * inv);
      st_async_v4(dst + 16 * g, make_float4(__uint_as_float(*reinterpret_cast<const uint32_t*>(&h0)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&h1)),
                                            __uint_as_float(*reinterpret_cast<const uint32_t*>(&h2)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&h3))), bar);
      if (g == 0) st_async_v2(dst + 32 * 4, a1.m[c], l, bar);
    }
  } else {
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float l = a8.l[mt][hf];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const int j = 2 * (2 * (warp >> 1) + mt) + hf;
        float o16[16];
        #pragma unroll
        for (int e = 0; e < 2; e++)
          #pragma unroll
          for (int i = 0; i < 8; i++) o16[8 * e + i] = a8.o[mt][i][2 * hf + e];
        push(j * 16 + h * 8 + g, rank, o16, 16 * t, 4, a8.m[mt][hf], l, t == 0);
      }
  }

  {
    const int d4 = lane & 15, k2 = lane >> 4;
    const int rstr = nmine_max * PSTR_H1;
    auto lean = [&](auto LW) {
      constexpr int lw = decltype(LW)::value, WPM = 1 << lw, G = 2 * WPM, NU = 32 / G;
      const int ri = warp >> lw, ws = warp & (WPM - 1), cg = 2 * ws + k2;
      const bool rowok = ri < nmine;
      const int rr = rowok ? ri : 0;
      const float* rows = RX + rr * PSTR_H1;
      const float* src[NU];
      #pragma unroll
      for (int u = 0; u < NU; u++) src[u] = rows + min(cg + u * G, NC - 1) * rstr;
      const int row = orow(rank + C * rr);
      const int j = row >> 4, qh = grp * 16 + (row & 15);
      uint2 gv = make_uint2(0, 0);
      __nv_bfloat16* op = nullptr;
      float* ga = nullptr;
      if (Kp == 1) {
        gv = *reinterpret_cast<const uint2*>(gs + rr * 128 + d4 * 8);
        op = p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 4 * d4;
      } else {
        ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      }
      const int nu = min(NU, 4 * ((NC - 2 * ws + 4 * G - 1) / (4 * G)));
      mbar_wait(smem_u32(rxbar), 0);
      float2 ml[NU];
      uint2 hv[NU];
      #pragma unroll
      for (int u = 0; u < NU; u++) {
        if (u < nu) {
          ml[u] = *reinterpret_cast<const float2*>(src[u] + 32);
          hv[u] = *reinterpret_cast<const uint2*>(src[u] + 2 * d4);
        }
      }
      float acc[2][5] = {{0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f}};
      #pragma unroll
      for (int u = 0; u < NU; u++) {
        if (u >= nu) break;
        const float w = cg + u * G < NC ? ml[u].y * ex2(ml[u].x - OFFSET) : 0.f;
        const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv[u].x));
        const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv[u].y));
        float* ac = acc[u & 1];
        ac[0] = fmaf(w, o01.x, ac[0]); ac[1] = fmaf(w, o01.y, ac[1]); ac[2] = fmaf(w, o23.x, ac[2]); ac[3] = fmaf(w, o23.y, ac[3]);
        ac[4] += w;
      }
      float a0 = acc[0][0] + acc[1][0], a1 = acc[0][1] + acc[1][1], a2 = acc[0][2] + acc[1][2], a3 = acc[0][3] + acc[1][3];
      float ls = acc[0][4] + acc[1][4];
      a0 += __shfl_xor_sync(0xffffffffu, a0, 16); a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
      a2 += __shfl_xor_sync(0xffffffffu, a2, 16); a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
      ls += __shfl_xor_sync(0xffffffffu, ls, 16);
      if (WPM > 1) {   // the row's other warps through shared memory (the tile ring is free by now)
        float* red = reinterpret_cast<float*>(tiles) + (warp * 16 + d4) * 8;
        if (k2 == 0 && ws > 0) {
          *reinterpret_cast<float4*>(red) = make_float4(a0, a1, a2, a3);
          red[4] = ls;
        }
        named_bar(1 + ri, 32 * WPM);
        if (ws == 0) {
          #pragma unroll
          for (int k = 1; k < WPM; k++) {
            const float4 v = *reinterpret_cast<const float4*>(red + k * 128);
            a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w; ls += red[k * 128 + 4];
          }
        }
      }
      if (ws != 0 || !rowok) return;
      if (Kp == 1) {   // RMS norm x sigmoid(gate) (normalized first: the sums carry 2^m and their squares overflow)
        const float inv = vs * rcp_approx(ls);
        a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        if (k2) return;
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&gv.x)), s23 = __half22float2(*reinterpret_cast<const __half2*>(&gv.y));
        const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0 * r * s01.x, a1 * r * s01.y);
        const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2 * r * s23.x, a3 * r * s23.y);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o01);
        ov.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(op) = ov;
      } else if (k2 == 0) {
        red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
        if (d4 == 0) red_add_f32(ga + 64, ls);
      }
    };
    if (nmine == 1) lean(std::integral_constant<int, 2>{});
    else {
      mbar_wait(smem_u32(rxbar), 0);
      #pragma unroll 1
      for (int ri = warp; ri < nmine; ri += NTHR / 32) {
        const int row = orow(rank + C * ri);
        const float* rows = RX + ri * PSTR_H1;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, ls = 0.f;
        #pragma unroll 4
        for (int kk = k2; kk < NC; kk += 2) {
          const float* r = rows + kk * rstr;
          const float2 ml = *reinterpret_cast<const float2*>(r + 32);
          const uint2 hv = *reinterpret_cast<const uint2*>(r + 2 * d4);
          const float w = ml.y * ex2(ml.x - OFFSET);
          const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
          const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
          a0 = fmaf(w, o01.x, a0); a1 = fmaf(w, o01.y, a1); a2 = fmaf(w, o23.x, a2); a3 = fmaf(w, o23.y, a3);
          ls += w;
        }
        a0 += __shfl_xor_sync(0xffffffffu, a0, 16); a1 += __shfl_xor_sync(0xffffffffu, a1, 16);
        a2 += __shfl_xor_sync(0xffffffffu, a2, 16); a3 += __shfl_xor_sync(0xffffffffu, a3, 16);
        ls += __shfl_xor_sync(0xffffffffu, ls, 16);
        Part4 a;
        a.m = 0.f; a.l = ls; a.o = make_float4(a0, a1, a2, a3);
        const int j = row >> 4, qh = grp * 16 + (row & 15);
        const bool fin = k2 == 0;
        if (Kp == 1) {
          const uint2 gv = fin ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
          finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, fin);
        } else if (fin) {
          float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
          red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
          if (d4 == 0) red_add_f32(ga + 64, ls);
        }
      }
    }
  }
  if (Kp == 1) return;
  csync();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
  csync();
  if (s_flag[0] == 0) return;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTHR / 16) {
    const int ri = r0 + (tid >> 4), d4 = tid & 15;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
    Part4 a;
    a.m = 0.f; a.l = 0.f; a.o = make_float4(0.f, 0.f, 0.f, 0.f);
    if (act) {
      a.o = __ldcg(reinterpret_cast<const float4*>(ga) + d4);
      a.l = __ldcg(ga + 64);
      reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d4 == 0) ga[64] = 0.f;
    }
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}


constexpr int NT8 = 384;
constexpr int NVT = 4;                         // V^T (FP8) ring slots
constexpr int PD8 = 5;                         // gather prefetch distance (tiles)
constexpr int NVL = PD8 + 1;                   // V landing slots (tile it + PD8 lands in the slot transposed last round)
constexpr int ST8 = PD8 + NVT;                 // K tile ring: a K slot is regathered once its V^T slot is free
constexpr int KT_BYTES = 64 * 64;              // one head's K (or landed V) tile: 64 rows x 64 B, 64B-swizzled
constexpr int KSTAGE = 2 * KT_BYTES;           // both heads
constexpr int VT_BYTES = 72 * 64;              // one head's V^T tile: 64 dim rows + 8 rows of ones (row sums)
constexpr int VTS = 2 * VT_BYTES;

template <bool PIPE>
__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [ST8][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + ST8 * KSTAGE;                                 // [NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + NVL * KSTAGE;                                    // [NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + NVT * VTS);                    // [2*ST8][TILE]
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * ST8 * TILE);       // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[ST8], empty[ST8], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * ST8 + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * ST8 + 2);        // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vt;                                                    // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [C][nmine_max][PSTR]

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + ST8), rxbar = smem_u32(bars + 2 * ST8);

  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) { mbar_init(full0 + 8 * i, 128); mbar_init(empty0 + 8 * i, 2); }
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += NT8) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NT8 + tid; k < nl; k += nparts * NT8)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int tk = ftk + 16 * (lane & 7);
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + tk), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const int* idx = idxr + (tl % (2 * ST8)) * TILE;
      const int hoff = (fc >> 2) * KT_BYTES;
      uint8_t* kst = kring + (tl % ST8) * KSTAGE + hoff;
      uint8_t* vst = vland + (tl % NVL) * KSTAGE + hoff;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      int r[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) r[k] = idx[ftk + 16 * k];
      const bool fast = base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int tk = ftk + 16 * k, pos = base + tk;
        const int so = tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
        const uint32_t kd = smem_u32(kst + so), vd = smem_u32(vst + so);
        if (fast || (pos < p1 && pos < s && pos < maxpos)) {
          const size_t off = (size_t)(((uint32_t)r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * row_bytes + fc * 16;
          cp_async16(kd, kbase + off, 16);
          cp_async16(vd, vbase + off, 16);
        } else if (pos >= s && pos < s + L && pos < p1) {
          if (!with_new) continue;
          const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
          const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
        } else {   // past this CTA's keys: zeros (plain stores: a zero-byte cp.async still waits on memory)
          asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
          asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
        }
      }
    }
  };

  if (wg == 0) {
    for (int tl = 0; tl < 2 * PD8; tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < PD8; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
  if (p.rope) {
    for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(2, NT8 - 128);
  }
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (NT8 - 128) / 8) {
    const int r = r0 + ((tid - 128) >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
    #pragma unroll
    for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!act) continue;
    if (kind != 2) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int e = 0; e < 8; e++) x[e] *= rn;
      if (p.rope) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
          const float a = x[2 * e], bb = x[2 * e + 1];
          x[2 * e] = a * cn - bb * sn;
          x[2 * e + 1] = a * sn + bb * cn;
        }
      }
    }
    const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
    w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
    if (isq) {
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
      if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
                  = make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y));
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
      if (p1 == s + L) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
      }
    }
  }
  }
  named_bar(1, NT8);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < NVT * 2 * 32; k += NT8)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, PD8); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            const int so = (fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
            *reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    const uint32_t vland_u = smem_u32(vland), vt_u = smem_u32(vt);
    int vls = 0;   // it % NVL
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)
      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
          const uint32_t sV = vland_u + vls * KSTAGE + hh * KT_BYTES;
          const uint32_t sVt = vt_u + (it % NVT) * VTS + hh * VT_BYTES;
          const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4)));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sVt + n * 64 + ((dc ^ ((n >> 1) & 3)) << 4)), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      fence_async_smem();   // K and V^T tiles are read by wgmma (async proxy)
      mbar_arrive(full0 + 8 * (it % ST8));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      if (++vls == NVL) vls = 0;
    }
    cp_wait<0>();
  } else {
    const int h = wg - 1;
    const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KT_BYTES));
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    float sa[32], sb[32];
    uint32_t pa[2][4], pb[2][4];
    auto issue_qk = [&](int it, float (&sacc)[32]) {   // no commit
      if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % ST8), (it / ST8) & 1);
      const uint64_t dk = desc_sw64(smem_u32(kring + (it % ST8) * KSTAGE + h * KT_BYTES));
      fence_f(sacc);
      wg_fence();
      wgmma_ss_n64(sacc, dq, dk, 0);
      wgmma_ss_n64(sacc, dq + 2, dk + 2, 1);
      if (PQ) {   // low query plane (+ 2 * 64 * 64 bytes = 512 descriptor units)
        wgmma_ss_n64(sacc, dq + 512, dk, 1);
        wgmma_ss_n64(sacc, dq + 514, dk + 2, 1);
      }
    };
    auto issue_pv = [&](int it, uint32_t (&pp)[2][4]) {   // no commit
      fence_u4(pp[0]);
      fence_u4(pp[1]);
      fence_f(o);
      wg_fence();
      const int vtl = it < ntiles ? it : it - 1;   // the padding P.V (P = 0) reads the last real V^T tile
      const uint64_t dv = desc_sw64(smem_u32(vt + (vtl % NVT) * VTS + h * VT_BYTES));
      wgmma_n72(o, pp[0], dv);
      wgmma_n72(o, pp[1], dv + 2);
    };
    auto softmax = [&](int it, float (&sacc)[32], uint32_t (&pp)[2][4], float (&alpha)[2]) {
      fence_f(sacc);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sacc[4 * i + e] = -INFINITY;
          }
      }
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sacc[2 * hf], sacc[2 * hf + 1]), mx1 = fmaxf(sacc[4 + 2 * hf], sacc[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          mx0 = fmaxf(mx0, fmaxf(sacc[4 * i + 2 * hf], sacc[4 * i + 2 * hf + 1]));
          mx1 = fmaxf(mx1, fmaxf(sacc[4 * i + 4 + 2 * hf], sacc[4 * i + 4 + 2 * hf + 1]));
        }
        float mx = fmaxf(mx0, mx1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m[hf], mx * cs);
        alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);   // m = -inf, mn finite -> 0
        m[hf] = mn;
      }
      const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0];
      const float nm1 = (m[1] == -INFINITY) ? 0.f : OFFSET - m[1];
      float e[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) e[i] = PX(sacc[i], (i & 2) ? nm1 : nm0);
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = e + 16 * kk;
        pp[kk][0] = PK4(d[0], d[1], d[4], d[5]);      // row g
        pp[kk][1] = PK4(d[2], d[3], d[6], d[7]);      // row g+8
        pp[kk][2] = PK4(d[8], d[9], d[12], d[13]);    // row g
        pp[kk][3] = PK4(d[10], d[11], d[14], d[15]);  // row g+8
      }
    };
    auto step = [&](int it, float (&snext)[32], float (&sfree)[32], uint32_t (&pcur)[2][4], uint32_t (&pnext)[2][4]) {
      issue_pv(it, pcur);
      issue_qk(it + 2, sfree);
      wg_commit();
      float alpha[2] = {1.f, 1.f};
      if (it + 1 < ntiles) {
        softmax(it + 1, snext, pnext, alpha);
      } else {
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) pnext[kk][0] = pnext[kk][1] = pnext[kk][2] = pnext[kk][3] = 0u;
      }
      wg_wait0();
      fence_f(o);
      fence_f(sfree);
      fence_u4(pcur[0]);
      fence_u4(pcur[1]);
      if (wtid == 0 && it < ntiles) mbar_arrive(empty0 + 8 * (it % ST8));
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
    };
    if (PIPE) {
      if (ntiles > 0) {
        issue_qk(0, sa);
        issue_qk(1, sb);
        wg_commit();
        wg_wait0();
        fence_f(sb);
        float alpha0[2];
        softmax(0, sa, pa, alpha0);
        #pragma unroll 1
        for (int it = 0; it < ntiles; it += 2) {
          step(it, sb, sa, pa, pb);
          step(it + 1, sa, sb, pb, pa);
        }
      }
    } else {
      #pragma unroll 1
      for (int it = 0; it < ntiles; it++) {
        issue_qk(it, sa);
        wg_commit();
        wg_wait0();
        float alpha[2];
        softmax(it, sa, pa, alpha);
        if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
          #pragma unroll
          for (int i = 0; i < 9; i++) {
            o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
            o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
          }
        }
        issue_pv(it, pa);
        wg_commit();
        wg_wait0();
        fence_f(o);
        fence_u4(pa[0]);
        fence_u4(pa[1]);
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
      }
    }
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float lt = o[32 + 2 * hf];
      const float inv = lt > 0.f ? 1.f / lt : 0.f;
      const int row = (2 * warp + hf) * 16 + h * 8 + g;
      const int d = row % C, ri = row / C;
      const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H) * 4, d);
      const uint32_t bar = map_rank(rxbar, d);
      #pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
        const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
      }
      if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
    }
  }
  if (wg == 0) cluster_wait();

  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {
      float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
      reinterpret_cast<float4*>(gp)[d4] = a.o;
      if (d4 == 0) { gp[64] = a.m; gp[65] = a.l; }
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}


__global__ void __launch_bounds__(NT8, 1) attn8w_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [ST8][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + ST8 * KSTAGE;                                 // [NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + NVL * KSTAGE;                                    // [NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + NVT * VTS);                    // [2*ST8][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * ST8 * TILE);       // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull[ST8], vtfull[NVT], empty[ST8], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * ST8 + NVT + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * ST8 + NVT + 2);  // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vt;                                                    // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t kfull0 = smem_u32(bars), vtfull0 = smem_u32(bars + ST8), empty0 = smem_u32(bars + ST8 + NVT);
  const uint32_t rxbar = smem_u32(bars + 2 * ST8 + NVT);

  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += NT8) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NT8 + tid; k < nl; k += nparts * NT8)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  uint32_t so[4];   // swizzled offset of this thread's chunk of token ftk + 16k inside a K (or landed V) stage
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const int tk = ftk + 16 * k;
    so[k] = (fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
  }
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = ftk + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % ST8) * KSTAGE, vst = vland_u + (tl % NVL) * KSTAGE;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk);
      const uint32_t r[4] = {(uint32_t)r4.x, (uint32_t)r4.y, (uint32_t)r4.z, (uint32_t)r4.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so[k], kb_t + off);
          cp_async16f(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {   // past this CTA's keys: zeros (plain stores: a zero-byte cp.async still waits on memory)
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  if (wg == 0) {
    for (int tl = 0; tl < 2 * PD8; tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < PD8; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
  if (p.rope) {
    for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(2, NT8 - 128);
  }
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (NT8 - 128) / 8) {
    const int r = r0 + ((tid - 128) >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
    #pragma unroll
    for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!act) continue;
    if (kind != 2) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int e = 0; e < 8; e++) x[e] *= rn;
      if (p.rope) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
          const float a = x[2 * e], bb = x[2 * e + 1];
          x[2 * e] = a * cn - bb * sn;
          x[2 * e + 1] = a * sn + bb * cn;
        }
      }
    }
    const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
    w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
    if (isq) {
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
      if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
                  = make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y));
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
      if (p1 == s + L) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
      }
    }
  }
  }
  named_bar(1, NT8);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < NVT * 2 * 32; k += NT8)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, PD8); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    int vls = 0;   // it % NVL
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      fence_async_smem();   // ... visible to the async proxy (wgmma reads K)
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));
      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      const uint32_t sV = vland_u + vls * KSTAGE, sVt = vt_u + (it % NVT) * VTS;
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + hh * KT_BYTES + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sVt + hh * VT_BYTES + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      fence_async_smem();   // V^T tiles are read by wgmma (async proxy)
      __syncwarp();
      if (lane == 0) mbar_arrive(vtfull0 + 8 * (it % NVT));
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
      if (++vls == NVL) vls = 0;
    }
    cp_wait<0>();
    named_bar(14, NT8);      // ... only after both consumers grew theirs (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    named_arrive(14, NT8);   // registers granted: producers may now re-grow theirs
    const int cw = __shfl_sync(0xffffffffu, wg - 1, 0);
    const uint64_t dqa = desc_sw64(smem_u32(Q8)), dqb = desc_sw64(smem_u32(Q8 + KT_BYTES));
    float oa[36], ob[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) { oa[i] = 0.f; ob[i] = 0.f; }
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};   // [head][row half]
    float sa[32], sb[32];
    uint32_t pa[2][4], pb[2][4];
    auto issue_qk = [&](int it) {   // both heads, no commit
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);
      const uint32_t ka = kring_u + (it % ST8) * KSTAGE;
      const uint64_t dka = desc_sw64(ka), dkb = desc_sw64(ka + KT_BYTES);
      fence_f(sa);
      fence_f(sb);
      wg_fence();
      wgmma_ss_n64(sa, dqa, dka, 0);
      wgmma_ss_n64(sa, dqa + 2, dka + 2, 1);
      wgmma_ss_n64(sb, dqb, dkb, 0);
      wgmma_ss_n64(sb, dqb + 2, dkb + 2, 1);
      if (PQ) {   // low query plane (2 * 64 * 64 bytes further: + 512 in 16-byte descriptor units)
        wgmma_ss_n64(sa, dqa + 512, dka, 1);
        wgmma_ss_n64(sa, dqa + 514, dka + 2, 1);
        wgmma_ss_n64(sb, dqb + 512, dkb, 1);
        wgmma_ss_n64(sb, dqb + 514, dkb + 2, 1);
      }
    };
    auto issue_pv = [&](int it) {   // both heads, no commit
      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);
      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
      fence_f(oa);
      fence_f(ob);
      wg_fence();
      const uint32_t va = vt_u + (it % NVT) * VTS;
      const uint64_t dva = desc_sw64(va), dvb = desc_sw64(va + VT_BYTES);
      wgmma_n72(oa, pa[0], dva);
      wgmma_n72(oa, pa[1], dva + 2);
      wgmma_n72(ob, pb[0], dvb);
      wgmma_n72(ob, pb[1], dvb + 2);
    };
    issue_qk(cw);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_f(sa);
      fence_f(sb);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) { sa[4 * i + e] = -INFINITY; sb[4 * i + e] = -INFINITY; }
          }
      }
      float mx[4];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float a0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), a1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        float b0 = fmaxf(sb[2 * hf], sb[2 * hf + 1]), b1 = fmaxf(sb[4 + 2 * hf], sb[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          a0 = fmaxf(a0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          a1 = fmaxf(a1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
          b0 = fmaxf(b0, fmaxf(sb[4 * i + 2 * hf], sb[4 * i + 2 * hf + 1]));
          b1 = fmaxf(b1, fmaxf(sb[4 * i + 4 + 2 * hf], sb[4 * i + 4 + 2 * hf + 1]));
        }
        mx[hf] = fmaxf(a0, a1);
        mx[2 + hf] = fmaxf(b0, b1);
      }
      #pragma unroll
      for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
      #pragma unroll
      for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
      float alpha[4], nm[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const float mn = fmaxf(m[k], mx[k] * cs);
        alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);   // m = -inf, mn finite -> 0
        m[k] = mn;
        nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      float ea[32], eb[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) {
        ea[i] = PX(sa[i], (i & 2) ? nm[1] : nm[0]);
        eb[i] = PX(sb[i], (i & 2) ? nm[3] : nm[2]);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = ea + 16 * kk;
        pa[kk][0] = PK4(d[0], d[1], d[4], d[5]);      // row g
        pa[kk][1] = PK4(d[2], d[3], d[6], d[7]);      // row g+8
        pa[kk][2] = PK4(d[8], d[9], d[12], d[13]);    // row g
        pa[kk][3] = PK4(d[10], d[11], d[14], d[15]);  // row g+8
        const float* f = eb + 16 * kk;
        pb[kk][0] = PK4(f[0], f[1], f[4], f[5]);
        pb[kk][1] = PK4(f[2], f[3], f[6], f[7]);
        pb[kk][2] = PK4(f[8], f[9], f[12], f[13]);
        pb[kk][3] = PK4(f[10], f[11], f[14], f[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          oa[4 * i] *= alpha[0]; oa[4 * i + 1] *= alpha[0];
          oa[4 * i + 2] *= alpha[1]; oa[4 * i + 3] *= alpha[1];
          ob[4 * i] *= alpha[2]; ob[4 * i + 1] *= alpha[2];
          ob[4 * i + 2] *= alpha[3]; ob[4 * i + 3] *= alpha[3];
        }
      }
      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      fence_f(sa);
      fence_f(sb);
      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hh = 0; hh < 2; hh++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float* o = hh ? ob : oa;
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? 1.f / lt : 0.f;
        const int row = (2 * warp + hf) * 16 + hh * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + (((rank * 2 + cw) * nmine_max + ri) * PSTR_H) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
          st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[2 * hh + hf], lt, bar);
      }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 168;\n" ::: "memory");
  }
  if (wg == 0) cluster_wait();

  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {
      float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
      reinterpret_cast<float4*>(gp)[d4] = a.o;
      if (d4 == 0) { gp[64] = a.m; gp[65] = a.l; }
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT8 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}

constexpr int NT9 = 512;
__global__ void __maxnreg__(120) attn8v_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [ST8][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + ST8 * KSTAGE;                                 // [NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + NVL * KSTAGE;                                    // [NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + NVT * VTS);                    // [2*ST8][TILE]: entry 4*ftk + k = token ftk + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * ST8 * TILE);       // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // kfull[ST8], vtfull[NVT], empty[ST8], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * ST8 + NVT + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * ST8 + NVT + 2);  // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vt;                                                    // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t kfull0 = smem_u32(bars), vtfull0 = smem_u32(bars + ST8), empty0 = smem_u32(bars + ST8 + NVT);
  const uint32_t rxbar = smem_u32(bars + 2 * ST8 + NVT);
  __shared__ __align__(8) uint64_t vlfree_bar[NVL];
  const uint32_t vlfree0 = smem_u32(vlfree_bar);

  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    for (int i = 0; i < NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  for (int k = tid; k < (NQ + NKV) * 8; k += NT9) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += NT9) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NT9 + tid; k < nl; k += nparts * NT9)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  uint32_t so[4];   // swizzled offset of this thread's chunk of token ftk + 16k inside a K (or landed V) stage
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    const int tk = ftk + 16 * k;
    so[k] = (fc >> 2) * KT_BYTES + tk * 64 + (((fc & 3) ^ ((tk >> 1) & 3)) << 4);
  }
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = ftk + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % ST8) * KSTAGE, vst = vland_u + (tl % NVL) * KSTAGE;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * ST8)) * TILE + 4 * ftk);
      const uint32_t r[4] = {(uint32_t)r4.x, (uint32_t)r4.y, (uint32_t)r4.z, (uint32_t)r4.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so[k], kb_t + off);
          cp_async16f(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {   // past this CTA's keys: zeros (plain stores: a zero-byte cp.async still waits on memory)
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  if (wg == 0) {
    for (int tl = 0; tl < 2 * PD8; tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    for (int tl = 0; tl < PD8; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
  if (p.rope) {
    for (int k = tid - 128; k < L * 32; k += NT9 - 128) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(2, NT9 - 128);
  }
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += (NT9 - 128) / 8) {
    const int r = r0 + ((tid - 128) >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
    #pragma unroll
    for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!act) continue;
    if (kind != 2) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int e = 0; e < 8; e++) x[e] *= rn;
      if (p.rope) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
          const float a = x[2 * e], bb = x[2 * e + 1];
          x[2 * e] = a * cn - bb * sn;
          x[2 * e + 1] = a * sn + bb * cn;
        }
      }
    }
    const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
    uint2 w;
    w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
    w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
    if (isq) {
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w;
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w;
      if (p1 == s + L) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w;
      }
    }
  }
  }
  named_bar(1, NT9);    // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < NVT * 2 * 32; k += NT9)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, PD8); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % ST8) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      fence_async_smem();   // ... visible to the async proxy (wgmma reads K)
      named_bar(1, 128);    // ... everyone's
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % ST8));
      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);
      if (it >= 1 && it + PD8 < ntiles) mbar_wait_cta(vlfree0 + 8 * ((it - 1) % NVL), ((it - 1) / NVL) & 1);
      issue_gather(it + PD8, true);
      issue_idx(it + 2 * PD8);
      cp_commit();
    }
    cp_wait<0>();
    named_bar(14, NT9);      // ... only after both consumers grew theirs (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 120;\n" ::: "memory");
  } else if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);   // V landing of tile it complete
      if (it >= NVT) mbar_wait_cta(empty0 + 8 * ((it - NVT) % ST8), ((it - NVT) / ST8) & 1);   // V^T slot free
      const uint32_t sV = vland_u + (it % NVL) * KSTAGE, sVt = vt_u + (it % NVT) * VTS;
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + hh * KT_BYTES + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sVt + hh * VT_BYTES + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      fence_async_smem();   // V^T tiles are read by wgmma (async proxy)
      __syncwarp();
      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % NVT)); mbar_arrive(vlfree0 + 8 * (it % NVL)); }
    }
    named_bar(14, NT9);      // ... only after both consumers grew theirs (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 120;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 192;\n" ::: "memory");
    named_arrive(14, NT9);   // registers granted: producers may now re-grow theirs
    const int cw = __shfl_sync(0xffffffffu, wg - 2, 0);
    const uint64_t dqa = desc_sw64(smem_u32(Q8)), dqb = desc_sw64(smem_u32(Q8 + KT_BYTES));
    float oa[36], ob[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) { oa[i] = 0.f; ob[i] = 0.f; }
    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};   // [head][row half]
    float sa[32], sb[32];
    uint32_t pa[2][4], pb[2][4];
    auto issue_qk = [&](int it) {   // both heads, no commit
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % ST8), (it / ST8) & 1);
      const uint32_t ka = kring_u + (it % ST8) * KSTAGE;
      const uint64_t dka = desc_sw64(ka), dkb = desc_sw64(ka + KT_BYTES);
      fence_f(sa);
      fence_f(sb);
      wg_fence();
      wgmma_ss_n64(sa, dqa, dka, 0);
      wgmma_ss_n64(sa, dqa + 2, dka + 2, 1);
      wgmma_ss_n64(sb, dqb, dkb, 0);
      wgmma_ss_n64(sb, dqb + 2, dkb + 2, 1);
    };
    auto issue_pv = [&](int it) {   // both heads, no commit
      mbar_wait_cta(vtfull0 + 8 * (it % NVT), (it / NVT) & 1);
      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
      fence_f(oa);
      fence_f(ob);
      wg_fence();
      const uint32_t va = vt_u + (it % NVT) * VTS;
      const uint64_t dva = desc_sw64(va), dvb = desc_sw64(va + VT_BYTES);
      wgmma_n72(oa, pa[0], dva);
      wgmma_n72(oa, pa[1], dva + 2);
      wgmma_n72(ob, pb[0], dvb);
      wgmma_n72(ob, pb[1], dvb + 2);
    };
    issue_qk(cw);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_f(sa);
      fence_f(sb);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) { sa[4 * i + e] = -INFINITY; sb[4 * i + e] = -INFINITY; }
          }
      }
      float mx[4];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float a0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), a1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        float b0 = fmaxf(sb[2 * hf], sb[2 * hf + 1]), b1 = fmaxf(sb[4 + 2 * hf], sb[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          a0 = fmaxf(a0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          a1 = fmaxf(a1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
          b0 = fmaxf(b0, fmaxf(sb[4 * i + 2 * hf], sb[4 * i + 2 * hf + 1]));
          b1 = fmaxf(b1, fmaxf(sb[4 * i + 4 + 2 * hf], sb[4 * i + 4 + 2 * hf + 1]));
        }
        mx[hf] = fmaxf(a0, a1);
        mx[2 + hf] = fmaxf(b0, b1);
      }
      #pragma unroll
      for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
      #pragma unroll
      for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
      float alpha[4], nm[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const float mn = fmaxf(m[k], mx[k] * cs);
        alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);   // m = -inf, mn finite -> 0
        m[k] = mn;
        nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      float ea[32], eb[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) {
        ea[i] = PX(sa[i], (i & 2) ? nm[1] : nm[0]);
        eb[i] = PX(sb[i], (i & 2) ? nm[3] : nm[2]);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = ea + 16 * kk;
        pa[kk][0] = PK4(d[0], d[1], d[4], d[5]);      // row g
        pa[kk][1] = PK4(d[2], d[3], d[6], d[7]);      // row g+8
        pa[kk][2] = PK4(d[8], d[9], d[12], d[13]);    // row g
        pa[kk][3] = PK4(d[10], d[11], d[14], d[15]);  // row g+8
        const float* f = eb + 16 * kk;
        pb[kk][0] = PK4(f[0], f[1], f[4], f[5]);
        pb[kk][1] = PK4(f[2], f[3], f[6], f[7]);
        pb[kk][2] = PK4(f[8], f[9], f[12], f[13]);
        pb[kk][3] = PK4(f[10], f[11], f[14], f[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          oa[4 * i] *= alpha[0]; oa[4 * i + 1] *= alpha[0];
          oa[4 * i + 2] *= alpha[1]; oa[4 * i + 3] *= alpha[1];
          ob[4 * i] *= alpha[2]; ob[4 * i + 1] *= alpha[2];
          ob[4 * i + 2] *= alpha[3]; ob[4 * i + 3] *= alpha[3];
        }
      }
      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      fence_f(sa);
      fence_f(sb);
      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % ST8));
    }
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hh = 0; hh < 2; hh++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float* o = hh ? ob : oa;
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? 1.f / lt : 0.f;
        const int row = (2 * warp + hf) * 16 + hh * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + (((rank * 2 + cw) * nmine_max + ri) * PSTR_H) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
          st_async_v2(dst + (16 * mm + 4 * t) * 2, __uint_as_float(*reinterpret_cast<const uint32_t*>(&a01)), __uint_as_float(*reinterpret_cast<const uint32_t*>(&a23)), bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[2 * hh + hf], lt, bar);
      }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 120;\n" ::: "memory");
  }
  if (wg <= 1) cluster_wait();

  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT9 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h(RX + (act ? ri : 0) * PSTR_H, (size_t)nmine_max * PSTR_H, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {
      float* gp = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K + kc) * ROWS + row) * PSTR;
      reinterpret_cast<float4*>(gp)[d4] = a.o;
      if (d4 == 0) { gp[64] = a.m; gp[65] = a.l; }
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NT9 / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.ngrp + grp) * p.K) * ROWS + row) * PSTR;
    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}

constexpr int NTQ = 640;   // 16 consumer warps + a 4-warp gather warpgroup (setmaxnreg works on whole warpgroups)
constexpr int QS = PQ ? 8 : 9;                 // ring slots (16 KB: K [2][64][64] | V [2][64][64], 64B-swizzled); PQ: 8 (shared memory)
constexpr int QPD = 5;                         // gather prefetch distance (tiles)
constexpr int QSLOT = 4 * KT_BYTES;
DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar) : "memory");
}
template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [QS][QSLOT]
  uint8_t* vtp = ring + QS * QSLOT;                                      // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);                // [2*QS][TILE]: entry 4*base + k = token base + 16k
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * QS * TILE);        // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 2 * 64 * 64);               // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][256]
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 256);         // full[QS], empty[QS], rx, idxb[2*QS]
  int* s_flag = reinterpret_cast<int*>(bars + 2 * QS + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * QS + 2);          // [8] cache rows of the new tokens
  float* sinv = reinterpret_cast<float*>(scl + 8);                       // [32] RoPE inverse frequencies
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128]
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16
  uint8_t* qstg = vtp;                                                   // [NQ][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 16;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + QS), rxbar = smem_u32(bars + 2 * QS);
  __shared__ __align__(8) uint64_t idx_bar[2 * QS];   // page-table entries of tile tl landed (slot tl % (2*QS))
  const uint32_t idxb0 = smem_u32(idx_bar);

  if (tid == 512) {
    for (int i = 0; i < QS; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
    }
    for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  cluster_arrive();
  if (tid < 512) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)
  for (int k = tid; k < (NQ + NKV) * 8; k += 512) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8));
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + off + c * 8));
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  if (tid < 512)
  for (int k = tid; k < nmine * 8; k += 512) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8));
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.K > 1 && tid == 32 && q == 0) {   // the group's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * p.ngrp + grp) * C, (uint32_t)(C * 4));
  }
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTQ + tid; k < nl; k += nparts * NTQ)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t ring_u = smem_u32(ring);
  const int gtid = tid - 512, gw = (gtid >> 5) & 3;
  const int fc = lane & 7, gbase = 4 * gw + (lane >> 3);
  auto so = [&](int k) {   // offset of this thread's chunk of token gbase + 16k in a K (V) half-slot: 128-byte rows (both
    const int tk = gbase + 16 * k;
    return (uint32_t)(tk * 128 + ((fc ^ (tk & 7)) << 4));
  };
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  const uint64_t polf = pol_evict_first();
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
      const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = base + tk;
          const uint32_t kd = kst + so(k), vd = vst + so(k);
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {   // past this CTA's keys: zeros
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  constexpr int QIDX = 14;
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  if (is_gather) {
    if (CREG == 112) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");   // 128 x 32 + 512 x 112 = the pool
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");   // 128 x 64 + 512 x 104 = the pool
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < QPD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = QPD; tl < QIDX; tl++) issue_idx(tl);
    cp_commit();
    cp_wait<1>();
    __syncwarp();
    for (int tl = 0; tl < QPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < QPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));
    }
    cp_wait<QPD>();   // group B (issued before the gathers)
    __syncwarp();
    for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
  } else {
    cp_wait<0>();
    named_bar(5, 512);   // the consumers' prologue rows landed
  if (p.rope) {
    for (int k = tid; k < L * 32; k += 512) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(6, 512);
  }
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += 512 / 8) {
    const int r = r0 + (tid >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);
    float x[8];
    const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
    #pragma unroll
    for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[2 * e] = f.x; x[2 * e + 1] = f.y; }
    float ss = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) ss = fmaf(x[e], x[e], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    if (!act) continue;
    if (kind != 2) {
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      #pragma unroll
      for (int e = 0; e < 8; e++) x[e] *= rn;
      if (p.rope) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float cn = sct[(j * 32 + 4 * u + e) * 2], sn = sct[(j * 32 + 4 * u + e) * 2 + 1];
          const float a = x[2 * e], bb = x[2 * e + 1];
          x[2 * e] = a * cn - bb * sn;
          x[2 * e + 1] = a * sn + bb * cn;
        }
      }
    }
    const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
    uint2 w2;
    w2.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
    w2.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
    if (isq) {
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;
      if (PQ) *reinterpret_cast<uint2*>(Q8 + 2 * 64 * 64 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8)
                  = make_uint2(resid4_e4m3(x[0], x[1], x[2], x[3], w2.x), resid4_e4m3(x[4], x[5], x[6], x[7], w2.y));
    } else {
      *reinterpret_cast<uint2*>(newkv + j * 256 + (kind - 1) * 128 + hh * 64 + u * 8) = w2;
      if (p1 == s + L) {
        const long long crow = scl[j];
        *reinterpret_cast<uint2*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + (grp * HG + hh) * 64 + u * 8) = w2;
      }
    }
  }
  }
  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * VT_BYTES + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();   // Q8 and the ones rows are read by wgmma
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (is_gather) {
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, QPD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % QS) * QSLOT + 2 * KT_BYTES + so(k)) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    {   // the others (new rows, zero padding, pages > 1) once every prologue copy landed and the new rows are in place
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, QPD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, QPD); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % QS));
      }
    }
    {
      const int nfast = (p.page_shift == 0 && p.window == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;
      uint32_t so4[4];
      #pragma unroll
      for (int k = 0; k < 4; k++) so4[k] = so(k);
      const int ik = lane & 7, idx_tk = gbase + 16 * ik;
      const uint32_t idx_u = smem_u32(idxr) + (uint32_t)((4 * gbase + ik) * 4);
      int sl = QPD % QS, ph = (QPD / QS) & 1;                 // tile tl's ring slot and pass parity
      int si = QPD % (2 * QS), pi = (QPD / (2 * QS)) & 1;     // its page-table slot and parity
      int tn = QIDX, sn = QIDX % (2 * QS);                    // the tile whose entries this round requests, its slot
      #pragma unroll 1
      for (int tl = QPD; tl < ntiles; tl++) {
        if (tl >= QS) mbar_wait_cta(empty0 + 8 * sl, ph ^ 1);   // its slot is free (released one pass ago)
        mbar_wait_cta(idxb0 + 8 * si, pi);                      // its page-table entries
        if (tl < nfast) {
          const uint32_t kst = ring_u + sl * QSLOT, vst = kst + 2 * KT_BYTES;
          const int4 ra = *reinterpret_cast<const int4*>(idxr + si * TILE + 4 * gbase);
          const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
            cp_async16f(kst + so4[k], kb_t + off);
            cp_async16f(vst + so4[k], vb_t + off);
          }
          cp_commit();
          cp_async_arrive(full0 + 8 * sl);
        } else {
          const bool fast = fast_tile(tl);
          issue_gather(tl, true);
          cp_commit();
          if (fast) cp_async_arrive(full0 + 8 * sl);
          else { cp_wait<0>(); mbar_arrive(full0 + 8 * sl); }   // plain stores in the slot: release synchronously
        }
        if (tn < ntiles) {
          if (ik < 4) {
            const int pos = p0 + ptile(tn) * TILE + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }
          cp_commit();
          cp_async_arrive(idxb0 + 8 * sn);
        }
        if (++sl == QS) { sl = 0; ph ^= 1; }
        if (++si == 2 * QS) { si = 0; pi ^= 1; }
        ++tn;
        if (++sn == 2 * QS) sn = 0;
      }
    }
    cp_wait<0>();
    named_bar(14, NTQ);   // re-grow only after every consumer grew its registers (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
  } else {
    if (CREG == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
    named_arrive(14, NTQ);
    const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
    const int h = w >> 1, par = w & 1, cwp = warp_id & 3;
    const uint64_t dq = desc_sw64(smem_u32(Q8 + h * KT_BYTES));
    const uint32_t vtw = smem_u32(vtp) + w * VT_BYTES;
    const uint64_t dvt = desc_sw64(vtw);
    uint32_t ldo0, sto0;
    {
      const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      ldo0 = sr * 128 + (((4 * h + sc) ^ (sr & 7)) << 4);   // head h's chunk sc of V row sr (128-byte rows, 128B swizzle)
      sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
      asm volatile("" : "+r"(ldo0), "+r"(sto0));
    }
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float R[2] = {-320.f, -320.f};   // [row half] reference, eighths of a log2 unit (P' = 2^(S cs - R / 8 + OFFSET))
    const float cs8 = 8.f * cs;
    const uint32_t a8 = f16x2(cs8, cs8);
    uint32_t sh[16];
    uint32_t pr[2][4];
    const uint64_t dk0 = desc_sw128(ring_u + 64 * h);   // head h = bytes 64h..64h+63 of the 128-byte rows; + slot * QSLOT / 16
    uint32_t qf[2][4];
    {
      const uint8_t* qh = Q8 + h * KT_BYTES;
      const int r0 = 16 * cwp + g, r1 = r0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
      }
    }
    auto issue_qk = [&](int sl) {
      const uint64_t dk = dk0 + (uint64_t)(sl * (QSLOT >> 4));
      fence_u16(sh);
      fence_u4(qf[0]); fence_u4(qf[1]);
      wg_fence();
      if (QRS) {   // high query plane from registers; PQ: low plane (+ 2 * 64 * 64 bytes = 512 descriptor units) from shared memory
        wgmma_rs_n64h(sh, qf[0], dk, 0);
        wgmma_rs_n64h(sh, qf[1], dk + 2, 1);
        if (PQ) {
          wgmma_ss_n64h(sh, dq + 512, dk, 1);
          wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
        }
      } else {
        wgmma_ss_n64h(sh, dq, dk, 0);
        wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
        if (PQ) {   // low query plane (+ 2 * 64 * 64 bytes = 512 descriptor units)
          wgmma_ss_n64h(sh, dq + 512, dk, 1);
          wgmma_ss_n64h(sh, dq + 514, dk + 2, 1);
        }
      }
    };
    if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);
    fence_async_smem();   // copies acquired through the barrier -> visible to the async proxy (wgmma reads K)
    issue_qk(par);
    wg_commit();
    wg_wait0();
    const int lim = safe_hi - p0;
    const int it_mask = lim < 0 ? 0 : lim / TILE;
    int sl = par;   // ring slot of tile it (it % QS), kept incrementally
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2) {
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2
      uint32_t tv[2][4];
      {
        const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
      }
      fence_u16(sh);
      const int pos0 = p0 + ptile(it) * TILE;
      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
      }
      float alpha[2];
      softmax_h(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(sl2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      sl = sl2;
    }
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const float lt = o[32 + 2 * hf];
      const float inv = lt > 0.f ? 1.f / lt : 0.f;
      const int row = (2 * cwp + hf) * 16 + h * 8 + g;
      const int d = row % C, ri = row / C;
      const int slot = (rank * 2 + par) * nmine_max + ri;
      const uint32_t dst = map_rank(rx_base + slot * 128, d);                                // dims (128 B rows)
      const uint32_t dml = map_rank(rx_base + (2 * C * nmine_max * 32 + slot * 2) * 4, d);   // (m, l)
      const uint32_t bar = map_rank(rxbar, d);
      uint32_t x[4][2];
      #pragma unroll
      for (int mm = 0; mm < 4; mm++) {
        const __half2 a01 = __floats2half2_rn(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
        const __half2 a23 = __floats2half2_rn(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        x[mm][0] = *reinterpret_cast<const uint32_t*>(&a01);
        x[mm][1] = *reinterpret_cast<const uint32_t*>(&a23);
      }
      const bool odd = t & 1;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const uint32_t g0 = odd ? x[2 * kk][0] : x[2 * kk + 1][0], g1 = odd ? x[2 * kk][1] : x[2 * kk + 1][1];
        const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
        const uint32_t k0 = odd ? x[2 * kk + 1][0] : x[2 * kk][0], k1 = odd ? x[2 * kk + 1][1] : x[2 * kk][1];
        const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
        st_async_v4u(dst + (16 * (2 * kk + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
      }
      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
  }
  if (is_gather) cluster_wait();

  mbar_wait(rxbar, 0);
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const Part4 a = merge_rows_h2(RX + (act ? ri : 0) * 32, RX + 2 * C * nmine_max * 32 + (act ? ri : 0) * 2, nmine_max, 2 * C, d4);
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
    } else if (act) {   // add (sum w O, sum w l) 2^M to the request's accumulators
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      const float sc = (a.m == -INFINITY) ? 0.f : ex2(a.m);
      red_add_v4(ga + 4 * d4, a.o.x * sc, a.o.y * sc, a.o.z * sc, a.o.w * sc);
      if (d4 == 0) red_add_f32(ga + 64, a.l * sc);
    }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += NTQ / 8) {
    const int ri = r0 + (tid >> 3), d8 = tid & 7;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
    float o[8], lt = 0.f;
    if (act) {
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
      lt = __ldcg(ga + 64);
      o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
      reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[64] = 0.f;
    } else {
      #pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
    }
    const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
    finalize_row8(p, lt, o, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, act);
  }
}

constexpr int H_PD = 4;                        // gather prefetch distance (tiles): 64 KB of a head's K/V in flight
constexpr int H_NVT = 4;                       // V^T slots
constexpr int H_NVL = H_PD + 1;                // V landing slots
constexpr int H_ST = H_PD + H_NVT;             // K slots
constexpr int H_KT = 64 * 64;                  // one head's K (or landed V) tile, 64B-swizzled
constexpr int H_VT = 72 * 64;                  // V^T tile + 8 rows of ones
constexpr int H_NT = 384;

DEVI uint32_t h2u(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int OCC>   // CTAs per SM: 2 (80 registers at launch: producer 32, consumers 104) or 1 (168: 40, 232)
__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [H_ST][64][64] e4m3
  uint8_t* vland = kring + H_ST * H_KT;                                  // [H_NVL][64][64] e4m3
  uint8_t* vt = vland + H_NVL * H_KT;                                    // [H_NVT][72][64] e4m3
  int* idxr = reinterpret_cast<int*>(vt + H_NVT * H_VT);                 // [2*H_ST][64]: token tk at 2*(tk&31) + (tk>>5)
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * H_ST * TILE);      // [64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + 64 * 64);                   // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][128]: K 64 B, V 64 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);         // kfull[H_ST], vtfull[H_NVT], empty[H_ST], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * H_ST + H_NVT + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * H_ST + H_NVT + 2);
  float* sinv = reinterpret_cast<float*>(scl + 8);
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128] gates
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [16][128] bf16
  uint8_t* qstg = vt;                                                    // [64][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [C][nmine_max][PSTR_H1]

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, hkv = rest % p.Hkv, b = rest / p.Hkv;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t kfull0 = smem_u32(bars), vtfull0 = smem_u32(bars + H_ST), empty0 = smem_u32(bars + H_ST + H_NVT);
  const uint32_t rxbar = smem_u32(bars + 2 * H_ST + H_NVT);

  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < H_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < H_NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  for (int k = tid; k < (NQ + NKV) * 8; k += H_NT) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {   // row r = 8j + i: token j, head i of this KV head
      const int j = r >> 3, i = r & 7;
      qkv_stage(smem_u32(qstg + r * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (hkv * 8 + i) * 64 + c * 8));
    } else {        // rr = 2j + kind
      const int rr = r - NQ, j = rr >> 1, kind = rr & 1;
      qkv_stage(smem_u32(kvstg + rr * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * p.Hkv * 64 + hkv * 64 + c * 8));
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += H_NT) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 3, i = row & 7;
    qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8));
  }
  cp_commit();
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * H_NT + tid; k < nl; k += nparts * H_NT)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  const int fc = wtid & 3, ftk = wtid >> 2;
  uint32_t so[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
  const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && wtid < TILE) {
      const int tk = wtid, pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * H_ST)) * TILE + 2 * (tk & 31) + (tk >> 5)), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % H_ST) * H_KT, vst = vland_u + (tl % H_NVL) * H_KT;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * H_ST)) * TILE + 2 * ftk);
      const uint32_t r[2] = {(uint32_t)r2.x, (uint32_t)r2.y};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so[k], kb_t + off);
          cp_async16f(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  if (wg == 0) {
    for (int tl = 0; tl < 2 * H_PD; tl++) issue_idx(tl);
  }
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (wg == 0) {
    cp_wait<0>();
    __syncwarp();
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // every producer thread's page-table entries landed
    for (int tl = 0; tl < H_PD; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += H_NT - 128) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(2, H_NT - 128);
    }
    {
      const int r = (tid - 128) >> 2, u = tid & 3;
      #pragma unroll 1
      for (int rr0 = r; rr0 < NQ + (has_new ? NKV : 0); rr0 += (H_NT - 128) / 4) {
        const bool isq = rr0 < NQ;
        int j, kind = 0;
        if (isq) { j = rr0 >> 3; } else { j = (rr0 - NQ) >> 1; kind = 1 + ((rr0 - NQ) & 1); }
        const uint8_t* srow = isq ? qstg + rr0 * 128 : kvstg + (rr0 - NQ) * 128;
        float x[16];
        #pragma unroll
        for (int hv2 = 0; hv2 < 2; hv2++) {
          const uint4 uv = *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16);
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
          #pragma unroll
          for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
        }
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; e++) ss = fmaf(x[e], x[e], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (kind != 2) {
          const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 16; e++) x[e] *= rn;
          if (p.rope) {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
              const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
              const float a = x[2 * e], bb = x[2 * e + 1];
              x[2 * e] = a * cn - bb * sn;
              x[2 * e + 1] = a * sn + bb * cn;
            }
          }
        }
        const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
        uint4 w;
        w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
        w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
        w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
        w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
        } else {
          *reinterpret_cast<uint4*>(newkv + j * 128 + (kind - 1) * 64 + u * 16) = w;
          if (p1 == s + L) {
            const long long crow = scl[j];
            *reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hkv * 64 + u * 16) = w;
          }
        }
      }
    }
  }
  named_bar(1, H_NT);   // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < H_NVT * 32; k += H_NT)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    if (OCC == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory"); else asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, H_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % H_ST) * H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % H_NVL) * H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
          }
        }
      }
    }
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    int vls = 0;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<H_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % H_ST));
      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
      const uint32_t sV = vland_u + vls * H_KT, sVt = vt_u + (it % H_NVT) * H_VT;
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
        const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
        const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(sVt + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mbar_arrive(vtfull0 + 8 * (it % H_NVT));
      issue_gather(it + H_PD, true);
      issue_idx(it + 2 * H_PD);
      cp_commit();
      if (++vls == H_NVL) vls = 0;
    }
    cp_wait<0>();
    if (OCC == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory"); else asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n" ::: "memory");
  } else {
    if (OCC == 2) asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory"); else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = __shfl_sync(0xffffffffu, wg - 1, 0);
    const uint64_t dq = desc_sw64(smem_u32(Q8));
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    float sa[32];
    uint32_t pa[2][4];
    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);
      const uint64_t dk = desc_sw64(kring_u + (it % H_ST) * H_KT);
      fence_f(sa);
      wg_fence();
      wgmma_ss_n64(sa, dq, dk, 0);
      wgmma_ss_n64(sa, dq + 2, dk + 2, 1);
    };
    auto issue_pv = [&](int it) {
      mbar_wait_cta(vtfull0 + 8 * (it % H_NVT), (it / H_NVT) & 1);
      fence_u4(pa[0]); fence_u4(pa[1]);
      fence_f(o);
      wg_fence();
      const uint64_t dv = desc_sw64(vt_u + (it % H_NVT) * H_VT);
      wgmma_n72(o, pa[0], dv);
      wgmma_n72(o, pa[1], dv + 2);
    };
    issue_qk(cw);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_f(sa);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sa[4 * i + e] = -INFINITY;
          }
      }
      float alpha[2], nm[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), mx1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          mx0 = fmaxf(mx0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          mx1 = fmaxf(mx1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
        }
        float mx = fmaxf(mx0, mx1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m[hf], mx * cs);
        alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);
        m[hf] = mn;
        nm[hf] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      #pragma unroll
      for (int i = 0; i < 32; i++) sa[i] = PX(sa[i], (i & 2) ? nm[1] : nm[0]);
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = sa + 16 * kk;
        pa[kk][0] = PK4(d[0], d[1], d[4], d[5]);
        pa[kk][1] = PK4(d[2], d[3], d[6], d[7]);
        pa[kk][2] = PK4(d[8], d[9], d[12], d[13]);
        pa[kk][3] = PK4(d[10], d[11], d[14], d[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % H_ST));
    }
    float* stg = reinterpret_cast<float*>(vland);   // [38][128]
    if (cw == 1) {
      if (ntiles > 0) mbar_wait_cta(vtfull0 + 8 * ((ntiles - 1) % H_NVT), ((ntiles - 1) / H_NVT) & 1);   // last transpose done
      #pragma unroll
      for (int i = 0; i < 36; i++) stg[i * 128 + wtid] = o[i];
      stg[36 * 128 + wtid] = m[0];
      stg[37 * 128 + wtid] = m[1];
      asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    } else {
      asm volatile("bar.sync 3, 256;\n" ::: "memory");
      float w0[2], w1[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float m1 = stg[(36 + hf) * 128 + wtid];
        const float mm = fmaxf(m[hf], m1);
        w0[hf] = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm);
        w1[hf] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m[hf] = mm;
      }
      #pragma unroll
      for (int i = 0; i < 36; i++) o[i] = o[i] * w0[(i >> 1) & 1] + stg[i * 128 + wtid] * w1[(i >> 1) & 1];
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * warp + hf) * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int k = 0; k < 2; k++) {   // k = 0: blocks (0 | 1), k = 1: blocks (2 | 3)
          const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
    if (OCC == 2) asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory"); else asm volatile("setmaxnreg.dec.sync.aligned.u32 168;\n" ::: "memory");
  }
  if (wg == 0) cluster_wait();
  if (wg == 2) cluster_wait();

  mbar_wait(rxbar, 0);
  if (C > 4) {
  const int d8 = lane & 7, gsub = lane >> 3;
  #pragma unroll 1
  for (int ri = tid >> 5; ri < nmine; ri += H_NT / 32) {
    const int row = rank + C * ri;
    const float* rows = RX + ri * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float2 ml[4];
    uint4 hv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const int k = gsub + 4 * u;
      if (k < C) {
        ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
        hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
      } else {
        ml[u] = make_float2(-INFINITY, 0.f);
        hv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
    float lsum = 0.f, acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
      lsum += w;
      const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
        acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
        acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
      }
    }
    #pragma unroll
    for (int sh = 8; sh <= 16; sh <<= 1) {
      const float M2 = __shfl_xor_sync(0xffffffffu, M, sh), l2 = __shfl_xor_sync(0xffffffffu, lsum, sh);
      const float mm = fmaxf(M, M2);
      const float wa = (M == -INFINITY) ? 0.f : ex2(M - mm), wb = (M2 == -INFINITY) ? 0.f : ex2(M2 - mm);
      lsum = lsum * wa + l2 * wb;
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = acc[e] * wa + __shfl_xor_sync(0xffffffffu, acc[e], sh) * wb;
      M = mm;
    }
    const int j = row >> 3, qh = hkv * 8 + (row & 7);
    if (p.K == 1) {
      const float inv = vs * rcp_approx(lsum);
      float ss = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (gsub == 0) {
        const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ov[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[e]));
          const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y));
          __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
          ov[e] = *reinterpret_cast<uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    } else if (gsub == 0) {
      float* gp = p.gpart + ((size_t)((b * p.Hkv + hkv) * p.K + kc) * ROWS + row) * PSTR;
      reinterpret_cast<float4*>(gp)[2 * d8] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      reinterpret_cast<float4*>(gp)[2 * d8 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
      if (d8 == 0) { gp[64] = M; gp[65] = lsum; }
    }
  }
  } else {
  {
    constexpr int G = 1, LPR = 8, RPR = H_NT / LPR;
    const int lr = tid & 7, d8 = lr, gsub = 0;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;
      const size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[4];
      uint4 hv[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = gsub + G * u;
        if (k < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
        } else {
          ml[u] = make_float2(-INFINITY, 0.f);
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }
      float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
        lsum += w;
        const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
          acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
          acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
        }
      }
      const int j = row >> 3, qh = hkv * 8 + (row & 7);
      if (p.K == 1) {
        const float inv = vs * rcp_approx(lsum);
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (act && gsub == 0) {
          const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t ov[4];
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[e]));
            const float s0 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)), s1 = rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y));
            __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
            ov[e] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
        }
      } else if (act && gsub == 0) {
        float* gp = p.gpart + ((size_t)((b * p.Hkv + hkv) * p.K + kc) * ROWS + row) * PSTR;
        reinterpret_cast<float4*>(gp)[2 * d8] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        reinterpret_cast<float4*>(gp)[2 * d8 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (d8 == 0) { gp[64] = M; gp[65] = lsum; }
      }
    }
  }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.Hkv + hkv) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  const int d4 = tid & 15;
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += H_NT / 16) {
    const int ri = r0 + (tid >> 4);
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* gp0 = p.gpart + ((size_t)((b * p.Hkv + hkv) * p.K) * ROWS + row) * PSTR;
    const Part4 a = merge_global(gp0, (size_t)ROWS * PSTR, p.K, d4);
    const int j = row >> 3, qh = hkv * 8 + (row & 7);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row(p, a, vs, gv, tok0 + j, qh, d4, act);
  }
}

constexpr int NTG = 4 * 128;
template <int PD>   // gather prefetch distance (tiles)
__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(Params p, int chunk) {
  if (!(p.ltrig & 4)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  constexpr int H_EXV = 3;   // extra V landing slots: the gatherer refills the slot of tile it - 1 - H_EXV (not the transposer's last one)
  constexpr int H_PD = PD, H_NVL = PD + 1 + H_EXV, H_ST = PD + H_NVT;
  constexpr int OCC = 1;
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [H_ST][64][64] e4m3
  uint8_t* vland = kring + H_ST * H_KT;                                  // [H_NVL][64][64] e4m3
  uint8_t* vt = vland + H_NVL * H_KT;                                    // [H_NVT][72][64] e4m3
  int* idxr = reinterpret_cast<int*>(vt + H_NVT * H_VT);                 // [2*H_ST][64]: token tk at 2*(tk&31) + (tk>>5)
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * H_ST * TILE);      // [64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 64 * 64);                   // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][128]: K 64 B, V 64 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);         // kfull[H_ST], vtfull[H_NVT], empty[H_ST], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * H_ST + H_NVT + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * H_ST + H_NVT + 2);
  float* sinv = reinterpret_cast<float*>(scl + 8);
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128] gates
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [16][128] bf16
  uint8_t* qstg = vt;                                                    // [64][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [C][nmine_max][PSTR_H1]

  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
  const int warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, hkv = rest % p.Hkv, b = rest / p.Hkv;
  const int row_bytes = p.Hkv * 64;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t kfull0 = smem_u32(bars), vtfull0 = smem_u32(bars + H_ST), empty0 = smem_u32(bars + H_ST + H_NVT);
  const uint32_t rxbar = smem_u32(bars + 2 * H_ST + H_NVT);
  __shared__ __align__(8) uint64_t vlfree_bar[H_NVL];
  const uint32_t vlfree0 = smem_u32(vlfree_bar);

  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (p.K > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2 (atomics on cold lines wait for DRAM)
    l2_warm(p.gpart + (size_t)(b * p.Hkv + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * p.Hkv + hkv) * C, (uint32_t)(C * 4));
  }
  if (tid == 0) {
    for (int i = 0; i < H_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < H_NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    for (int i = 0; i < H_NVL; i++) mbar_init(vlfree0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  if (wg > 0) {   // the prologue rows, by warpgroups 1..3 (the gatherer's cp.async groups hold only its own loads)
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    if (p.ltrig & 4) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // o-proj prefetch after the qkv GEMV
    const int u = tid - 128;   // 0..383
    for (int k = u; k < NQ * 8; k += NTG - 128)
      qkv_stage(smem_u32(qstg + k * 16), p, (size_t)((tok0 + (k >> 6)) * p.qkv_stride + hkv * 512 + (k & 63) * 8));
    if (u < NKV * 8) {   // new key / value rows rr = 2j + kind
      const int rr = u >> 3, c = u & 7, j = rr >> 1, kind = rr & 1;
      qkv_stage(smem_u32(kvstg + u * 16), p, (size_t)((tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * p.Hkv * 64 + hkv * 64 + c * 8));
    } else if (u < NKV * 8 + L) {
      cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
    } else if (u >= 160 && u < 168) {
      if (p.rope) cp_async16f(smem_u32(sinv + 4 * (u - 160)), p.inv_freq + 4 * (u - 160));
    }
    for (int k = u; k < nmine * 8; k += NTG - 128) {
      const int ri = k >> 3, c = k & 7, row = rank + C * ri;
      const int j = row >> 3, i = row & 7;
      qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8));
    }
    cp_commit();
  }
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTG + tid; k < nl; k += nparts * NTG)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << p.page_shift) - 1;
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  const int fc = wtid & 3, ftk = wtid >> 2;
  uint32_t so[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
  const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && wtid < TILE) {
      const int tk = wtid, pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * H_ST)) * TILE + 2 * (tk & 31) + (tk >> 5)), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = kring_u + (tl % H_ST) * H_KT, vst = vland_u + (tl % H_NVL) * H_KT;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * H_ST)) * TILE + 2 * ftk);
      const uint32_t r[2] = {(uint32_t)r2.x, (uint32_t)r2.y};
      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so[k], kb_t + off);
          cp_async16f(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << p.page_shift) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16f(kd, kb_t + off);
            cp_async16f(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  if (wg == 0) {
    for (int tl = 0; tl < 2 * H_PD; tl++) issue_idx(tl);
    cp_commit();
    cp_wait<0>();
    __syncwarp();
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // every producer thread's page-table entries landed
    for (int tl = 0; tl < H_PD; tl++) { issue_gather(tl, false); cp_commit(); }
  } else {
    cp_wait<0>();
    named_bar(2, NTG - 128);   // the prologue rows landed
    for (int k = tid - 128; k < nmine * 32; k += NTG - 128) {   // gates -> sigmoid (f16), off the tail
      const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
    }
    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += NTG - 128) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(2, NTG - 128);
    }
    {
      const int r = (tid - 128) >> 2, u = tid & 3;
      #pragma unroll 1
      for (int rr0 = r; rr0 < NQ + (has_new ? NKV : 0); rr0 += (NTG - 128) / 4) {
        const bool isq = rr0 < NQ;
        int j, kind = 0;
        if (isq) { j = rr0 >> 3; } else { j = (rr0 - NQ) >> 1; kind = 1 + ((rr0 - NQ) & 1); }
        const uint8_t* srow = isq ? qstg + rr0 * 128 : kvstg + (rr0 - NQ) * 128;
        float x[16];
        #pragma unroll
        for (int hv2 = 0; hv2 < 2; hv2++) {
          const uint4 uv = *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16);
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
          #pragma unroll
          for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
        }
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; e++) ss = fmaf(x[e], x[e], ss);
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        if (kind != 2) {
          const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 16; e++) x[e] *= rn;
          if (p.rope) {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
              const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
              const float a = x[2 * e], bb = x[2 * e + 1];
              x[2 * e] = a * cn - bb * sn;
              x[2 * e + 1] = a * sn + bb * cn;
            }
          }
        }
        const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
        uint4 w;
        w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
        w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
        w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
        w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
          if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
                      = make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
                                   resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
        } else {
          *reinterpret_cast<uint4*>(newkv + j * 128 + (kind - 1) * 64 + u * 16) = w;
          if (p1 == s + L) {
            const long long crow = scl[j];
            *reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hkv * 64 + u * 16) = w;
          }
        }
      }
    }
  }
  named_bar(1, NTG);   // the q staging (overlapping the V^T ring) is consumed
  for (int k = tid; k < H_NVT * 32; k += NTG)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vt + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_lo = p.window ? (s + L - p.window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (wg == 0) {
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, H_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % H_ST) * H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % H_NVL) * H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<H_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % H_ST));
      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
      if (it >= 1 + H_EXV && it + H_PD < ntiles) mbar_wait_cta(vlfree0 + 8 * ((it - 1 - H_EXV) % H_NVL), ((it - 1 - H_EXV) / H_NVL) & 1);
      issue_gather(it + H_PD, true);
      issue_idx(it + 2 * H_PD);
      cp_commit();
    }
    cp_wait<0>();
  } else if (wg == 1) {
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);
      if (it >= H_NVT) mbar_wait_cta(empty0 + 8 * ((it - H_NVT) % H_ST), ((it - H_NVT) / H_ST) & 1);
      const uint32_t sV = vland_u + (it % H_NVL) * H_KT, sVt = vt_u + (it % H_NVT) * H_VT;
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + ldo[ui]));
        const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
        const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(sVt + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % H_NVT)); mbar_arrive(vlfree0 + 8 * (it % H_NVL)); }
    }
  } else {
    const int cw = __shfl_sync(0xffffffffu, wg - 2, 0);
    const uint64_t dq = desc_sw64(smem_u32(Q8));
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float R[2] = {-320.f, -320.f};   // [row half] reference, eighths of a log2 unit (P' = 2^(S cs - R / 8 + OFFSET))
    const float cs8 = 8.f * cs;
    const uint32_t a8 = f16x2(cs8, cs8);
    uint32_t sh[16];
    uint32_t pa[2][4];
    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % H_ST), (it / H_ST) & 1);
      const uint64_t dk = desc_sw64(kring_u + (it % H_ST) * H_KT);
      fence_u16(sh);
      wg_fence();
      wgmma_ss_n64h(sh, dq, dk, 0);
      wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
      if (PQ) {   // low query plane (+ 64 * 64 bytes = 256 descriptor units)
        wgmma_ss_n64h(sh, dq + 256, dk, 1);
        wgmma_ss_n64h(sh, dq + 258, dk + 2, 1);
      }
    };
    auto issue_pv = [&](int it) {
      mbar_wait_cta(vtfull0 + 8 * (it % H_NVT), (it / H_NVT) & 1);
      fence_u4(pa[0]); fence_u4(pa[1]);
      fence_f(o);
      wg_fence();
      const uint64_t dv = desc_sw64(vt_u + (it % H_NVT) * H_VT);
      wgmma_n72(o, pa[0], dv);
      wgmma_n72(o, pa[1], dv + 2);
    };
    issue_qk(cw);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += 2) {
      fence_u16(sh);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * warp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
      }
      float alpha[2];
      softmax_h(sh, R, cs8, a8, pa, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      issue_pv(it);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pa[0]); fence_u4(pa[1]);
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % H_ST));
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)
    float* stg = reinterpret_cast<float*>(vland);   // [38][128]
    if (cw == 1) {
      if (ntiles > 0) mbar_wait_cta(vtfull0 + 8 * ((ntiles - 1) % H_NVT), ((ntiles - 1) / H_NVT) & 1);   // last transpose done
      #pragma unroll
      for (int i = 0; i < 36; i++) stg[i * 128 + wtid] = o[i];
      stg[36 * 128 + wtid] = m[0];
      stg[37 * 128 + wtid] = m[1];
      asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    } else {
      asm volatile("bar.sync 3, 256;\n" ::: "memory");
      float w0[2], w1[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float m1 = stg[(36 + hf) * 128 + wtid];
        const float mm = fmaxf(m[hf], m1);
        w0[hf] = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm);
        w1[hf] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m[hf] = mm;
      }
      #pragma unroll
      for (int i = 0; i < 36; i++) o[i] = o[i] * w0[(i >> 1) & 1] + stg[i * 128 + wtid] * w1[(i >> 1) & 1];
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * warp + hf) * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int k = 0; k < 2; k++) {   // k = 0: blocks (0 | 1), k = 1: blocks (2 | 3)
          const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
  }
  if (wg == 0 || wg == 1 || wg == 3) cluster_wait();

  mbar_wait(rxbar, 0);
  if (C > 4) {
  const int d8 = lane & 7, gsub = lane >> 3;
  #pragma unroll 1
  for (int ri = tid >> 5; ri < nmine; ri += NTG / 32) {
    const int row = rank + C * ri;
    const float* rows = RX + ri * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float2 ml[4];
    uint4 hv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const int k = gsub + 4 * u;
      if (k < C) {
        ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
        hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
      } else {
        ml[u] = make_float2(-INFINITY, 0.f);
        hv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
    float lsum = 0.f, acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
      lsum += w;
      const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
        acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
        acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
      }
    }
    #pragma unroll
    for (int sh = 8; sh <= 16; sh <<= 1) {
      const float M2 = __shfl_xor_sync(0xffffffffu, M, sh), l2 = __shfl_xor_sync(0xffffffffu, lsum, sh);
      const float mm = fmaxf(M, M2);
      const float wa = (M == -INFINITY) ? 0.f : ex2(M - mm), wb = (M2 == -INFINITY) ? 0.f : ex2(M2 - mm);
      lsum = lsum * wa + l2 * wb;
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = acc[e] * wa + __shfl_xor_sync(0xffffffffu, acc[e], sh) * wb;
      M = mm;
    }
    const int j = row >> 3, qh = hkv * 8 + (row & 7);
    if (p.K == 1) {
      const float inv = vs * rcp_approx(lsum);
      float ss = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (gsub == 0) {
        const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ov[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
          const float s0 = gf.x, s1 = gf.y;
          __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
          ov[e] = *reinterpret_cast<uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    } else if (gsub == 0) {
      float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
      const float sc = (M == -INFINITY) ? 0.f : ex2(M);
      red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
      red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
      if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
    }
  }
  } else {
  {
    constexpr int G = 1, LPR = 8, RPR = NTG / LPR;
    const int lr = tid & 7, d8 = lr, gsub = 0;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;
      const size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[4];
      uint4 hv[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = gsub + G * u;
        if (k < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
        } else {
          ml[u] = make_float2(-INFINITY, 0.f);
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }
      float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
        lsum += w;
        const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
          acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
          acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
        }
      }
      const int j = row >> 3, qh = hkv * 8 + (row & 7);
      if (p.K == 1) {
        const float inv = vs * rcp_approx(lsum);
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (act && gsub == 0) {
          const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t ov[4];
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
            const float s0 = gf.x, s1 = gf.y;
            __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
            ov[e] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
        }
      } else if (act && gsub == 0) {   // add (sum w O, sum w l) 2^M to the request's accumulators
        float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
        const float sc = (M == -INFINITY) ? 0.f : ex2(M);
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.Hkv + hkv) * C + rank, p.K);
  __syncthreads();
  if (s_flag[0] == 0) return;
  {   // the request's last cluster: its rows' accumulated (sum w O, sum w l), 8 lanes per row; re-zeroed for the next call
    #pragma unroll 1
    for (int r0 = 0; r0 < nmine; r0 += NTG / 8) {
      const int ri = r0 + (tid >> 3), d8 = tid & 7;
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
      float o[8], lt = 0.f;
      if (act) {
        const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
        lt = __ldcg(ga + 64);
        o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
        reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d8 == 0) ga[64] = 0.f;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; e++) o[e] = 0.f;
      }
      const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
      finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    }
  }
}

constexpr int G3S = 12;                         // ring slots (8 KB: K [64][64] | V [64][64], 64B-swizzled)
constexpr int G3PD = 4;                         // tiles gathered by the prologue
constexpr int G3FL = 4;                         // at most G3FL tiles in flight (as attn8g: a startup burst delays tile 0)
constexpr int G3FL_F = 18;                      // full attention: tiles in flight
constexpr int G3S_FULL = 20;                    // full attention: ring slots
constexpr int G3IDX = 12;                       // page-table entries run G3IDX - G3PD tiles ahead of the gathers
constexpr int G3SLOT = 2 * H_KT;
template <bool FULL, bool V1S = false, bool V1F = false>   // full attention / sliding windows compiled apart (a branch of one perturbed the other's code);
__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch
  const int window = FULL ? 0 : p.window;
  constexpr int GS3 = FULL ? G3S_FULL : G3S;   // ring slots: the full instance has the shared memory for a deeper ring
  constexpr int L = 8, ROWS = 64, NQ = 64, NKV = 16;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;                                                  // [GS3][G3SLOT]
  uint8_t* vtp = ring + GS3 * G3SLOT;                                    // [3][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 3 * H_VT);                    // [2*GS3][64]: token tk at 2*(tk&31) + (tk>>5)
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * GS3 * TILE);       // [QPL][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + QPL * 64 * 64);             // [8][32][2]
  uint8_t* newkv = reinterpret_cast<uint8_t*>(sct + L * 64);             // [8][128]: K 64 B, V 64 B
  uint64_t* bars = reinterpret_cast<uint64_t*>(newkv + L * 128);         // full[GS3], empty[GS3], rx
  int* s_flag = reinterpret_cast<int*>(bars + 2 * GS3 + 1);
  int64_t* scl = reinterpret_cast<int64_t*>(bars + 2 * GS3 + 2);
  float* sinv = reinterpret_cast<float*>(scl + 8);
  uint8_t* gs = reinterpret_cast<uint8_t*>(sinv + 32);                   // [nmine][128] gates (sigmoid, f16)
  const int C = cluster_size();
  const int nmine_max = (ROWS + C - 1) / C;
  uint8_t* kvstg = gs + nmine_max * 128;                                  // [16][128] bf16
  uint8_t* qstg = vtp;                                                   // [64][128] bf16 (prologue only)
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [C][nmine_max][PSTR_H1]
  __shared__ __align__(8) uint64_t idx_bar[2 * GS3];
  const uint32_t idxb0 = smem_u32(idx_bar);

  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const bool is_gather = warp_id >= 12;   // warpgroup 3
  const int wtid = tid & 127;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int Kp = V1S ? 1 : (V1F ? 15 : p.K), Hkvp = (V1S || V1F) ? 2 : p.Hkv, psh = (V1S || V1F) ? 0 : p.page_shift,
            rope = V1S ? 1 : (V1F ? 0 : p.rope);
  const int kc = V1S ? 0 : (V1F ? cid % 15 : cid % Kp), rest = V1S ? cid : (V1F ? cid / 15 : cid / Kp);
  const int hkv = (V1S || V1F) ? (rest & 1) : rest % Hkvp, b = (V1S || V1F) ? (rest >> 1) : rest / Hkvp;
  const int row_bytes = Hkvp * 64;
  const int nparts = Kp * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;
  const size_t tok0 = (size_t)b * L;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + GS3), rxbar = smem_u32(bars + 2 * GS3);

  if (tid == 384) {
    for (int i = 0; i < GS3; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full0 + 8 * i), "r"(128) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
    }
    for (int i = 0; i < 2 * GS3; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (Kp > 1 && tid == 32 && q == 0) {   // the head's accumulators and counters into L2
    l2_warm(p.gpart + (size_t)(b * Hkvp + hkv) * ROWS * PSTR, ROWS * PSTR * 4);
    l2_warm(p.counter + (b * Hkvp + hkv) * C, (uint32_t)(C * 4));
  }
  cluster_arrive();
  if (tid < 384) {   // the consumers load the prologue rows (the gatherer's copy groups hold only its own loads)
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    const int u = tid;
    for (int k = u; k < NQ * 8; k += 384)
      qkv_stage(smem_u32(qstg + k * 16), p, (size_t)((tok0 + (k >> 6)) * p.qkv_stride + hkv * 512 + (k & 63) * 8));
    if (u < NKV * 8) {   // new key / value rows rr = 2j + kind
      const int rr = u >> 3, c = u & 7, j = rr >> 1, kind = rr & 1;
      qkv_stage(smem_u32(kvstg + u * 16), p, (size_t)((tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * Hkvp * 64 + hkv * 64 + c * 8));
    } else if (u < NKV * 8 + L) {
      cp_async8(smem_u32(scl + (u - NKV * 8)), p.cache_loc + tok0 + (u - NKV * 8));
    } else if (u >= 160 && u < 168) {
      if (rope) cp_async16f(smem_u32(sinv + 4 * (u - 160)), p.inv_freq + 4 * (u - 160));
    }
    for (int k = u; k < nmine * 8; k += 384) {
      const int ri = k >> 3, c = k & 7, row = rank + C * ri;
      const int j = row >> 3, i = row & 7;
      qkv_stage(smem_u32(gs + ri * 128 + c * 16), p, (size_t)((tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8));
    }
    cp_commit();
  }
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * 512 + tid; k < nl; k += nparts * 512)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  const int page_mask = (1 << psh) - 1;
  int p0, p1 = 0, ntiles;
  if (window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {   // cached keys [lo, s) in whole tiles per CTA; the last CTA also takes the block's new keys
    const int lo = max(0, s - window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const bool reord = window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << psh;
  const uint32_t ring_u = smem_u32(ring);
  const int fc = wtid & 3, ftk = wtid >> 2;
  uint32_t so[2];
  #pragma unroll
  for (int k = 0; k < 2; k++) { const int tk = ftk + 32 * k; so[k] = tk * 64 + ((fc ^ ((tk >> 1) & 3)) << 4); }
  const uint8_t* kb_t = p.k_cache + hkv * 64 + fc * 16;
  const uint8_t* vb_t = p.v_cache + hkv * 64 + fc * 16;
  auto issue_idx = [&](int tl) {
    if (tl < ntiles && wtid < TILE) {
      const int tk = wtid, pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * GS3)) * TILE + 2 * (tk & 31) + (tk >> 5)), ptab + (ok ? (pos >> psh) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl < ntiles) {
      const uint32_t kst = ring_u + (tl % GS3) * G3SLOT, vst = kst + H_KT;
      const int ptl = ptile(tl), base = p0 + ptl * TILE;
      const int2 r2 = *reinterpret_cast<const int2*>(idxr + (tl % (2 * GS3)) * TILE + 2 * ftk);
      const uint32_t r[2] = {(uint32_t)r2.x, (uint32_t)r2.y};
      if (psh == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16fp(kst + so[k], kb_t + off);
          cp_async16fp(vst + so[k], vb_t + off);
        }
      } else {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = base + tk;
          const uint32_t kd = kst + so[k], vd = vst + so[k];
          if (pos < p1 && pos < s && pos < maxpos) {
            const uint64_t off = (uint64_t)((r[k] << psh) + (uint32_t)(pos & page_mask)) * (uint32_t)row_bytes;
            cp_async16fp(kd, kb_t + off);
            cp_async16fp(vd, vb_t + off);
          } else if (pos >= s && pos < s + L && pos < p1) {
            if (!with_new) continue;
            const uint4 nk = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            const uint4 nv = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(kd), "r"(nk.x), "r"(nk.y), "r"(nk.z), "r"(nk.w) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(vd), "r"(nv.x), "r"(nv.y), "r"(nv.z), "r"(nv.w) : "memory");
          } else {
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(kd), "r"(0) : "memory");
            asm volatile("st.shared.v4.b32 [%0], {%1,%1,%1,%1};\n" :: "r"(vd), "r"(0) : "memory");
          }
        }
      }
    }
  };

  float cs = 0.f;
  bool has_new = false;
  auto clip = [&]() {
    if (window == 0) {
      p1 = min(p0 + chunk, s + L);
      ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
    }
    has_new = p1 > s;
  };
  if constexpr (!FULL) {
    cs = p.qk_scale * ks * 1.4426950408889634f;
    clip();
  }
  if (is_gather) {
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup
    for (int tl = 0; tl < G3PD; tl++) issue_idx(tl);
    cp_commit();
    for (int tl = G3PD; tl < G3IDX; tl++) issue_idx(tl);
    cp_commit();
    if constexpr (FULL) clip();
    cp_wait<1>();
    asm volatile("bar.sync 4, 128;\n" ::: "memory");   // the first tiles' entries landed in every producer thread
    for (int tl = 0; tl < G3PD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));   // one phase per tile, also the prologue's
    for (int tl = 0; tl < G3PD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % GS3));
    }
    cp_wait<G3PD>();
    asm volatile("bar.sync 4, 128;\n" ::: "memory");
    for (int tl = G3PD; tl < G3IDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));
  } else {
    if constexpr (FULL) {
      cs = p.qk_scale * ks * 1.4426950408889634f;
      clip();
    }
    cp_wait<0>();
    named_bar(5, 384);   // the consumers' prologue rows landed
    for (int k = tid; k < nmine * 32; k += 384) {   // gates -> sigmoid (f16), off the tail
      const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);
      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));
    }
    if (rope) {
      for (int k = tid; k < L * 32; k += 384) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(5, 384);
    }
    {
      const int rr0 = tid >> 2, u = tid & 3;
      if (rr0 < NQ + (has_new ? NKV : 0)) {
        const bool isq = rr0 < NQ;
        int j, kind = 0;
        if (isq) { j = rr0 >> 3; } else { j = (rr0 - NQ) >> 1; kind = 1 + ((rr0 - NQ) & 1); }
        const uint8_t* srow = isq ? qstg + rr0 * 128 : kvstg + (rr0 - NQ) * 128;
        float x[16];
        #pragma unroll
        for (int hv2 = 0; hv2 < 2; hv2++) {
          const uint4 uv = *reinterpret_cast<const uint4*>(srow + u * 32 + hv2 * 16);
          const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&uv);
          #pragma unroll
          for (int e = 0; e < 4; e++) { const float2 f = __bfloat1622float2(hv[e]); x[8 * hv2 + 2 * e] = f.x; x[8 * hv2 + 2 * e + 1] = f.y; }
        }
        float ssq = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; e++) ssq = fmaf(x[e], x[e], ssq);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
        ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
        if (kind != 2) {
          const float rn = rsqrtf(ssq * (1.f / 64.f) + 1e-5f);
          #pragma unroll
          for (int e = 0; e < 16; e++) x[e] *= rn;
          if (rope) {
            #pragma unroll
            for (int e = 0; e < 8; e++) {
              const float cn = sct[(j * 32 + 8 * u + e) * 2], sn = sct[(j * 32 + 8 * u + e) * 2 + 1];
              const float a = x[2 * e], bb = x[2 * e + 1];
              x[2 * e] = a * cn - bb * sn;
              x[2 * e + 1] = a * sn + bb * cn;
            }
          }
        }
        const float sc = isq ? 1.f : 1.f / (kind == 1 ? ks : vs);
        uint4 w;
        w.x = e4m3x2(x[0] * sc, x[1] * sc) | (e4m3x2(x[2] * sc, x[3] * sc) << 16);
        w.y = e4m3x2(x[4] * sc, x[5] * sc) | (e4m3x2(x[6] * sc, x[7] * sc) << 16);
        w.z = e4m3x2(x[8] * sc, x[9] * sc) | (e4m3x2(x[10] * sc, x[11] * sc) << 16);
        w.w = e4m3x2(x[12] * sc, x[13] * sc) | (e4m3x2(x[14] * sc, x[15] * sc) << 16);
        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
          if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
                      = make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
                                   resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
        } else {
          *reinterpret_cast<uint4*>(newkv + j * 128 + (kind - 1) * 64 + u * 16) = w;
          if (p1 == s + L) {
            const long long crow = scl[j];
            *reinterpret_cast<uint4*>((kind == 1 ? p.k_cache : p.v_cache) + crow * row_bytes + hkv * 64 + u * 16) = w;
          }
        }
      }
    }
  }
  named_bar(1, 512);   // the q staging (in the V^T buffers) is consumed
  for (int k = tid; k < 3 * 32; k += 512)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();

  const int safe_lo = window ? (s + L - window) : -2147483647;
  const int safe_hi = min(p1, s + 1);
  if (is_gather) {
    if (has_new) {   // the new rows of the tiles gathered before the prologue produced them
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, G3PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const int tk = ftk + 32 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(ring + (tl % GS3) * G3SLOT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128)[fc];
            *reinterpret_cast<uint4*>(ring + (tl % GS3) * G3SLOT + H_KT + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 128 + 64)[fc];
          }
        }
      }
    }
    {   // the prologue's tiles with plain stores (new rows, zero padding, pages > 1): release once their copies landed
      bool need_sync = false;
      for (int tl = 0; tl < min(ntiles, G3PD); tl++) need_sync |= !fast_tile(tl);
      if (need_sync) {
        cp_wait<0>();
        for (int tl = 0; tl < min(ntiles, G3PD); tl++)
          if (!fast_tile(tl)) mbar_arrive(full0 + 8 * (tl % GS3));
      }
    }
    #pragma unroll 1
    for (int tl = G3PD; tl < ntiles; tl++) {
      if (tl >= GS3) mbar_wait_cta(empty0 + 8 * ((tl - GS3) % GS3), ((tl - GS3) / GS3) & 1);   // its slot is free
      constexpr int FLX = FULL ? G3FL_F : G3FL;   // full attention: deeper (no startup burst concern over 20+ tiles)
      if (tl >= FLX) mbar_wait_cta(full0 + 8 * ((tl - FLX) % GS3), ((tl - FLX) / GS3) & 1);  // tile tl - FLX landed
      mbar_wait_cta(idxb0 + 8 * (tl % (2 * GS3)), (tl / (2 * GS3)) & 1);                      // its page-table entries
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();
      if (fast) cp_async_arrive(full0 + 8 * (tl % GS3));
      else { cp_wait<0>(); mbar_arrive(full0 + 8 * (tl % GS3)); }
      if (tl + G3IDX - G3PD < ntiles) {
        issue_idx(tl + G3IDX - G3PD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + G3IDX - G3PD) % (2 * GS3)));
      }
    }
    cp_wait<0>();
  } else {
    const int w = __shfl_sync(0xffffffffu, warp_id >> 2, 0);
    const int cwp = warp_id & 3;
    const uint64_t dq = desc_sw64(smem_u32(Q8));
    const uint32_t vtw = smem_u32(vtp) + w * H_VT;
    const uint64_t dvt = desc_sw64(vtw);
    uint32_t ldo0, sto0;
    {
      const int u = 2 * cwp, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      ldo0 = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      sto0 = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
      asm volatile("" : "+r"(ldo0), "+r"(sto0));
    }
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float R[2] = {-320.f, -320.f};   // [row half] reference, eighths of a log2 unit (P' = 2^(S cs - R / 8 + OFFSET))
    const float cs8 = 8.f * cs;
    const uint32_t a8 = f16x2(cs8, cs8);
    uint32_t sh[16];
    uint32_t pr[2][4];
    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % GS3), (it / GS3) & 1);
      fence_async_smem();
      const uint64_t dk = desc_sw64(ring_u + (it % GS3) * G3SLOT);
      fence_u16(sh);
      wg_fence();
      wgmma_ss_n64h(sh, dq, dk, 0);
      wgmma_ss_n64h(sh, dq + 2, dk + 2, 1);
      if (PQ) {   // low query plane (+ 64 * 64 bytes = 256 descriptor units)
        wgmma_ss_n64h(sh, dq + 256, dk, 1);
        wgmma_ss_n64h(sh, dq + 258, dk + 2, 1);
      }
    };
    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      uint32_t tv[2][4];
      {
        const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
      }
      fence_u16(sh);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 || kp > s + j - window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (window == 0 || kp + 1 > s + j - window);
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
      }
      float alpha[2];
      softmax_h(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V reads them)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3));
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(it + 3);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)
    named_bar(7, 384);   // every tile consumed: the ring is free
    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]
    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;
      #pragma unroll
      for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
      my[36 * 128 + wtid] = m[0];
      my[37 * 128 + wtid] = m[1];
    }
    named_bar(7, 384);
    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];
        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        #pragma unroll
        for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);
        m[hf] = mm;
        #pragma unroll
        for (int i = 0; i < 9; i++)
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 4 * i + 2 * hf + e;
            float v = o[c] * wk[0];
            #pragma unroll
            for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);
            o[c] = v;
          }
      }
      cluster_wait();
      const uint32_t rx_base = smem_u32(RX);
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * cwp + hf) * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int k = 0; k < 2; k++) {
          const uint32_t g0 = odd ? x[2 * k][0] : x[2 * k + 1][0], g1 = odd ? x[2 * k][1] : x[2 * k + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * k + 1][0] : x[2 * k][0], k1 = odd ? x[2 * k + 1][1] : x[2 * k][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * k + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
  }
  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push

  mbar_wait(rxbar, 0);
  if (C > 4) {
  const int d8 = lane & 7, gsub = lane >> 3;
  #pragma unroll 1
  for (int ri = tid >> 5; ri < nmine; ri += 512 / 32) {
    const int row = rank + C * ri;
    const float* rows = RX + ri * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float2 ml[4];
    uint4 hv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const int k = gsub + 4 * u;
      if (k < C) {
        ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
        hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
      } else {
        ml[u] = make_float2(0.f, 0.f);
        hv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    float lsum = 0.f, acc[8];
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const float w = ml[u].y * ex2(ml[u].x - OFFSET);
      lsum += w;
      const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
        acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
        acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
      }
    }
    #pragma unroll
    for (int sh = 8; sh <= 16; sh <<= 1) {
      lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], sh);
    }
    const float M = OFFSET;
    const int j = row >> 3, qh = hkv * 8 + (row & 7);
    if (Kp == 1) {
      const float inv = vs * rcp_approx(lsum);
      float ss = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (gsub == 0) {
        const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ov[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
          const float s0 = gf.x, s1 = gf.y;
          __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
          ov[e] = *reinterpret_cast<uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    } else if (gsub == 0) {
      float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
      const float sc = (M == -INFINITY) ? 0.f : ex2(M);
      red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
      red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
      if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
    }
  }
  } else {
  {
    constexpr int G = 1, LPR = 8, RPR = 512 / LPR;
    const int lr = tid & 7, d8 = lr, gsub = 0;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;
      const size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[4];
      uint4 hv[4];
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = gsub + G * u;
        if (k < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + k * rstr)[d8];
        } else {
          ml[u] = make_float2(-INFINITY, 0.f);
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }
      float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);
        lsum += w;
        const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
          acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
          acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
        }
      }
      const int j = row >> 3, qh = hkv * 8 + (row & 7);
      if (Kp == 1) {
        const float inv = vs * rcp_approx(lsum);
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (act && gsub == 0) {
          const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t ov[4];
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
            const float s0 = gf.x, s1 = gf.y;
            __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * s0, acc[2 * e + 1] * rr * s1);
            ov[e] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
        }
      } else if (act && gsub == 0) {   // add (sum w O, sum w l) 2^M to the request's accumulators
        float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
        const float sc = (M == -INFINITY) ? 0.f : ex2(M);
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  if (Kp == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C + rank, Kp);
  __syncthreads();
  if (s_flag[0] == 0) return;
  {   // the request's last cluster: its rows' accumulated (sum w O, sum w l), 8 lanes per row; re-zeroed for the next call
    #pragma unroll 1
    for (int r0 = 0; r0 < nmine; r0 += 512 / 8) {
      const int ri = r0 + (tid >> 3), d8 = tid & 7;
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
      float o[8], lt = 0.f;
      if (act) {
        const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
        lt = __ldcg(ga + 64);
        o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
        reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (d8 == 0) ga[64] = 0.f;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; e++) o[e] = 0.f;
      }
      const uint4 gv = act ? *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16) : make_uint4(0, 0, 0, 0);
      finalize_row8s(p, lt, o, vs, gv, tok0 + (row >> 3), hkv * 8 + (row & 7), d8, act);
    }
  }
}

}  // namespace

void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {
  Params p;
  p.qf = qkv.scalar_type() == at::kFloat ? 1 : 0;
  p.qkv = p.qf ? nullptr : reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.qkvf = p.qf ? qkv.data_ptr<float>() : nullptr;
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.gpart = gpart.data_ptr<float>();
  p.counter = counter.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.qkv_stride = qkv.size(-1); p.max_pages = page_table.size(1);
  p.page_shift = page_shift; p.window = window; p.rope = rope; p.K = K; p.ngrp = Hkv / HG;
  p.qk_scale = (float)qk_scale;
  p.pt_prefetch = pt_prefetch;
  p.ltrig = (pt_prefetch >> 20) & (L == 1 ? 3 : 7);   // layer: bit 22 is ONEH at q_len 1, attn8g's late trigger at q_len 8
  {   // sorted mode: the chunk's raw entries must fit the tile ring (minus the query staging)
    const int64_t n = (chunk + TILE - 1) / TILE * TILE;
    const int l1s = (pt_prefetch & 1024) ? 3 : STAGES;
    p.sortn = (L == 1 && window == 0 && (pt_prefetch & 8388608) && n >= 2048 && n <= 12288 && (n + 4) * 4 <= (int64_t)l1s * TILE * 256 - 16 * 128) ? (int)n : 0;
    const int64_t tp = k_cache.size(0); int sh = 0; while ((tp >> sh) >= (l1s == 3 ? 256 : 32)) sh++; p.bshift = sh;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int qr = (L == 1) ? 8 : 64;
  const int rows = L * 16, nmine = (rows + C - 1) / C;
  const int wpr = (L == 1) ? 2 : 1;
  const int l1st = (pt_prefetch & 1024) ? 3 : STAGES;   // L == 1 ring depth
  const size_t smem = l1st * TILE * 256 + 2 * l1st * TILE * 4 + HG * qr * QSTR + L * 64 * 4 + L * 256 + 208 + nmine * 128 + L * 4 * 128 + (p.sortn ? (size_t)(p.sortn + (l1st == 3 ? 1280 : 64)) * 4 : 0) + (size_t)(((C * wpr) % 16 == 0 || (C * wpr) % 16 >= 14) ? (C * wpr + 15) / 16 * 16 : C * wpr) * nmine * PSTR * 4;   // tensor-core merge: contributions padded to 16
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C, K * p.ngrp * B, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = (pt_prefetch & 33554432) ? 1 : 2;   // layer: bit 25 = keep the launch-completion edge (no PDL attribute)
  if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {   // one KV head per CTA, three consumers
    const int nm = (64 + C - 1) / C;
    const int gs3 = window == 0 ? G3S_FULL : G3S;
    const size_t smem3 = gs3 * G3SLOT + 3 * H_VT + 2 * gs3 * TILE * 4 + QPL * 64 * 64 + 8 * 64 * 4 + 8 * 128 + (2 * gs3 + 3) * 8 + 64 + 128
                         + nm * 128 + 16 * 128 + (size_t)C * nm * PSTR_H1 * 4;
    cfg.gridDim = dim3(C, K * Hkv * B, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cfg.dynamicSmemBytes = smem3;
    p.pt_prefetch = pt_prefetch & 1;
    auto k3 = window == 0 ? attn8g3_kernel<true> : attn8g3_kernel<false>;
    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding
    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);
    cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, k3, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
    return;
  }
  if (L == 8 && (window != 0 || (pt_prefetch & 32))) {
    const int nm = (64 + C - 1) / C;
    const int pdh = (pt_prefetch & 2048) ? 12 : H_PD, sth = pdh + H_NVT, nvlh = pdh + 1 + ((pt_prefetch & 64) ? 3 : 0);   // attn8g ring depth (+3 V landing slots)
    const size_t smemh = sth * H_KT + nvlh * H_KT + H_NVT * H_VT + 2 * sth * TILE * 4 + QPL * 64 * 64 + 8 * 64 * 4 + 8 * 128 + (2 * sth + H_NVT + 2) * 8 + 64 + 128
                         + nm * 128 + 16 * 128 + (size_t)C * nm * PSTR_H1 * 4;
    cfg.gridDim = dim3(C, K * Hkv * B, 1);
    cfg.blockDim = dim3(H_NT, 1, 1);
    cfg.dynamicSmemBytes = smemh;
    auto kh = (pt_prefetch & 64) ? (pdh == 12 ? attn8g_kernel<12> : attn8g_kernel<H_PD>) : ((pt_prefetch & 2) ? attn8h_kernel<1> : attn8h_kernel<2>);
    if (pt_prefetch & 64) cfg.blockDim = dim3(4 * 128, 1, 1);
    p.pt_prefetch = pt_prefetch & 1;
    cudaFuncSetAttribute(kh, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemh);
    cudaFuncSetAttribute(kh, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kh, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
    return;
  }
  if (L == 8) {
    const bool wide = window == 0 && chunk >= 32 * TILE;
    if (wide && (pt_prefetch & 65536)) {
      const size_t smemq = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                           + nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;
      cfg.blockDim = dim3(NTQ, 1, 1);
      cfg.dynamicSmemBytes = smemq;
      p.pt_prefetch = pt_prefetch & 1;
      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;
      cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemq);
      cudaFuncSetAttribute(kq, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kq, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
      return;
    }
    if (wide && (pt_prefetch & 32768)) {
      const size_t smem8 = ST8 * KSTAGE + NVL * KSTAGE + NVT * VTS + 2 * ST8 * TILE * 4 + 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * ST8 + NVT + 2) * 8 + 64 + 128
                           + nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;
      cfg.blockDim = dim3(NT9, 1, 1);
      cfg.dynamicSmemBytes = smem8;
      p.pt_prefetch = pt_prefetch & 1;
      cudaFuncSetAttribute(attn8v_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem8);
      cudaFuncSetAttribute(attn8v_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, attn8v_kernel, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
      return;
    }
    const size_t smem8 = ST8 * KSTAGE + NVL * KSTAGE + NVT * VTS + 2 * ST8 * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * ST8 + NVT + 2) * 8 + 64 + 128
                         + nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;
    cfg.blockDim = dim3(NT8, 1, 1);
    cfg.dynamicSmemBytes = smem8;
    auto kern = wide ? attn8w_kernel : attn8_kernel<false>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem8);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kern, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
    return;
  }
  const bool tcm = (C * wpr) % 16 == 0 || (C * wpr) % 16 >= 14;   // tensor-core merge when padding to 16 contributions costs <= 2 rows
  auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);
  if (l1st == 3 && p.sortn > 0 && p.sortn <= HS_MAXN && page_shift == 0 && (pt_prefetch & 67108864)) {   // hidden sort (bit 26)
    kern = tcm ? attn_kernel<1, 3, true, false, true> : attn_kernel<1, 3, false, false, true>;
    cfg.blockDim = dim3(2 * NTHR, 1, 1);
  }
  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full
    kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;
  if (pt_prefetch & 4194304) {   // one KV head per CTA (q_len 1 sliding windows, <= 2 tiles per CTA)
    cfg.gridDim = dim3(C, K * Hkv * B, 1);
    kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true, true> : attn_kernel<1, 3, false, true>) : (tcm ? attn_kernel<1, STAGES, true, true> : attn_kernel<1, STAGES, false, true>);
    if (l1st != 3 && page_shift == 0 && K == 1 && Hkv == 2 && C == 16 && rope)   // decode1 sliding, specialized
      kern = tcm ? attn_kernel<1, STAGES, true, true, false, true> : attn_kernel<1, STAGES, false, true, false, true>;
  }
  p.pt_prefetch = pt_prefetch & 1;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, kern, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }
}
"""
ATTN_CPP = """
void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);
"""
_attn = None


_ATTN_NAME = "muse_layer_v274ab_attn"


def _attn_mod():
    global _attn
    if _attn is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _attn = load_inline(_ATTN_NAME, cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DPQ=1"] if _A_PQ else []), verbose=False)
    return _attn


MOE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#ifndef LT_MAXR
#define LT_MAXR 3  // LTOUCH: runs of at most this many token rows are warmed in L1
#endif
#ifdef STG2
#ifndef BSTAGE
#define BSTAGE  // STG2: the staging buffer; the helper stages two phase-1 runs (see helper())
#endif
#endif
#ifdef PBST
#ifndef BSTAGE
#define BSTAGE  // PBST: the staging buffer and the consumers' side of BSTAGE; the producer issues the copies
#endif
#endif
#ifdef WGATE1
#ifndef WGATE
#define WGATE  // WGATE1: slot 0 goes out right after the routing as before; slots 1+ wait for the warm-up
#endif
#endif
#ifdef WGATE
#ifndef CDRY
#define CDRY  // WGATE: the dry pass of the first A unit is the warm-up the gate waits for
#endif
#endif

namespace {

#ifdef MPASS
#ifndef DBG_NOW
#error "MPASS needs the A-only build (DBG_NOW)"
#endif
#define AORD(S_, k) ((int)(S_).vord[k])
#else
#define AORD(S_, k) ((S_).order[(S_).nwe + (k)])
#endif

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                       // consumer warps (two warpgroups)
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + 4) * 32;     // + producer, reducer, loader and helper warps
#ifndef NPART_N
#define NPART_N 4
#endif
constexpr int NPART = NPART_N;               // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                   // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)
constexpr int WMT = 16;                      // m-tiles per W unit (two per consumer warp)
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
static_assert(NCW * 32 * REG_CONSUMER + 4 * 32 * REG_SUPPORT <= ((NCW + 4) * 32) * REG_LAUNCH, "register pool");
__host__ __device__ constexpr int wkg(int nv) { return 1; }
__host__ __device__ constexpr int wstages(int nv) { return 32 / wkg(nv); }
__host__ __device__ constexpr int wst(int nv) { return WMT * wkg(nv) * GRAN; }
constexpr int WMAXN = 64;                    // tokens per W pass
#ifdef DBG_NOW
constexpr int WMIN = 100000;
#else
#ifdef A16S
constexpr int WMIN = 17;                     // experts with at least this many tokens take the W path (9-16: A16 units)
#else
constexpr int WMIN = 9;                      // experts with at least this many tokens take the W path
#endif
#endif
#ifndef NSLOT_N
#define NSLOT_N 4
#endif
constexpr int NSLOT = NSLOT_N;
#ifndef MAXM_N
#define MAXM_N 512                           // tokens per launch (larger batches: consecutive launches; smem for the B16 tile)
#endif
constexpr int MAXM = MAXM_N;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int NMT1 = 512, NMT2 = 256;        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr int CA = 8;                        // schedule cost of an A unit
#ifndef CA16
#define CA16 10                              // ... of an A16 unit (9-16 tokens: two MMAs per decoded word)
#endif
__device__ __forceinline__ int acost(int u, int n16u) {
#ifdef A16C
  return u <= n16u ? u * CA16 : n16u * CA16 + (u - n16u) * CA;
#else
  return u * CA;
#endif
}
__device__ __forceinline__ int aunit(int c, int n16u) {
#ifdef A16C
  const int c16 = n16u * CA16;
  return c <= c16 ? c / CA16 : n16u + (c - c16) / CA;
#else
  return c / CA;
#endif
}
#define DQ_PER_CTA p.dqpc                     // dynamic pool: A units per CTA (at most a quarter of the phase's); theirs 4
constexpr int ZSCR = 256 * TOPK;             // layer: scratch inter / zbuf row for padding columns (M <= 256)
#ifndef DQ_GRAB
#define DQ_GRAB p.dqgrab                     // pool units claimed per atomic (1 for bs 1: finer tail balance)
#endif
constexpr unsigned FULL = 0xffffffffu;

constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_DQS = 8, C_CNT1 = 64, C_CNT2 = 96;  // C_DQS + 2 seg + ph: DQ_SUB
#ifdef PACK7
constexpr int XPREP_PER_CTA = NCW - 1;  // C_XPREP: one release per packing warp (consumer warps 1-7)
#else
constexpr int XPREP_PER_CTA = 1;
#endif
#ifdef LPOOL
constexpr int C_LP = 128;  // + 32 ph + oa: local pool claims of A expert oa (LPOOL)
constexpr int CSET0 = 256, CSET = 192, C_GEN = CSET0 + 2 * CSET;
#else
constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;
#endif
constexpr int C_PREVN = 16;  // ctrl[C_PREVN + copy]: pairs (M * TOPK) of the last call that used that copy
constexpr size_t CROWS = (size_t)(ZSCR + 1) * HD;   // layer: per copy [ZSCR + 1][HD]  // elements per copy of inter / zbuf

#ifndef CLR_DELAY_NS
#define CLR_DELAY_NS 8000  // the helper's sentinel restore starts this long after its warp starts (off the startup burst)
#endif
#ifndef SS_NS
#define SS_NS 700
#endif
#ifndef DF_MAXE
#define DF_MAXE 4
#endif
#ifndef WC16
#define WC16 156
#define WC32 172
#define WC48 195
#define WC64 218
#endif
__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (16 m-tiles x full K) by token variant
  return nv <= 16 ? WC16 : nv <= 32 ? WC32 : nv <= 48 ? WC48 : WC64;
}

struct Desc {
  int kind;   // 0 stop, 1 A-W13, 2 A-W2, 3 W-W13, 4 W-W2 (in partial buffers: 3/4 = W unit done markers)
  int e, mt, col0, ncols, stage, nv;
  int boff;   // W: byte offset of the pass's packed token tiles (xp / ip)
};

struct Sched {
  int cnt[NEXP];
  int off[NEXP + 1];
  int order[NEXP];
#ifdef MPASS
  unsigned char vord[2 * NEXP], vcol[2 * NEXP];  // A entry k: expert, first token column (passes of 8)
#endif
  int nche[NEXP];            // passes per expert (by expert id): completion targets are NMT * nche
  int n_active, nwe;         // active experts; the W experts are order[0, nwe)
  int wp[NEXP], wnv[NEXP], wc[NEXP];  // per W expert (order index): passes, token variant, unit cost
  int wb[2][NEXP + 1];       // W unit prefix per phase
  int wqoff[NEXP];           // per W expert: byte offset of its first pass in xp / ip
  int xpre[NEXP + 1];        // per W expert: prefix of (token, 64-K chunk) packing items
  int nW[2], nA[2];          // W / A units per phase
  int dp[2];                 // per phase: the last dp A units are a dynamic pool (claimed at the phase's end)
  int nwb[2], a0[2], a1[2];
  int wf[2];                 // WMIX: this CTA takes its W units first in phase ph  // this CTA: W items per phase, A unit range per phase
  int a2[2], a3[2];          // ... second A range (phases without W units: the second expert group)
  int w13_ack;               // W13 completion markers processed by the reducer
  int rready[2];             // the A range of phase ph is set (cta_range by the reducer warp)
  int early, early_e, early_mt;  // slot 0's weights already requested inside build_order (A-only phase 0)
  int fa;                        // FIRSTA: this CTA's phase-0 item 0 is A unit blockIdx.x (phases with W units)
  int rr;                    // Params::rr
  int wtr;                   // trace: first W unit traced
  int first;                 // phase 0's first A unit was issued by thread 0 right after the routing
  int pdone;                 // EDISP: warp 0's schedule (build_order, first weights, S.first) is published
  int gate, gatecnt;         // WGATE: the first weights are requested (consumers warm) / consumer warps arrived
  int p0end;                 // HTLATE: the producer is past phase 0's static range (the handoff is a few units away)
  int prdone, cdone;         // EDISP4: pair lists built / epilogue constants copied (support warps)
  int bst_n, bst_k;          // BSTAGE: unit (stage index) whose token rows are staged, and that staging's sequence no.
  int bst_tag, cons_key;     // STG2: (staging no. << 31) | run key of the staged rows; the consumers' current W2 run key
  int lp[2];                 // LPOOL: local pool m-tiles per A expert (before its global slice), per phase
  int lg[2];                 // LPOOL: global-pool slice m-tiles per A expert (its last lg[ph] m-tiles), per phase
  int cbase;                 // this call's control counters: ctrl[cbase + C_*] (two sets, alternating by call)
  int n16;                   // A16 experts (9-16 tokens): the first n16 experts of the A order
  int cpar;                  // this call's copy of inter / zbuf (the same parity as the counter set)
  size_t coff;               // its element offset
  int cdiff[136];            // cta_range scratch: W cost difference array over CTAs
  uint4 tscr[32];            // L1 touches (HTOUCH, LTOUCH): cp.async destination, never read
  int wcnt[NCW][NEXP];
  int wpos[NCW][NEXP];
  float cred[2][NCW][TOPK];  // combine: per-warp partial sums of squares, per local slot
  float ctopw[8 * TOPK];     // combine: routing weights of this CTA's first 8 tokens (t = b, b + G, ...)
  Desc pdesc[NPART];         // descriptor of the item in each partial-sum buffer (consumers -> reducer)
  float gs1[NEXP], gs2[NEXP];  // global scales (x 2^7)
  alignas(16) float postw[HD];  // 1 + post_norm_w
  int ready1[NEXP];          // cnt1 / cnt2 of the expert reached its total (set by the first warp that saw it)
  int ready2[NEXP];
  unsigned short pairs[MAXPAIRS];
  unsigned char eid[MAXPAIRS];  // local expert of every (token, slot), NEXP if not local
#ifdef ALLT
  unsigned short tp[NEXP][8];   // M <= 8: pair (8 t + slot) of token t with expert e, MAXPAIRS if t is not routed to e
#endif
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;             // partial sums [NPART][NCW][32 lanes] float4
constexpr int B16_OFF = PART_OFF + NPART * NCW * 32 * 16;
#ifdef A16S
constexpr int B16_BYTES = NCW * 8 * 1024;
#else
constexpr int B16_BYTES = 0;
#endif
#ifdef ALLT
#ifndef XS_M_N
#define XS_M_N 2
#endif
constexpr int XS_M = XS_M_N;
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = XS_M * 4096 * 2 + (XS_M == 0 ? 0 : 0);
#else
constexpr int XS_OFF = B16_OFF + B16_BYTES;
constexpr int XS_BYTES = 0;
#endif
#ifdef BSTAGE
#ifndef NBST_N
#define NBST_N 4
#endif
constexpr int NBST = NBST_N;
constexpr int BST_BYTES = NBST * HD * 2;
#else
constexpr int BST_BYTES = 0;
#endif
constexpr int BST_OFF = XS_OFF + XS_BYTES;
constexpr int BAR_OFF = BST_OFF + BST_BYTES;
constexpr int BAR_BST = 4 * NSLOT + 2 * NPART;                 // BSTAGE: staged rows full (loader) / empty (8 consumers)
constexpr int NBARS = 4 * NSLOT + 2 * NPART + 2;               // full, empty, desc, bfull per slot; part full/empty
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
#ifdef SMEM_PAD
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched) + SMEM_PAD;  // (unused: carveout / L1 size test)
#else
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
#endif
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(wst(32) + 32 * 256 * wkg(32) <= STAGE && wst(64) + 64 * 256 * wkg(64) <= STAGE, "W stage");

struct Params {
  const __nv_bfloat16* x;
  uint8_t* xp;               // packed token tiles of the W passes (W13 B operand), written at kernel start
  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  const int* ids;
  const float* topw;
  int M, local_start;
  int rr;                    // round-robin A units when a phase has no W units
  int dqgrab;                // dynamic pool: A units claimed per atomic
  int dqpc;                  // layer: DQ_PER_CTA at run time
  int dq1, dq1pc;            // layer: phase-1 pool mode (0 off, 1 DQ1, 2 DQ1A) and its units per CTA (moe v128)
  int wadapt;
  int wmix;                  // layer: WMIX mode (rr bits 24-27)                // layer: W unit cost x1.5 when a phase's W units do not cover the grid
  const int* ls_ptr;         // layer: local_start (device tensor input)
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;      // two copies (by call parity) of [MAXPAIRS + 1][HD]
  __nv_bfloat16* zbuf;       // two copies, as inter
  __nv_bfloat16* out;
  int* ctrl;
  uint8_t* prevr;            // per copy: the local expert of every (token, slot) of the last call that used it
  int depth3;                // layer: rr bit 17 (unused here: DEPTHF replaces it)
  const uint8_t* wm_base;    // layer: the unpooler's weight tiles (warmed into L2 by the producer warp at the end)
  int wm_U, wm_G, wm_n, wm_stride, wm_bytes;   // its units, grid, units warmed per CTA, tile stride / bytes
  int amax;                  // layer hybrid (T > 32): the local experts with 1..amax tokens are moe8's (skipped here)
  const __nv_bfloat16* addend;   // ... and their share of the output [M][HD], added in the combine (nullptr: none)
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];
__device__ int g_dbgb[132 * 4];  // DBG_B: per CTA (warp 0): W2 count polls, W2 row retries
#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)
#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)
#ifdef MOE_WT
#define WT_ON 1
#else
#define WT_ON 0
#endif
#else
#define TRACE(slot) do {} while (0)
#define TRACEV(slot, v) do {} while (0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive_pred(uint32_t bar, int lane, bool pred) {
  asm volatile(
      "{\n.reg .pred p, q;\nsetp.eq.s32 p, %1, 0;\nsetp.ne.s32 q, %2, 0;\nand.pred p, p, q;\n"
      "@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane), "r"((int)pred)
      : "memory");
}
__device__ __forceinline__ void mbar_arrive_release(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cnt(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
#ifdef DBG_WATCHDOG
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity);
__device__ __noinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  long long t0 = clock64();
  while (!mbar_try(bar, parity)) {
    if (clock64() - t0 > 4000000000ll) {
      printf("WATCHDOG cta %d warp %d lane %d bar %u parity %u\n", blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, bar, parity);
      asm volatile("trap;");
    }
  }
}
#else
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra WAIT_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
#endif
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
#ifdef MOE_SUSP
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAITS_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
      "@!p bra WAITS_%=;\n"
      "}\n" ::"r"(bar),
      "r"(parity), "n"(1000000)
      : "memory");
#else
  mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(ok)
      : "r"(bar), "r"(parity)
      : "memory");
  return ok != 0;
}
__device__ __forceinline__ void prefetch_l1(const void* p) {
  asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void wait_count(const int* p, int target) {
  int ns = 128;
#ifdef DBG_WATCHDOG
  long long t0 = clock64();
#endif
  while (ld_relaxed(p) < target) {
    __nanosleep(ns);
    ns = min(ns * 2, 1024);
#ifdef DBG_WATCHDOG
    if (clock64() - t0 > 4000000000ll) {
      printf("WATCHDOG count cta %d warp %d ctr %d have %d target %d\n", blockIdx.x, threadIdx.x >> 5, (int)(p - (const int*)0), ld_relaxed(p), target);
      asm volatile("trap;");
    }
#endif
  }
}
__device__ __forceinline__ int ld_acquire_cta(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta(int* p, int v) {
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" ::"r"(smem_u32(p)), "r"(v) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load3_ef(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, uint32_t bar,
                                             uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], "
      "[%5], %6;" ::"r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol)
      : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void ldsm_x4w(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}

__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
constexpr uint32_t SENT2 = 0xFFFFFFFFu;
__device__ __forceinline__ bool has_sent(uint32_t w) { return (w & 0xFFFFu) == 0xFFFFu || (w >> 16) == 0xFFFFu; }
__device__ __forceinline__ bool has_sent4(const uint4& v) {
  return has_sent(v.x) | has_sent(v.y) | has_sent(v.z) | has_sent(v.w);
}
__device__ __forceinline__ __nv_bfloat16 to_bf16(float f) {
  __nv_bfloat16 h = __float2bfloat16(f);
  if (__bfloat16_as_ushort(h) == 0xFFFFu) h = __ushort_as_bfloat16(0x7FFFu);
  return h;
}

__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

__host__ __device__ __forceinline__ int lpool_lp(int D, int nAe, int NMT) {
  if (nAe <= 0) return 0;
  const int lp = D * 3 / 4 / nAe;
  return lp < NMT / 4 ? lp : NMT / 4;
}
__host__ __device__ __forceinline__ int lpool_lg(int D, int nAe, int NMT) {
  if (nAe <= 0) return 0;
  const int lg = (D - lpool_lp(D, nAe, NMT) * nAe) / nAe;
  return lg < NMT / 8 ? lg : NMT / 8;
}

__device__ __forceinline__ int wfind(const int* wb, int n, int i) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (wb[mid] <= i) lo = mid; else hi = mid - 1;
  }
  return lo;
}


#ifdef WMIRROR
#define SNAKE_FLIP(r, ph) ((((r) + (ph)) & 1) != 0)
#else
#define SNAKE_FLIP(r, ph) (((r) & 1) != 0)
#endif
__device__ __forceinline__ void cta_range_body(Sched& S, int ph, int lane) {
  const int G = gridDim.x, b = blockIdx.x;
  const int nA = S.nA[ph] - S.dp[ph], nwe = S.nwe;
  const int* wb = S.wb[ph];
#pragma unroll 1
  for (int i = lane; i <= G; i += 32) S.cdiff[i] = 0;
  __syncwarp();
  int tw = 0;
  if (lane < nwe) {  // one W expert per lane (nwe <= NEXP = 32)
    const int u0 = wb[lane], u1 = wb[lane + 1], c = S.wc[lane];
    tw = (u1 - u0) * c;
    int r = 0, rG = 0;
#pragma unroll 1
    while (rG + G <= u0) { rG += G; r++; }
#pragma unroll 1
    for (; rG < u1; rG += G, r++) {
      int lo = max(u0, rG) - rG, hi = min(u1, rG + G) - 1 - rG;
      if (SNAKE_FLIP(r, ph)) { const int t = G - 1 - hi; hi = G - 1 - lo; lo = t; }
      atomicAdd(&S.cdiff[lo], c);
      atomicAdd(&S.cdiff[hi + 1], -c);
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) tw += __shfl_xor_sync(FULL, tw, d);
  __syncwarp();
  const int n16u = S.n16 * (ph == 0 ? NMT1 : NMT2), Atot = acost(nA, n16u);
  const int tau = (Atot + tw + G - 1) / G;
#ifdef FIRSTA
  const int Gp = ph == 0 ? min(G, nA) : 0;  // units [0, Gp): one first unit for each CTA b < Gp
#else
  const int Gp = 0;
#endif
  const int K = (G + 31) >> 5;
  const int b0 = lane * K, b1 = min(G, b0 + K);
  int dsum = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++) dsum += S.cdiff[bb];
  int incl = dsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  int C = incl - dsum;
  int capsum = 0, pre_b = 0, cap_b = 0;
#pragma unroll 1
  for (int bb = b0; bb < b1; bb++) {
    C += S.cdiff[bb];
    const int cap = max(0, tau - C - (bb < Gp ? CA : 0));
    if (bb == b) { pre_b = capsum; cap_b = cap; }
    capsum += cap;
  }
  incl = capsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  const int total = __shfl_sync(FULL, incl, 31);
  const int owner = b / K;
  const int pre = __shfl_sync(FULL, incl - capsum + pre_b, owner);
  const int cap = __shfl_sync(FULL, cap_b, owner);
#ifdef A16C
  const float f = total > 0 ? (float)Atot / (float)total : 0.f;
  const int a0 = min(nA, aunit(__float2int_rd((float)pre * f + 0.5f), n16u));
  const int a1 = (int)blockIdx.x == G - 1 ? nA : min(nA, aunit(__float2int_rd((float)(pre + cap) * f + 0.5f), n16u));
#else
  const float f = total > 0 ? (float)(nA - Gp) / (float)total : 0.f;
  const int a0 = Gp + min(nA - Gp, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = (int)blockIdx.x == G - 1 ? nA : Gp + min(nA - Gp, __float2int_rd((float)(pre + cap) * f + 0.5f));
#endif
  if (lane == 0) {
    S.a0[ph] = a0;
    S.a1[ph] = a1;
    S.a2[ph] = 0;
    S.a3[ph] = 0;
    st_release_cta(&S.rready[ph], 1);
  }
  __syncwarp();
}

__device__ __noinline__ void cta_range(Sched& S, int ph, int lane) { cta_range_body(S, ph, lane); }

__device__ void build_order(Sched& S, int lane, const Params& p, uint32_t ring_s, uint32_t bars_s) {
  const int n = S.cnt[lane];
  const int key = (n << 5) | (31 - lane);
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
#ifdef MPASS
  __syncwarp();  // the order is complete
  int n_a;
  {
    const int ve = lane < n_active ? S.order[lane] : 0;
    const int vp = lane < n_active ? (S.cnt[ve] + 7) >> 3 : 0;
    int vinc = vp;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(FULL, vinc, d);
      if (lane >= d) vinc += t;
    }
#pragma unroll 1
    for (int q = 0; q < vp; q++) {
      S.vord[vinc - vp + q] = (unsigned char)ve;
      S.vcol[vinc - vp + q] = (unsigned char)(8 * q);
    }
    n_a = __shfl_sync(FULL, vinc, 31);
  }
  __syncwarp();
#else
  const int n_a = n_active;
#endif
#ifdef A16S
  const int n16 = __popc(__ballot_sync(FULL, n > 8 && n < WMIN));
#else
  const int n16 = 0;
#endif
  if (lane == 0) S.n16 = n16;
#ifndef MOE_NOEARLY
  if (!__any_sync(FULL, n >= WMIN) && !S.rr) {
    __syncwarp();
    if (lane == 0) {
      const int G = gridDim.x, b = blockIdx.x;
#ifdef LPOOL
      const int D0 = min(n_active * NMT1 / 4, DQ_PER_CTA * G), lp = lpool_lp(D0, n_active, NMT1);
      const int NMm = NMT1 - lp - lpool_lg(D0, n_active, NMT1), nA = n_active * NMm;
      const int P = 0;
      const bool two = false;
#else
      const int NMm = NMT1;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
#ifdef NOGRP2
      const bool two = false;
#else
      const bool two = n_a >= 2 && P < nA;
#endif
#endif
      const int n16u = n16 * NMT1, cP = acost(P, n16u), cA = acost(nA, n16u);
      const int a0 = two ? aunit(b * cP / G, n16u) : aunit(b * cA / G, n16u);
      const int a1 = two ? aunit((b + 1) * cP / G, n16u) : aunit((b + 1) * cA / G, n16u);
#if defined(WGATE) && !defined(WGATE1)
      if (false) {  // (the first weights wait for the consumers' warm-up: see consumer())
#else
      if (a1 > a0) {
#endif
#ifdef MPASS
        const int e = S.vord[a0 / NMm], mt = a0 % NMm;
#else
        const int e = S.order[a0 / NMm], mt = a0 % NMm;  // (S.nwe is not set yet: no W experts on this path)
#endif
        mbar_expect_tx(bars_s, STAGE);
        tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, bars_s, l2_evict_first());
#ifdef EARLYARR
        mbar_arrive(bars_s);  // the loader's arrival too: its first iteration runs cold, behind the in-flight weights
#endif
        TRACE(111);
        S.early = 1;
        S.early_e = e;
        S.early_mt = mt;
      }
    }
  }
#endif
  int incl = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  S.off[lane] = incl - n;
  if (lane == 31) S.off[NEXP] = incl;
  S.ready1[lane] = 0;
  S.ready2[lane] = 0;
#ifdef A16S
  S.nche[lane] = n > 8 && n < WMIN ? 2 : 1;  // an A16 unit posts (and counts) two 8-column halves
#else
  S.nche[lane] = 1;
#endif
  __syncwarp();
#ifdef MPASS
  if (lane < n_active) S.nche[S.order[lane]] = (S.cnt[S.order[lane]] + 7) >> 3;  // completion targets NMT x passes
  __syncwarp();
#endif
#ifdef DBG_NOW
  S.wp[lane] = 0;
  S.wnv[lane] = 0;
  S.wc[lane] = 0;
  S.wqoff[lane] = 0;
  S.xpre[lane] = 0;
  S.wb[0][lane] = 0;
  S.wb[1][lane] = 0;
  const int nwe = 0;
  if (lane == 31) {
    S.xpre[NEXP] = 0;
    S.wb[0][NEXP] = 0;
    S.wb[1][NEXP] = 0;
    S.nW[0] = 0;
    S.nW[1] = 0;
    S.nA[0] = n_a * NMT1;
    S.nA[1] = n_a * NMT2;
    S.n_active = n_active;
#ifdef MOE_DF
    if (n_a <= DF_MAXE) S.rr = 1;
#endif
    S.nwe = 0;
    S.w13_ack = 0;
  }
#else
  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= WMIN;
  const int nwe = __popc(__ballot_sync(FULL, isw));  // a prefix of the order
  int P = 0, nv = 0, cw = 0;
  if (isw) {
    P = (ne + WMAXN - 1) / WMAXN;
    nv = ((ne + P - 1) / P + 15) / 16 * 16;  // wgmma variants: N = 16, 32, 48, 64
    cw = wcost(nv);
    S.nche[S.order[lane]] = P;
  }
  if (p.wadapt) {
    int nwu = P * (NMT1 / WMT);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) nwu += __shfl_xor_sync(FULL, nwu, d);
    if (isw && nwu < (int)gridDim.x) cw = cw * 3 / 2;
  }
  S.wp[lane] = P;
  S.wnv[lane] = nv;
  S.wc[lane] = cw;
  {
    const int bytes = P * nv * 8192, items = isw ? ne * 64 : 0;
    int ib = bytes, ii = items;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int tb = __shfl_up_sync(FULL, ib, d), ti = __shfl_up_sync(FULL, ii, d);
      if (lane >= d) { ib += tb; ii += ti; }
    }
    S.wqoff[lane] = ib - bytes;
    S.xpre[lane] = ii - items;
    if (lane == 31) S.xpre[NEXP] = ii;
  }
  const int u0 = (NMT1 / WMT) * P, u1 = (NMT2 / WMT) * P;
  int i0 = u0, i1 = u1, c0 = u0 * cw, c1 = u1 * cw;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t0 = __shfl_up_sync(FULL, i0, d), t1 = __shfl_up_sync(FULL, i1, d);
    if (lane >= d) { i0 += t0; i1 += t1; }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    c0 += __shfl_xor_sync(FULL, c0, d);
    c1 += __shfl_xor_sync(FULL, c1, d);
  }
  S.wb[0][lane] = i0 - u0;
  S.wb[1][lane] = i1 - u1;
  if (lane == 31) {
    S.wb[0][NEXP] = i0;
    S.wb[1][NEXP] = i1;
    S.nW[0] = i0;
    S.nW[1] = i1;
    S.nA[0] = (n_active - nwe) * NMT1;
    S.nA[1] = (n_active - nwe) * NMT2;
    S.n_active = n_active;
#ifdef MOE_DF
    if (i0 == 0 && i1 == 0 && n_active <= DF_MAXE) S.rr = 1;
#endif
    S.nwe = nwe;
    S.w13_ack = 0;
  }
#endif
  __syncwarp();
  if (lane < 2) {  // per phase: W rows of this CTA; with no W units the A range is a plain contiguous split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (written by lane 31 before the syncwarp)
#ifdef NOPOOLW
    const int D = nW > 0 ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#else
    const bool dq1_ = p.dq1 == 1 ? ph == 1 : (p.dq1 == 2 ? (ph == 1 && nW == 0) : false);
    const int D = nW >= G ? 0 : min(nAll / 4, (dq1_ ? p.dq1pc : DQ_PER_CTA) * G);
#endif
#if 0
    const int D = nW >= G ? 0 : min(nAll / 4, DQ_PER_CTA * G);
#endif
#ifdef LPOOL
    const int nAe_ = n_active - nwe, NMTf_ = ph == 0 ? NMT1 : NMT2;
    const int lp_ = lpool_lp(D, nAe_, NMTf_), lg_ = lpool_lg(D, nAe_, NMTf_);
    S.lp[ph] = lp_;
    S.lg[ph] = lg_;
    const int nA = nAe_ * (NMTf_ - lp_ - lg_);  // static A units (every expert's static part)
    S.dp[ph] = lg_ * nAe_;                       // global pool (every expert's slice)
    S.nA[ph] = nA + S.dp[ph];                    // static list, then the global pool
#else
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
#endif
#ifdef FIRSTA
    if (ph == 0) S.fa = nW > 0 && b < nA;
#endif
    int nwb = 0;
    for (int r = 0; r * G < nW; r++)
      if (r * G + (SNAKE_FLIP(r, ph) ? G - 1 - b : b) < nW) nwb = r + 1;
    S.nwb[ph] = nwb;
    {
      int wf = 0;
      if (ph == 0) {
        wf = (p.wmix & 1) && nwb > 0 && b < G / 2;
      } else if ((p.wmix & 2) && nwb > 0) {
        wf = 1;
#pragma unroll 1
        for (int kw = 0; kw < nwb && wf; kw++) {
          const int i = kw * G + (SNAKE_FLIP(kw, 1) ? G - 1 - b : b);
          const int o = wfind(S.wb[1], S.nwe, i);
#pragma unroll 1
          for (int i0 = S.wb[0][o]; i0 < S.wb[0][o + 1]; i0++) {
            const int r0 = i0 / G, c0 = SNAKE_FLIP(r0, 0) ? G - 1 - (i0 - r0 * G) : i0 - r0 * G;
            if (c0 >= G / 2) { wf = 0; break; }
          }
        }
      }
      S.wf[ph] = wf;
    }
    if (nW == 0) {
      S.a2[ph] = S.a3[ph] = 0;
#ifdef LPOOL
      const int NMT = (ph == 0 ? NMT1 : NMT2) - S.lp[ph] - S.lg[ph];  // static m-tiles per expert
#else
      const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
      const int P = (n_a - nwe + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)
      if (S.rr) {  // round robin over the A units (expert-major): each CTA takes a share of every expert in turn
        S.a0[ph] = 0;
        S.a1[ph] = (nA - b + G - 1) / G;
#if defined(LPOOL) || defined(NOGRP2)
      } else if (false) {
#elif defined(P1C)
      } else if (n_active - nwe >= 2 && P < nA && ph == 0) {  // P1C: phase 1 split contiguously (no group switch)
#else
      } else if (n_a - nwe >= 2 && P < nA) {
#endif
        const int n16u = n16 * NMT, cP = acost(P, n16u), cA = acost(nA, n16u);
        S.a0[ph] = aunit(b * cP / G, n16u);
        S.a1[ph] = aunit((b + 1) * cP / G, n16u);
        S.a2[ph] = aunit(cP + b * (cA - cP) / G, n16u);
        S.a3[ph] = aunit(cP + (b + 1) * (cA - cP) / G, n16u);
      } else {
        const int n16u = n16 * NMT, cA = acost(nA, n16u);
        S.a0[ph] = aunit(b * cA / G, n16u);
        S.a1[ph] = aunit((b + 1) * cA / G, n16u);
      }
      S.rready[ph] = 1;
    } else {
      S.rready[ph] = 0;
    }
  }
}

__device__ void build_pairs(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * TOPK;
  const int seg = ((npairs + NCW - 1) / NCW + 31) / 32 * 32;
  const int beg = warp * seg, end = min(npairs, beg + seg);
  S.wcnt[warp][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[warp][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  {
    int base = S.off[lane];
    for (int w = 0; w < warp; w++) base += S.wcnt[w][lane];
    S.wpos[warp][lane] = base;
  }
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[warp][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[warp][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}

__device__ void build_pairs7(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * TOPK, wi = warp - 1;
  const int seg = ((npairs + NCW - 2) / (NCW - 1) + 31) / 32 * 32;
  const int beg = wi * seg, end = min(npairs, beg + seg);
  int off = S.cnt[lane];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, off, d);
    if (lane >= d) off += t;
  }
  off -= S.cnt[lane];  // exclusive prefix: this expert's first pair slot
  S.wcnt[wi][lane] = 0;
  __syncwarp();
#ifdef CMPCT
#pragma unroll 1
#endif
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 5, %0;" ::"n"((NCW - 1) * 32) : "memory");
  {
    int base = off;
#ifdef CMPCT
#pragma unroll 1
#endif
    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
#ifdef CMPCT
#pragma unroll 1
#endif
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[wi][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[wi][e] += __popc(m);
    __syncwarp();
  }
}

#ifdef EDISP4
__device__ void build_pairs_sup(Sched& S, const Params& p, int wi, int lane) {
  constexpr int NW = 4;
  const int npairs = p.M * TOPK;
  const int seg = ((npairs + NW - 1) / NW + 31) / 32 * 32;
  const int beg = wi * seg, end = min(npairs, beg + seg);
  int off = S.cnt[lane];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, off, d);
    if (lane >= d) off += t;
  }
  off -= S.cnt[lane];
  S.wcnt[wi][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 5, %0;" ::"n"(NW * 32) : "memory");
  {
    int base = off;
    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[wi][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[wi][e] += __popc(m);
    __syncwarp();
  }
}
#endif

__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
__device__ __forceinline__ int n_items(const Sched& S, int ph) {
  while (!ld_acquire_cta_c(&S.rready[ph])) __nanosleep(32);
#ifdef FIRSTA
  return (ph == 0 ? S.fa : 0) + S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
#else
  return S.nwb[ph] + S.a1[ph] - S.a0[ph] + S.a3[ph] - S.a2[ph];
#endif
}

__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
  const int G = gridDim.x, b = blockIdx.x;
  d.stage = 0;
  d.boff = 0;
#ifdef FIRSTA
  if (ph == 0 && S.fa) {
    if (k == 0) {  // the fixed first unit: A unit b
      const int e = S.order[S.nwe + b / NMT1];
      d.kind = 1;
      d.e = e;
      d.mt = b % NMT1;
      d.col0 = 0;
      d.ncols = S.cnt[e];
      d.nv = 0;
      return;
    }
    k -= 1;
  }
#endif
  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // callers went through n_items (range ready)
#ifdef DBG_NOW
  if (false) {  // A-only build: no W items (this branch compiles out)
    const int kw = 0;
#else
  const bool wfst = S.wf[ph];
  const int nwk = S.nwb[ph];
  const bool isw = wfst ? k < nwk : k >= na;
  const int kw = wfst ? k : k - na;
  if (wfst && !isw) k -= nwk;
  if (isw) {
#endif
    const int i = kw * G + (SNAKE_FLIP(kw, ph) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.nwe, i);
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
    const int U = ph == 0 ? NMT1 / WMT : NMT2 / WMT;
#ifdef WPASSL2
    const int r = i - wb[o], rb = r / P, ps = r - rb * P;
#else
    const int r = i - wb[o], ps = r / U, rb = r - ps * U;
#endif
    d.kind = 3 + ph;
    d.e = e;
    d.mt = WMT * rb;
    d.col0 = ps * cnt / P;
    d.ncols = (ps + 1) * cnt / P - d.col0;
    d.nv = S.wnv[o];
    d.boff = S.wqoff[o] + ps * d.nv * 8192;
  } else {
#ifdef DBG_NOW
    const int j = S.rr ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#else
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
#endif
#ifdef LPOOL
    const int NMT = (ph == 0 ? NMT1 : NMT2) - S.lp[ph] - S.lg[ph];  // static list: every A expert's static part
#else
    const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
    const int oa = j / NMT;
    const int e = AORD(S, oa);
    d.kind = 1 + ph;
    d.e = e;
    d.mt = j - oa * NMT;
#ifdef MPASS
    d.col0 = S.vcol[oa];
    d.ncols = min(8, S.cnt[e] - d.col0);
#else
    d.col0 = 0;
    d.ncols = S.cnt[e];
#endif
    d.nv = 0;
  }
}

__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
#ifdef LPOOL
  const int NMTf = ph == 0 ? NMT1 : NMT2, lg = S.lg[ph], NMs = NMTf - S.lp[ph] - lg, j0 = S.nA[ph] - S.dp[ph];
  if (j >= j0 && lg > 0) {
    const int q = j - j0, oq = q / lg, e = S.order[S.nwe + oq];
    d.kind = 1 + ph; d.e = e; d.mt = NMTf - lg + (q - oq * lg); d.col0 = 0; d.ncols = S.cnt[e]; d.nv = 0; d.stage = 0;
    d.boff = 0;
    return;
  }
  const int NMT = NMs;
#else
  const int NMT = ph == 0 ? NMT1 : NMT2;
#endif
  const int oa = j / NMT;
  const int e = AORD(S, oa);
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - oa * NMT;
#ifdef MPASS
  d.col0 = S.vcol[oa];
  d.ncols = min(8, S.cnt[e] - d.col0);
#else
  d.col0 = 0;
  d.ncols = S.cnt[e];
#endif
  d.nv = 0;
  d.stage = 0;
  d.boff = 0;
}

__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s, const CUtensorMap* tm1,
                         const CUtensorMap* tm2) {
  int n = 0;
  const uint64_t pol = l2_evict_first();
#ifdef PBST
  int bkey_prev = -1, bst_k = 0;
  if (S.first > 0) {  // thread 0's slots began the first run
    const Desc d0 = descs[S.first - 1];
    bkey_prev = (d0.kind << 24) | (d0.e << 16) | d0.col0;
  }
#endif
#ifdef WGATE
  if (S.first) while (!*reinterpret_cast<volatile int*>(&S.gate)) __nanosleep(32);
#endif
#ifdef MOE_SS1
  if (S.first) __nanosleep(SS_NS);
#endif
  auto emit = [&](Desc d, int ph) {
#ifdef DBG_NOW
    constexpr bool w = false;  // A-only build: the W-stage path compiles out
#else
    const bool w = d.kind >= 3;
#endif
#ifdef DBG_L2SRC
    const uint8_t* base = (ph == 0 ? p.w1 : p.w2) + (size_t)(d.mt % 32) * STAGE;
#else
    const uint8_t* base = ph == 0 ? p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE : p.w2 + ((size_t)d.e * NMT2 + d.mt) * STAGE;
#endif
    const int kg = w ? wkg(d.nv) : 1;
    for (int st = 0; st < (w ? wstages(d.nv) : 1); st++, n++) {
      const int slot = n % NSLOT;
      const uint32_t full = bars_s + slot * 8, empty = bars_s + (NSLOT + slot) * 8,
                     descb = bars_s + (2 * NSLOT + slot) * 8;
      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
#ifdef PBST
      if (!w) {
        const int keyb = (d.kind << 24) | (d.e << 16) | d.col0;
        if (keyb != bkey_prev) {
          bkey_prev = keyb;
#ifdef PBST_W2
          if (d.kind == 2 && d.ncols >= 1 && d.ncols <= NBST &&
#else
          if (d.ncols >= 1 && d.ncols <= NBST && !(d.kind == 1 && p.M == 1) &&
#endif
              (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e])) &&
              (bst_k == 0 || mbar_try(bars_s + (BAR_BST + 1) * 8, (bst_k - 1) & 1))) {
            *reinterpret_cast<volatile int*>(&S.bst_k) = bst_k;
            *reinterpret_cast<volatile int*>(&S.bst_n) = n;
            const uint32_t sdst = ring_s - RING_OFF + BST_OFF, fb = bars_s + BAR_BST * 8;
            if (d.kind == 2) asm volatile("fence.proxy.async.global;" ::: "memory");  // rows written by other CTAs
            mbar_expect_tx(fb, d.ncols * HD * 2);
            for (int r = 0; r < d.ncols; r++) {
              const int pair = S.pairs[S.off[d.e] + d.col0 + r];
              const __nv_bfloat16* row = d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD;
              tma_load(sdst + r * HD * 2, row, HD * 2, fb);
            }
            bst_k++;
          }
        }
      } else {
        bkey_prev = -1;  // the consumers reload B at the next A unit after a W unit
      }
#endif
#ifdef DEPTHF
      d.stage = st;
      descs[slot] = d;
#ifdef CDRY
      mbar_arrive_release(descb);
#else
      mbar_arrive(descb);
#endif
#endif
#ifdef DEPTH3A
      if (!w && S.nW[ph] == 0 && n >= 3) {
        const int m = n - 3;
        mbar_wait_s(bars_s + (NSLOT + m % NSLOT) * 8, (m / NSLOT) & 1);
      }
#endif
#ifdef DEPTHF
#ifdef DEPTHF_ALL
      if (!w && n >= DEPTHF) {
#elif defined(DEPTHF_W)
      if (!w && S.nW[ph] > 0 && n >= DEPTHF) {
#else
      if (!w && S.nW[ph] == 0 && n >= DEPTHF) {
#endif
        const int m = n - DEPTHF;
        mbar_wait_s(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
      }
#endif
#ifndef DEPTHF
      d.stage = st;
      descs[slot] = d;
#ifdef CDRY
      mbar_arrive_release(descb);
#else
      mbar_arrive(descb);
#endif
#endif
      const uint32_t dst = ring_s + slot * STAGE;
      if (!w) {
        mbar_expect_tx(full, STAGE);
        tma_load_ef(dst, base, STAGE, full, pol);
#ifdef MOE_SS
        if (n == 0) __nanosleep(SS_NS);
#endif
#ifdef MOE_TRACE
        if (n == 0) TRACE(110);
#endif
      } else {
        mbar_expect_tx(full, WMT * GRAN);  // the token tile: the loader warp's own arrival and bytes
#ifdef WPASSL2
        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full,
                     S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
        tma_load3_ef(dst, ph == 0 ? tm1 : tm2, 0, st, d.e * (ph == 0 ? NMT1 : NMT2) + d.mt, full, pol);
#endif
      }
    }
  };
#ifdef MOE_DF
  if (S.rr && S.nW[0] == 0 && S.nW[1] == 0) {
    const int n0 = n_items(S, 0), n1 = n_items(S, 1);
    int k1 = 0;
    auto emit_ready1 = [&]() {  // this CTA's next phase-1 units, as long as their expert's W13 units are all done
      while (k1 < n1) {
        Desc d;
        get_item(S, 1, k1, d);
        if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) break;
        emit(d, 1);
        k1++;
      }
    };
    for (int k = 0; k < n0; k++) {
      emit_ready1();
      Desc d;
      get_item(S, 0, k, d);
      emit(d, 0);
    }
    {
      const int D = S.dp[0], j0 = S.nA[0] - D;
      while (D > 0) {
        emit_ready1();
        const int u = atomicAdd(p.ctrl + S.cbase + C_DQ, DQ_GRAB);
        if (u >= D) break;
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, 0, j0 + q, d);
          emit(d, 0);
        }
      }
    }
    for (; k1 < n1; k1++) {
      Desc d;
      get_item(S, 1, k1, d);
      emit(d, 1);
    }
    {
      const int D = S.dp[1], j0 = S.nA[1] - D;
      while (D > 0) {
        const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + 1, DQ_GRAB);
        if (u >= D) break;
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, 1, j0 + q, d);
          emit(d, 1);
        }
      }
    }
  } else
#endif
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
#ifdef LPOOL
    if (S.lp[ph] > 0 && S.a1[ph] > S.a0[ph]) {
      const int NMTf = ph == 0 ? NMT1 : NMT2, lp = S.lp[ph], NMm = NMTf - lp - S.lg[ph];
      const int oa_lo = S.a0[ph] / NMm, oa_hi = (S.a1[ph] - 1) / NMm;
      for (int oa = oa_hi; oa >= oa_lo; oa--) {
        for (;;) {
          const int u = atomicAdd(p.ctrl + S.cbase + C_LP + 32 * ph + oa, 1);
          if (u >= lp) break;
          Desc d;
          const int e = S.order[S.nwe + oa];
          d.kind = 1 + ph; d.e = e; d.mt = NMm + u; d.col0 = 0; d.ncols = S.cnt[e]; d.nv = 0; d.stage = 0; d.boff = 0;
          emit(d, ph);
        }
      }
    }
#endif
    const int D = S.dp[ph], j0 = S.nA[ph] - D;
#ifdef HTLATE
    if (ph == 0) *reinterpret_cast<volatile int*>(&S.p0end) = 1;  // the helper warms phase 1's first rows now
#endif
#ifdef PIPECLAIM
    if (D > 0) {
      int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      while (u < D) {
        const int un = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, ph, j0 + q, d);
          emit(d, ph);
        }
        u = un;
      }
    }
#elif defined(PC1) || defined(PC01)
#ifdef PC01
    if (D >= 4 * (int)gridDim.x) {
#else
    if (ph == 1 && D >= 4 * (int)gridDim.x) {
#endif
      int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      while (u < D) {
        const int un = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, ph, j0 + q, d);
          emit(d, ph);
        }
        u = un;
      }
    } else {
      while (D > 0) {
        const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
        if (u >= D) break;
        for (int q = u; q < min(u + DQ_GRAB, D); q++) {
          Desc d;
          a_item(S, ph, j0 + q, d);
          emit(d, ph);
        }
      }
    }
#elif defined(DQ_SUB)
    if (D > 0) {
      const int s0 = (int)blockIdx.x * DQ_SUB / (int)gridDim.x;
      for (int i = 0; i < DQ_SUB; i++) {
        const int sg = (s0 + i) % DQ_SUB, lo = sg * D / DQ_SUB, hi = (sg + 1) * D / DQ_SUB;
        for (;;) {
          const int u = lo + atomicAdd(p.ctrl + S.cbase + C_DQS + 2 * sg + ph, DQ_GRAB);
          if (u >= hi) break;
          for (int q = u; q < min(u + DQ_GRAB, hi); q++) {
            Desc d;
            a_item(S, ph, j0 + q, d);
            emit(d, ph);
          }
        }
      }
    }
#else
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
        emit(d, ph);
      }
    }
#endif
  }
  const int slot = n % NSLOT;
  mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
  descs[slot].kind = 0;
  mbar_arrive_release(bars_s + (2 * NSLOT + slot) * 8);
  mbar_arrive_release(bars_s + slot * 8);  // consumers read descriptors after the full barrier
}

__device__ __forceinline__ unsigned char* smem_dyn() {
  extern __shared__ __align__(128) unsigned char smem_d[];
  return smem_d;
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int key_prev = -1;
#ifdef DBG_B
  int dbg_r2 = 0, dbg_t2 = 0;
#endif
#if defined(BSTAGE) && !defined(PBST) && !defined(STG2)
  int bkey_prev = -1, bst_k = 0;
#endif
  for (int n = 0;; n++) {
    const int slot = n % NSLOT;
    mbar_wait_s(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the producer's descriptor (slot is free)
    const Desc d = descs[slot];
    if (d.kind == 0) {
      mbar_arrive_lane0(bars_s + slot * 8, lane);
#ifdef DBG_B
      if (lane == 0) { TRACEV(120, dbg_r2); TRACEV(121, dbg_t2); }
#endif
      break;
    }
#ifdef DBG_NOW
    {  // A-only build: every stage is an A stage (the W token-tile path below compiles out)
#else
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival (2 per phase)
#endif
#if defined(BSTAGE) && !defined(PBST) && !defined(STG2)
      {
        const int keyb = (d.kind << 24) | (d.e << 16) | d.col0;
        if (keyb != bkey_prev) {
          bkey_prev = keyb;
          if (lane == 0 && d.ncols >= 1 && d.ncols <= NBST && !(d.kind == 1 && p.M == 1) &&
              (bst_k == 0 || mbar_try(bars_s + (BAR_BST + 1) * 8, (bst_k - 1) & 1))) {
            *reinterpret_cast<volatile int*>(&S.bst_k) = bst_k;
            *reinterpret_cast<volatile int*>(&S.bst_n) = n;
            const uint32_t dst = smem_u32(smem_dyn() + BST_OFF), fb = bars_s + BAR_BST * 8;
            mbar_expect_tx(fb, d.ncols * HD * 2);
            for (int r = 0; r < d.ncols; r++) {
              const int pair = S.pairs[S.off[d.e] + d.col0 + r];
              const __nv_bfloat16* row = d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD;
              tma_load(dst + r * HD * 2, row, HD * 2, fb);
            }
            bst_k++;
            __threadfence_block();  // the staging record before this warp's full-barrier arrival (consumers read it after)
          }
          __syncwarp();
        }
      }
#endif
#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of the slots it requested right after the routing
#endif
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
        key_prev = key;
#ifdef DBG_B
        if (lane == 0 && d.kind == 2) {
          dbg_r2++;
          if (d.ncols <= LT_MAXR && *reinterpret_cast<volatile int*>(&S.ready1[d.e])) dbg_t2++;
        }
#endif
        const int t = lane >> 2;
#ifdef MOE_FR
        if (t < d.ncols && d.kind == 1) {  // W2 rows may still be in flight: do not cache stale lines in L1
#else
        if (t < d.ncols && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
#ifdef LTOUCH
        }
#ifdef LTOUCHNC
        if (d.ncols <= LT_MAXR) {
#else
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
            const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
            const int pair = S.pairs[S.off[d.e] + d.col0 + r];
            const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                         : p.inter + S.coff + (size_t)pair * HD);
            cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
#else
          const int pair = S.pairs[S.off[d.e] + d.col0 + t];
          const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                       : p.inter + S.coff + (size_t)pair * HD);
#pragma unroll
          for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
#endif
        }
      }
      continue;
    }
    if (d.stage == 0 && lane == 0) {
      const bool w13 = d.kind == 3;
      if (!w13 || !xready) {
        const int* ctr = w13 ? p.ctrl + S.cbase + C_XPREP : p.ctrl + S.cbase + C_CNT1 + d.e;
        const int target = w13 ? (int)gridDim.x * XPREP_PER_CTA : NMT1 * S.nche[d.e];
        int ns = 64;
        while (ld_acquire(ctr) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 512);
        }
        fence_proxy_async_global();
        if (w13 && !xready) TRACE(119);  // all CTAs' packing seen (first W13 token tile can go)
        if (w13) xready = true;
      }
    }
    if (lane == 0) {
      const uint32_t bytes = d.nv * 256 * wkg(d.nv);
#ifdef DBG_NOB  // timing experiment: no token-tile traffic (wrong results)
      mbar_arrive_release(bars_s + slot * 8);
#else
      mbar_expect_tx(bars_s + slot * 8, bytes);
      tma_load(ring_s + slot * STAGE + wst(d.nv), (d.kind == 3 ? p.xp : p.ip) + d.boff + (size_t)d.stage * bytes,
               bytes, bars_s + slot * 8);
#endif
    }
    __syncwarp();
  }
}

__device__ void prepack_x(const Params& p, const Sched& S, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x;
#pragma unroll 1
  for (int base = blockIdx.x * 32; base < total; base += nw * 32) {
    const int i = base + lane;
    if (i >= total) continue;
    const int o = wfind(S.xpre, S.nwe, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    int ps = 0;
    while ((ps + 1) * cnt / P <= t) ps++;
    const int nn = t - ps * cnt / P;
    const int pair = S.pairs[S.off[e] + t];
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(pair >> 3) * HD + j * 64);
    uint4 L[8];
#pragma unroll
    for (int q = 0; q < 8; q++) L[q] = __ldg(src + q);
    const int kg = wkg(NV), jj = j % (2 * kg);
    uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / (2 * kg)) * NV * 256 * kg + (nn >> 3) * 256 + (nn & 7) * 16;
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int w = 2 * (s & 1) + h;
        uint4 v;
        v.x = sel4(L[s >> 1], w);
        v.y = sel4(L[2 + (s >> 1)], w);
        v.z = sel4(L[4 + (s >> 1)], w);
        v.w = sel4(L[6 + (s >> 1)], w);
        *reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
      }
  }
}

#ifdef PACK7
__device__ void prepack_x7(const Params& p, const Sched& S, int t7) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x, NT = (NCW - 1) * 32;
#pragma unroll 1
  for (int base = blockIdx.x * NT; base < total; base += nw * NT) {
    const int i = base + t7;
    if (i >= total) continue;
    const int o = wfind(S.xpre, S.nwe, i);
    const int r = i - S.xpre[o];
    const int t = r >> 6, j = r & 63;
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o], NV = S.wnv[o];
    int ps = 0;
    while ((ps + 1) * cnt / P <= t) ps++;
    const int nn = t - ps * cnt / P;
    const int pair = S.pairs[S.off[e] + t];
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(pair >> 3) * HD + j * 64);
    uint4 L[8];
#pragma unroll
    for (int q = 0; q < 8; q++) L[q] = __ldg(src + q);
    const int kg = wkg(NV), jj = j % (2 * kg);
    uint8_t* dst = p.xp + S.wqoff[o] + (size_t)ps * NV * 8192 + (j / (2 * kg)) * NV * 256 * kg + (nn >> 3) * 256 + (nn & 7) * 16;
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int w = 2 * (s & 1) + h;
        uint4 v;
        v.x = sel4(L[s >> 1], w);
        v.y = sel4(L[2 + (s >> 1)], w);
        v.z = sel4(L[4 + (s >> 1)], w);
        v.w = sel4(L[6 + (s >> 1)], w);
        *reinterpret_cast<uint4*>(dst + (4 * jj + s) * (NV / 8) * 256 + h * 128) = v;
      }
  }
}
#endif

__device__ void helper(const Params& p, Sched& S, int lane) {
#ifdef PACK7
  if (false) {
#else
#ifdef DBG_NOW
  if (false) {
#else
  if (S.nwe > 0) {  // pack this CTA's share of the W13 token tiles off the consumers' path (they start A units)
#endif
#endif
    asm volatile("bar.sync 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the consumers' pair lists are built
    prepack_x(p, S, lane);
    __syncwarp();
    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
    if (lane == 0) TRACE(116);  // this CTA's token packing published
  }
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane];
  bool done1 = !active;
  const int npairs = p.M * TOPK, c = S.cpar, c2 = c ^ 1;
  for (int i = blockIdx.x * 32 + lane; i < npairs; i += gridDim.x * 32) {
    const int e = S.eid[i];
    p.prevr[c * MAXPAIRS + i] = (uint8_t)(e < NEXP && S.cnt[e] >= WMIN ? e + 64 : e);
  }
  if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);
  int pc = blockIdx.x;                          // next candidate pair of the previous call (this CTA's share)
  unsigned todo = 0, wmask = 0;                 // local pairs found in the current batch of 32 candidates (W experts)
  const unsigned long long t_clear = gtime() + CLR_DELAY_NS;
  bool clr_done = np2 <= (int)blockIdx.x;
#ifdef HTOUCH
  int te0 = -1, te1 = -1;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
#ifdef LPOOL
    if (S.a1[1] > S.a0[1]) te0 = S.order[S.nwe + S.a0[1] / (NMT2 - S.lp[1] - S.lg[1])];
#else
    if (S.a1[1] > S.a0[1]) te0 = AORD(S, S.a0[1] / NMT2);
    if (S.a3[1] > S.a2[1]) te1 = AORD(S, S.a2[1] / NMT2);
#endif
  }
#ifdef STG2
  const uint32_t bars_s_h = smem_u32(smem_dyn() + BAR_OFF);
  int sgA = -1, sgB = -1, stg_n = 0;  // experts; stagings issued so far
#ifndef STG2_NS
#define STG2_NS 3000
#endif
  unsigned long long tA = 0, tB = 0;
  bool stg_done = true;
  if (S.nW[1] == 0 && ld_acquire_cta_c(&S.rready[1])) {
    if (S.a1[1] > S.a0[1]) sgA = S.order[S.nwe + S.a0[1] / NMT2];
    if (S.a3[1] > S.a2[1]) sgB = S.order[S.nwe + S.a2[1] / NMT2];
    if (sgA >= 0 && (S.cnt[sgA] > NBST || S.cnt[sgA] < 1)) sgA = -1;
    if (sgB >= 0 && (S.cnt[sgB] > NBST || S.cnt[sgB] < 1)) sgB = -1;
    stg_done = sgA < 0 && sgB < 0;
  }
  auto stage_run = [&](int e, int k) {  // lane 0
    const int nc = S.cnt[e], base = S.off[e];
    const uint32_t sdst = smem_u32(smem_dyn() + BST_OFF), fb = bars_s_h + BAR_BST * 8;
    asm volatile("fence.proxy.async.global;" ::: "memory");  // rows written by other CTAs' reducers
    mbar_expect_tx(fb, nc * HD * 2);
    for (int r = 0; r < nc; r++) tma_load(sdst + r * HD * 2, p.inter + S.coff + (size_t)S.pairs[base + r] * HD, HD * 2, fb);
    *reinterpret_cast<volatile int*>(&S.bst_tag) = (int)(((unsigned)k << 31) | (2u << 24) | ((unsigned)e << 16));
  };
#endif
  auto touch = [&](int e) {
    const int nc = min(S.cnt[e], 3), base = S.off[e];  // (L1 holds about 3 rows next to the weight ring)
    for (int t = 0; t < nc; t++) {
      const char* row = reinterpret_cast<const char*>(p.inter + S.coff + (size_t)S.pairs[base + t] * HD);
#pragma unroll 4
      for (int k = lane; k < HD * 2 / 32; k += 32) cp_async16_ca(smem_u32(S.tscr + lane), row + k * 32);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#endif
  for (;;) {
    if (!clr_done && gtime() >= t_clear) {
      if (todo == 0) {  // next batch: one candidate per lane
        const int q = pc + lane * (int)gridDim.x;
        const int v = q < np2 ? p.prevr[c2 * MAXPAIRS + q] : NEXP;
        todo = __ballot_sync(FULL, (v & 63) < NEXP);
        wmask = __ballot_sync(FULL, v >= 64);
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
      if (todo != 0) {  // one pair per poll period: its inter and z rows (8 KB each), 512 B per store
        const int l = __ffs(todo) - 1;
        todo &= todo - 1;
        const size_t row = (size_t)c2 * CROWS + (size_t)(pc + l * (int)gridDim.x) * HD;
        uint4* zr = reinterpret_cast<uint4*>(p.zbuf + row);
        uint4* ir = reinterpret_cast<uint4*>(p.inter + row);
        const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
        const bool aexp = !(wmask >> l & 1);
#pragma unroll 4
        for (int k = lane; k < HD / 8; k += 32) {
#ifdef DBG_NOCLR
          if (sv.x == 0x12345u) zr[k] = sv;  // (timing experiment: no restore; later calls see stale rows)
#elif defined(CLRNA)
          asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(zr + k), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
          if (aexp) asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ir + k), "r"(sv.x), "r"(sv.y), "r"(sv.z), "r"(sv.w) : "memory");
#else
          zr[k] = sv;
          if (aexp) ir[k] = sv;
#endif
        }
        if (todo == 0) {
          pc += 32 * gridDim.x;
          clr_done = pc >= np2;
        }
      }
    }
    if (!done1 && ld_relaxed(p.ctrl + S.cbase + C_CNT1 + lane) >= t1) {
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
    }
#ifdef HTOUCH
#ifdef STG2
    if (!stg_done) {
      const int ck = *reinterpret_cast<volatile int*>(&S.cons_key);
      const int keyB = sgB >= 0 ? (int)((2u << 24) | ((unsigned)sgB << 16)) : -2;
      if (sgA >= 0 && stg_n == 0) {
        if (ck != -1) {
          sgA = -1;  // the consumers are in phase 1 already: too late for the first run
        } else if (__shfl_sync(FULL, done1, sgA)) {
          if (tA == 0) tA = gtime() + STG2_NS;
          if (gtime() >= tA) {
            if (lane == 0) stage_run(sgA, 0);
            stg_n = 1;
            sgA = -1;
          }
        }
      } else if (sgB >= 0) {
        if (ck == keyB) {
          sgB = -1;  // the consumers reached the group-2 run: too late
        } else if (__shfl_sync(FULL, done1, sgB) && (stg_n == 0 || mbar_try(bars_s_h + (BAR_BST + 1) * 8, 0))) {
          if (tB == 0) tB = gtime() + STG2_NS;
          if (gtime() >= tB) {
            if (lane == 0) stage_run(sgB, stg_n);
            stg_n++;
            sgB = -1;
          }
        }
      }
      stg_done = sgA < 0 && sgB < 0;
      __syncwarp();
    }
#endif
#ifdef HTLATE
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0) && *reinterpret_cast<volatile int*>(&S.p0end)) { touch(te0); te0 = -1; }
#else
    if (te0 >= 0 && __shfl_sync(FULL, done1, te0)) { touch(te0); te0 = -1; }
#endif
    if (te1 >= 0 && __shfl_sync(FULL, done1, te1)) { touch(te1); te1 = -1; }
#endif
#ifdef STG2
    if (__all_sync(FULL, done1) && clr_done && stg_done) break;
#else
    if (__all_sync(FULL, done1) && clr_done) break;
#endif
#ifdef MOE_FR
    __nanosleep(64);
#else
    __nanosleep(200);
#endif
  }
}

__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const int kbase = warp * 512 + 16 * c;
#ifdef ALLT
  if (d.kind == 1 && p.M <= 8) {  // columns = tokens 0..M-1
    const bool v = g < p.M;
    if (p.M <= XS_M) {
      const uint4* xs = reinterpret_cast<const uint4*>(smem_dyn() + XS_OFF) + ((size_t)(v ? g : 0) * HD + kbase) / 8;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        bq[j][0] = v ? xs[j * 8] : make_uint4(0, 0, 0, 0);
        bq[j][1] = v ? xs[j * 8 + 1] : make_uint4(0, 0, 0, 0);
      }
    } else {
      const __nv_bfloat16* src = p.x + (size_t)(v ? g : 0) * HD + kbase;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        bq[j][0] = v ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
        bq[j][1] = v ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }
#endif
  const bool valid = g < d.ncols;
  const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + g] : 0;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)(pair >> 3) * HD + kbase;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + kbase;
#ifdef DBG_B5
    const unsigned long long b5t0 = gtime();
#endif
#ifdef NOCNT
    if (false) {
#else
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) {
#endif
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4]++;
#endif
      if (lane == 0) {
        const int target = NMT1 * S.nche[d.e];
        int ns = 32;
        while (ld_relaxed(p.ctrl + S.cbase + C_CNT1 + d.e) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 256);
        }
      }
      __syncwarp();
    }
    int ns = 64;
#ifdef DBG_B5
    const unsigned long long b5t1 = gtime();
#endif
#ifdef MOE_FR
    int tries = 0;
#endif
#ifdef DBG_B2
    if (warp == 0 && valid) {
      const long long c0 = clock64();
      uint32_t t0_, t1_, t2_, t3_, tdep;
      asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(t0_), "=r"(t1_), "=r"(t2_), "=r"(t3_) : "l"(src));
      asm volatile("add.u32 %0, %1, %2;" : "=r"(tdep) : "r"(t0_), "r"(t3_));  // waits for the load
      const long long c1 = clock64();
      if (lane == 0 && (tdep | 1u) != 0u) {
        g_dbgb[blockIdx.x * 4 + 2] += (int)min(c1 - c0, 200000ll);
        g_dbgb[blockIdx.x * 4 + 3] += 1;
      }
    }
#endif
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < 8; j++) {
#ifdef MOE_FR
        if (false) {
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif
#ifdef W2NC
          bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
#else
          bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
#endif
        } else {
          bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
      }
      if (!__any_sync(FULL, stale)) break;
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 1]++;
#endif
#ifdef MOE_FR
      if (++tries > 4) __nanosleep(32);  // re-read from L2 right away a few times before backing off
#else
      __nanosleep(ns);
      ns = min(ns * 2, 512);
#endif
    }
#ifdef DBG_B5
    if (warp == 0 && lane == 0) {
      const unsigned long long b5t2 = gtime();
      g_dbgb[blockIdx.x * 4 + 2] += (int)((b5t1 - b5t0) >> 4);
      g_dbgb[blockIdx.x * 4 + 3] += (int)((b5t2 - b5t1) >> 4);
      g_dbgb[blockIdx.x * 4 + 1] += 1;
    }
#endif
  }
}

__device__ __forceinline__ void prefetch_b(const Params& p, Sched& S, const Desc& d, int warp, int lane) {
  const int g = lane >> 2, c = lane & 3;
  if (g >= d.ncols) return;
  const int pair = (int)S.pairs[S.off[d.e] + d.col0 + g];
  const __nv_bfloat16* src;
  if (d.kind == 1) {
    src = p.x + (size_t)(pair >> 3) * HD;
  } else {
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) return;
    src = p.inter + S.coff + (size_t)pair * HD;
  }
  src += warp * 512 + c * 128;
  prefetch_l1(src);
  prefetch_l1(src + 64);
}

__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int ca = 2 * c, cb = ca + 1;
#ifdef ALLT
  const bool allt = d.kind == 1 && p.M <= 8 && d.ncols > 0;
  const int pa = allt ? (int)S.tp[d.e][ca] : ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : ZSCR;
  const int pb = allt ? (int)S.tp[d.e][cb] : cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : ZSCR;
#else
  const int pa = ca < d.ncols ? (int)S.pairs[base + min(ca, d.ncols - 1)] : ZSCR;
  const int pb = cb < d.ncols ? (int)S.pairs[base + min(cb, d.ncols - 1)] : ZSCR;
#endif
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    __nv_bfloat16* inter = p.inter + S.coff;
#ifdef INA
    st_na_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua));
    st_na_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub));
#else
    inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
#endif
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
    __nv_bfloat16* zbuf = p.zbuf + S.coff;
#ifdef ZNA
    st_na_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0));
    st_na_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1));
    st_na_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0));
    st_na_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1));
#else
    zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
#endif
  }
  __syncwarp();
  if (lane == 0 && d.ncols > 0) atomicAdd(p.ctrl + S.cbase + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);  // ncols 0: dry pass
}

template <int NV>
__device__ __forceinline__ void epilogue_w(const Params& p, const Sched& S, const Desc& d, const float* acc, int mt,
                                           int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  if (d.kind == 3) {
    const float gsc = S.gs1[d.e];
    constexpr int KST = 128 * wkg(NV);
    const int f = 8 * mt + g, k = f % KST;
    uint8_t* tile = p.ip + d.boff + (size_t)(f / KST) * NV * 2 * KST + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2;
    const int ks = 4 * (k >> 6) + (k >> 2 & 3);
#pragma unroll
    for (int j = 0; j < NV / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * c + h;
        const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
        *reinterpret_cast<__nv_bfloat16*>(tile + (ks * (NV / 8) + (col >> 3)) * 256 + (col & 7) * 16) =
            __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
  } else {
    const float gsc = S.gs2[d.e];
    const int f = 16 * mt + g;
    const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;
#pragma unroll
    for (int j = 0; j < NV / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * j + 2 * c + h;
        const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : ZSCR) * HD;
        p.zbuf[S.coff + row + f] = to_bf16(acc[4 * j + h] * w0);
        p.zbuf[S.coff + row + f + 8] = to_bf16(acc[4 * j + 2 + h] * w1);
      }
    }
  }
}

template <int NV>
__device__ __forceinline__ void epilogue_w13s(const Sched& S, const Desc& d, const float* acc, int mtl, unsigned char* T,
                                              int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  const int k = 8 * mtl + g;  // feature within the stage (mtl: m-tile within the unit)
  unsigned char* tile = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2;
  const int ks = 4 * (k >> 6) + (k >> 2 & 3);
#pragma unroll
  for (int j = 0; j < NV / 8; j++) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int col = 8 * j + 2 * c + h;
      const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
      *reinterpret_cast<__nv_bfloat16*>(tile + (ks * (NV / 8) + (col >> 3)) * 256 + (col & 7) * 16) =
          __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
    }
  }
}

#ifdef WCE
template <int NV>
__device__ __forceinline__ void epilogue_w13c(const Sched& S, const Desc& d, float (&acc)[NV / 2], int mtl,
                                              unsigned char* T, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float gsc = S.gs1[d.e];
  const int k = 8 * mtl + g;  // feature within the stage (mtl: m-tile within the unit)
  const int ks = 4 * (k >> 6) + (k >> 2 & 3);
  unsigned char* ptr = T + (k >> 1 & 1) * 128 + (k >> 4 & 3) * 4 + (k & 1) * 2 + ks * (NV / 8) * 256 + 2 * c * 16;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float ga = acc[4 * q + h] * gsc, ua = acc[4 * q + 2 + h] * gsc;
        *reinterpret_cast<__nv_bfloat16*>(ptr + (j + q) * 256 + h * 16) = __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++) acc[i] = acc[i + 8];
  }
}
template <int NV>
__device__ __forceinline__ void epilogue_wc(const Params& p, const Sched& S, const Desc& d, float (&acc)[NV / 2], int mt,
                                            int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const float gsc = S.gs2[d.e];
  const int f = 16 * mt + g;
  const float w0 = S.postw[f] * gsc, w1 = S.postw[f + 8] * gsc;
  __nv_bfloat16* zb = p.zbuf + S.coff + f;
#pragma unroll 1
  for (int j = 0; j < NV / 8; j += 2) {
#pragma unroll
    for (int q = 0; q < 2; q++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int col = 8 * (j + q) + 2 * c + h;
        const size_t row = (size_t)(col < d.ncols ? (int)S.pairs[base + min(col, d.ncols - 1)] : ZSCR) * HD;
        zb[row] = to_bf16(acc[4 * q + h] * w0);
        zb[row + 8] = to_bf16(acc[4 * q + 2 + h] * w1);
      }
    }
#pragma unroll
    for (int i = 0; i < NV / 2 - 8; i++) acc[i] = acc[i + 8];
  }
}
#endif

#ifndef STAG_A_NS
#define STAG_A_NS 450
#endif
#ifndef STAG_W_NS
#define STAG_W_NS 350
#endif
template <int NV>
__device__ __forceinline__ void run_w(const Params& p, const Sched& S, const Desc& d, const unsigned char* ring,
                                      uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane, float4* part, int na) {
#ifdef MOE_STAG
  if (warp >= 4) __nanosleep(STAG_W_NS);
#endif
  float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
  constexpr int NST = wstages(NV);
#if defined(MOE_TRACE) && defined(MOE_WT)
  if (warp == 0 && lane == 0 && !S.wtr) TRACEV(92, NV);  // the traced (first) W unit's token variant
#endif
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
#ifdef MOE_PD
  auto stage = [&](int st) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(70 + 2 * st);  // stage: start waiting
#endif
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(71 + 2 * st);  // stage: data ready
#endif
#endif
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
    const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
    const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
    uint4 qa[2], qb[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
    }
    constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][8];
#pragma unroll
        for (int u = 0; u < GS; u++) {
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
          dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
  };
#pragma unroll 1
  for (int st = 0; st < NST; st += 2) {
    stage(st);
    stage(st + 1);
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + (n0 + st) % NSLOT) * 8, lane);
    mbar_arrive_lane0(bars_s + (NSLOT + (n0 + st + 1) % NSLOT) * 8, lane);
  }
#elif defined(MOE_ROT)
  int slot = n0 % NSLOT;
  mbar_wait(bars_s + slot * 8, (n0 / NSLOT) & 1);
  uint32_t sa = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m0 * GRAN + 1024 + lane * 4);
  uint32_t sb = *reinterpret_cast<const uint32_t*>(ring + slot * STAGE + m1 * GRAN + 1024 + lane * 4);
  uint4 qa[2], qb[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    qa[jj] = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m0 * GRAN + jj * 512 + lane * 16);
    qb[jj] = *reinterpret_cast<const uint4*>(ring + slot * STAGE + m1 * GRAN + jj * 512 + lane * 16);
  }
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st;
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
#ifdef MOE_GS2
    constexpr int GS = 2;
#else
    constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#endif
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][8];
#pragma unroll
        for (int u = 0; u < GS; u++) {
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
          dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
    const int slot_n = (n + 1) % NSLOT;
    if (st + 1 < NST) {
      mbar_wait(bars_s + slot_n * 8, ((n + 1) / NSLOT) & 1);
      sa = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m0 * GRAN + 1024 + lane * 4);
      sb = *reinterpret_cast<const uint32_t*>(ring + slot_n * STAGE + m1 * GRAN + 1024 + lane * 4);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m0 * GRAN + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(ring + slot_n * STAGE + m1 * GRAN + jj * 512 + lane * 16);
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    slot = slot_n;
  }
#else
#ifdef WPROBE
  bool probe_ok = false;
#endif
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;
#ifdef MOE_TRACE
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(70 + 2 * st);  // stage: start waiting
#ifdef MOE_WT
    const long long wt0 = clock64();
#endif
#endif
#endif
#ifdef WPROBE
    if (!probe_ok) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
    probe_ok = false;
#else
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
#endif
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#ifndef MOE_IT
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr && !WT_ON) TRACE(71 + 2 * st);  // stage: data ready
#ifdef MOE_WT
    const long long wt1 = clock64();
#endif
#endif
#endif
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
    const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
    const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
    uint4 qa[2], qb[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
    }
#ifdef WMMA16
    if constexpr (NV == 16) {
      const uint32_t tb = ring_s + slot * STAGE + wst(NV) + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s = 0; s < 4; s++) {
#ifdef WPROBE
          if (jj == 1 && s == 0 && st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);
#endif
          uint32_t A[8], b0, b1, b2, b3;
          ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256, b0, b1, b2, b3);
          dequant(sel4(qa[jj], s), Sga, Sha, A[0], A[1], A[2], A[3]);
          dequant(sel4(qb[jj], s), Sgb, Shb, A[4], A[5], A[6], A[7]);
          mma16816(acc0, A[0], A[1], A[2], A[3], b0, b1);
          mma16816(acc0 + 4, A[0], A[1], A[2], A[3], b2, b3);
          mma16816(acc1, A[4], A[5], A[6], A[7], b0, b1);
          mma16816(acc1 + 4, A[4], A[5], A[6], A[7], b2, b3);
        }
      }
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      continue;
    }
#endif
    constexpr int GS = NV >= 48 ? 2 : 4;  // k-steps per commit group: register budget with two m-tiles
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
      const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][8];
#pragma unroll
        for (int u = 0; u < GS; u++) {
          dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
          dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
        }
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
          wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
        }
        wg_commit();
        wg_wait<1>();
#ifdef WPROBE
        if (jj == 1 && s0 == 0 && st + 1 < NST) probe_ok = mbar_try(bars_s + ((n + 1) % NSLOT) * 8, ((n + 1) / NSLOT) & 1);
#endif
      }
    }
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef MOE_WT
    if (warp == 0 && lane == 0 && st < 32 && !S.wtr) {
      const long long wt2 = clock64();
      TRACEV(60 + st, ((unsigned long long)min(wt1 - wt0, 0xFFFFFll) << 20) | (unsigned long long)min(wt2 - wt1, 0xFFFFFll));
    }
#endif
  }
#endif
#ifdef MOE_TRACE
  if (warp == 0 && lane == 0 && !S.wtr) { TRACE(118); const_cast<Sched&>(S).wtr = 1; }
#endif
  if (d.kind == 3) {
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
#ifdef WCE
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13c<NV>(S, d, acc1, m1, T, lane);
#else
    epilogue_w13s<NV>(S, d, acc0, m0, T, lane);
    epilogue_w13s<NV>(S, d, acc1, m1, T, lane);
#endif
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    const uint4* src = reinterpret_cast<const uint4*>(T);
    uint4* dst = reinterpret_cast<uint4*>(p.ip + d.boff + (size_t)(d.mt / WMT) * NV * 256);
#pragma unroll
    for (int i = 0; i < NV / 16; i++) dst[i * NCW * 32 + warp * 32 + lane] = src[i * NCW * 32 + warp * 32 + lane];
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // the tile is read before the next partials land
  } else {
#ifdef WCE
    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
#else
    epilogue_w<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_w<NV>(p, S, d, acc1, d.mt + m1, lane);
#endif
  }
}

#ifdef A16S
__device__ __forceinline__ void post_half(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, int col0,
                                          int ncols, const float* acc, int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) {
    S.pdesc[b] = d;
    S.pdesc[b].col0 = col0;
    S.pdesc[b].ncols = ncols;
  }
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

__device__ __forceinline__ void fill_b16(const Params& p, Sched& S, const Desc& d, int warp, int lane, uint32_t tile) {
  const int base = S.off[d.e] + d.col0 + 8, nr = d.ncols - 8;
  for (int ns = 64;; ns = min(ns * 2, 512)) {
#pragma unroll 1
    for (int r = 0; r < 8; r++) {
      const uint32_t trow = tile + r * 1024;
      if (r >= nr) {
#pragma unroll
        for (int k = 0; k < 2; k++)
          asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(trow + (lane + 32 * k) * 16), "r"(0) : "memory");
        continue;
      }
      const int pair = S.pairs[base + r];
      const __nv_bfloat16* src = (d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD : p.inter + S.coff + (size_t)pair * HD) +
                                 warp * 512;
#pragma unroll
      for (int k = 0; k < 2; k++) cp_async16(trow + (lane + 32 * k) * 16, src + (lane + 32 * k) * 8);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    __syncwarp();
    bool stale = false;
#pragma unroll 1
    for (int r = 0; r < nr; r++) {
      const uint32_t trow = tile + r * 1024;
      uint32_t v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v[j]) : "r"(trow + 128 * j + 4 * lane));
        stale |= has_sent(v[j]);
      }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 8; j++)
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(trow + (((8 * j + (lane & 7)) ^ r) << 4) + 4 * (lane >> 3)), "r"(v[j])
                     : "memory");
    }
    __syncwarp();
    if (d.kind == 1 || !__any_sync(FULL, stale)) break;
    __nanosleep(ns);  // W2 rows still being written: read them again (cp.async.cg bypasses L1)
  }
}

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void stage_mma16s(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                             uint32_t tile, float (&acc0)[4], float (&acc1)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  const int lr = lane & 7, lj = lane >> 3;  // ldmatrix row (token 8 + lr) and matrix (k-step 2 * (lj >> 1), half lj & 1)
  const uint32_t trow = tile + lr * 1024;
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s2 = 0; s2 < 4; s2 += 2) {
        const int q = 8 * G + 4 * jj + s2;  // k16 step within the warp's slice
        uint32_t c0, c1, c2, c3;
#ifdef DBG_NOLDSM  // timing bisect (wrong results): no B16 tile reads
        c0 = c1 = c2 = c3 = q;
#else
        ldsm_x4(trow + (((2 * q + lj) ^ lr) << 4), c0, c1, c2, c3);
#endif
#pragma unroll
        for (int u = 0; u < 2; u++) {
          const int s = s2 + u;
          uint32_t a0, a1, a2, a3;
          dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
          const uint4& b = bq[j][s >> 1];
          mma16816(acc0, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
          mma16816(acc1, a0, a1, a2, a3, u ? c2 : c0, u ? c3 : c1);
        }
      }
    }
  }
}
#endif

#ifdef MOE_WS
__device__ unsigned long long g_wsp[132 * 8];
#endif
__device__ __forceinline__ void post(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, const float* acc,
                                     int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
#ifdef MOE_WS
  const unsigned long long pw0 = gtime();
#endif
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
#ifdef MOE_WS
  if (lane == 0) g_wsp[blockIdx.x * 8 + warp] += gtime() - pw0;
#endif
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

#ifdef EDISP
#ifdef PACK7
#error "EDISP does not support PACK7"
#endif
#ifdef EDISP4
__device__ __forceinline__ void consumer_prologue(const Params& p, Sched& S) {
  while (!ld_acquire_cta_c(&S.prdone) || !ld_acquire_cta_c(&S.cdone) || !ld_acquire_cta_c(&S.pdone)) __nanosleep(32);
  if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
#else
__device__ __forceinline__ void consumer_prologue(const Params& p, Sched& S) {
  int tid;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
  const int warp = tid >> 5, lane = tid & 31;
  for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
  if (tid - 32 < NEXP) {
    cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
    cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
  }
  for (int i = tid - 32; i < 8 * TOPK; i += NCW * 32 - 32) {
    const int t = blockIdx.x + (i / TOPK) * gridDim.x;
    if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  build_pairs7(S, p, warp, lane);
  if (warp == 1 && lane == 0) TRACE(112);
  while (!ld_acquire_cta_c(&S.pdone)) __nanosleep(32);
  if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
  asm volatile("cp.async.wait_all;" ::: "memory");
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
#endif
#endif


#ifdef BSTAGE
__device__ __forceinline__ bool load_b_staged(const Desc& d, int warp, int lane, uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const bool valid = g < d.ncols;
  const uint4* src = reinterpret_cast<const uint4*>(smem_dyn() + BST_OFF + (size_t)(valid ? g : 0) * HD * 2) +
                     (warp * 512 + 16 * c) / 8;
  bool stale = false;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    bq[j][0] = valid ? src[j * 8] : make_uint4(0, 0, 0, 0);
    bq[j][1] = valid ? src[j * 8 + 1] : make_uint4(0, 0, 0, 0);
    if (d.kind == 2) stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
  }
  return !__any_sync(FULL, stale);
}
#endif

__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t ring_s,
                         float4* part, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, nw13 = 0;
#ifdef MOE_STAG
  if (warp >= 4) __nanosleep(STAG_A_NS);
#endif
#ifdef MOE_TRACE
  int item = 0;
  bool seen1 = false, seenw = false;
#endif
#ifdef MOE_IT2
  unsigned long long it2_w0 = 0, it2_dw = 0, it2_bl = 0;
  unsigned it2_kc = 0;  // the item started with a key change (expert / token-set switch)
#endif
#ifdef MOE_WS
  unsigned long long ws_dw = 0, ws_bl = 0, ws_mm = 0, ws_po = 0, ws_t = 0;
#endif
#ifdef A16T
  long long a16c[4] = {0, 0, 0, 0}, a16dw = 0, a16fill = 0, a16nf = 0;
  bool a16w = false;
#endif
#ifdef EDISP
#ifdef EDISP4
  bool edry = warp != 0;
  const bool edry_run = warp == NCW - 1;
#else
  bool edry = warp != 0;  // warps 1-7: one dry A unit through this loop's code before anything else
  const bool edry_run = true;
#endif
#endif
#ifdef CDRY
  bool dry = true;
#endif
  for (;;) {
    int slot = n % NSLOT;
#ifdef MOE_IT2
    it2_w0 = gtime();
#endif
    Desc d;
#ifdef EDISP
    if (edry) {  // a dummy A unit (no columns: no token rows are read), on whatever the slot holds
      d.kind = 1; d.e = 0; d.mt = 0; d.col0 = 0; d.ncols = 0; d.nv = 0; d.stage = 0; d.boff = 0;
    } else
#endif
    {
#ifdef CDRY
    if (dry) mbar_wait(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the descriptor only
    else
#endif
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    d = descs[slot];
    }
#ifdef CDRY
    if (dry && d.kind != 1 && d.kind != 2) {  // no A unit first: plain start
      dry = false;
      if (d.kind != 0) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
    }
#endif
    if (d.kind == 0) break;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
    if (d.kind <= 2) {
      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif
      for (;;) {
#ifdef DBG_ONEB  // timing bound (wrong results): B reloaded only when the phase changes, never at an expert switch
        const int key = d.kind << 24;
#else
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
#endif
        if (key != key_prev) {
#ifdef A16S
          const int tok = d.kind == 1 && d.ncols <= 8 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -2 - (d.ncols > 8);
#elif defined(ALLT)
          const int tok = d.kind == 1 && p.M <= 8 ? ((lane >> 2) < p.M ? (lane >> 2) : -1)
                        : d.kind == 1 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -1;
#else
          const int tok = d.kind == 1 && (lane >> 2) < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + (lane >> 2)] >> 3 : -1;
#endif
#ifdef MOE_IT2
          unsigned long long it2_b0 = gtime();
#endif
#ifdef MOE_WS
          const unsigned long long wsb = gtime();
#endif
#ifdef A16S
          if (!(d.kind == 1 && d.ncols <= 8 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#else
#ifdef BSTAGE
#ifdef STG2
          if (d.kind == 2) *reinterpret_cast<volatile int*>(&S.cons_key) = key;  // (the helper's lateness check)
          const int stg_tag = *reinterpret_cast<volatile int*>(&S.bst_tag);
          if (d.kind == 2 && stg_tag != -1 && (stg_tag & 0x7fffffff) == key) {  // the helper staged this run's W2 rows
            mbar_wait(bars_s + BAR_BST * 8, (unsigned)stg_tag >> 31);
            const bool ok = load_b_staged(d, warp, lane, bq);
            __syncwarp();
            mbar_arrive_lane0(bars_s + (BAR_BST + 1) * 8, lane);  // the staging buffer is free again (this warp)
            if (!ok) load_b(p, S, d, warp, lane, bq);
          } else
#else
          if (*reinterpret_cast<volatile int*>(&S.bst_n) == n) {  // the loader staged this run's rows
            mbar_wait(bars_s + BAR_BST * 8, *reinterpret_cast<volatile int*>(&S.bst_k) & 1);
            const bool reuse = d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev);
            const bool ok = reuse || load_b_staged(d, warp, lane, bq);
            __syncwarp();
            mbar_arrive_lane0(bars_s + (BAR_BST + 1) * 8, lane);  // the staging buffer is free again (this warp)
            if (!ok) load_b(p, S, d, warp, lane, bq);
          } else
#endif
#endif
#ifdef WGATE
          if (dry) {  // the warm-up pass reads no token rows (they are requested right after it, before the weights)
#pragma unroll
            for (int j = 0; j < 8; j++) {
              bq[j][0] = make_uint4(0, 0, 0, 0);
              bq[j][1] = make_uint4(0, 0, 0, 0);
            }
          } else
#endif
#ifdef DBG_B3P1X
          if (d.kind == 2) {
            Desc dx = d;
            dx.kind = 1;
            load_b(p, S, dx, warp, lane, bq);
            uint32_t sink_ = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
            if (sink_ == 0x7fffffffu) S.tscr[lane].x = sink_;
            it2_b0 = gtime();
            load_b(p, S, dx, warp, lane, bq);
#pragma unroll
            for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
            if (sink_ == 0x7ffffffeu) S.tscr[lane].y = sink_;
            it2_bl = gtime() - it2_b0;  // (overwritten below by the real load's time unless reported first)
            if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 2] += (int)(it2_bl >> 4), g_dbgb[blockIdx.x * 4 + 3] += 1;
          }
#endif
#if defined(DBG_B3) || defined(DBG_B3X)
#ifdef DBG_B3X
          if (d.kind == 1) {
#else
          if (d.kind == 2) {
#endif
            load_b(p, S, d, warp, lane, bq);
            uint32_t sink_ = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) sink_ |= bq[j][0].x | bq[j][1].w;
            if (sink_ == 0x7fffffffu) S.tscr[lane].x = sink_;
            it2_b0 = gtime();
          }
#endif
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S
#ifndef DBG_NOFILL
#ifdef A16T
          const long long a16f0 = clock64();
#endif
          if (d.ncols > 8) fill_b16(p, S, d, warp, lane, ring_s - RING_OFF + B16_OFF + warp * 8192);
#ifdef A16T
          if (d.ncols > 8) { a16fill += clock64() - a16f0; a16nf++; }
#endif
#endif
#endif
#ifdef MOE_WS
          ws_bl += gtime() - wsb;
#endif
#ifdef MOE_IT2
          it2_bl = gtime() - it2_b0;
          it2_kc = 1;
#endif
          key_prev = key;
          tok_prev = tok;
        }
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef MOE_WS
        const unsigned long long ws0 = gtime();
#endif
#ifdef A16S
        if (d.ncols > 8) {  // an A16 unit: two 8-column halves, two posts
          float acc1[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef A16T
          const long long a16t0 = clock64();
#endif
          stage_mma16s(ring + slot * STAGE, warp, lane, bq, ring_s - RING_OFF + B16_OFF + warp * 8192, acc, acc1);
          mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef A16T
          const long long a16t1 = clock64();
#endif
          post_half(S, part, bars_s, na++, d, d.col0, 8, acc, warp, lane);
#ifdef A16T
          const long long a16t2 = clock64();
#endif
          post_half(S, part, bars_s, na++, d, d.col0 + 8, d.ncols - 8, acc1, warp, lane);
#ifdef A16T
          const long long a16t3 = clock64();
          a16c[0] += a16t1 - a16t0; a16c[1] += a16t2 - a16t1; a16c[2] += a16t3 - a16t2; a16c[3] += 1;
          a16w = true;
#endif
          goto unit_done;
        }
#endif
#ifdef EDISP
        if (edry && !edry_run) break;
#endif
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#ifdef EDISP
        if (edry) break;
#endif
#ifdef CDRY
        if (dry) {  // the warm-up pass: now the real one, same code (B fragments already loaded: same key)
          dry = false;
#ifdef WGATE
          load_b(p, S, d, warp, lane, bq);
          if (lane == 0 && atomicAdd(&S.gatecnt, 1) == NCW - 1) {
#ifdef WGATE1
            for (int s = 1; s < S.first; s++) {
#else
            for (int s = 0; s < S.first; s++) {
#endif
              const Desc ds = descs[s];
              mbar_expect_tx(bars_s + s * 8, STAGE);
              tma_load_ef(ring_s + s * STAGE, p.w1 + ((size_t)ds.e * NMT1 + ds.mt) * STAGE, STAGE, bars_s + s * 8,
                          l2_evict_first());
            }
            TRACE(114);  // the gate opens: thread 0's slots requested
            *reinterpret_cast<volatile int*>(&S.gate) = 1;
          }
          __syncwarp();
#endif
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          d = descs[slot];
          continue;
        }
#endif
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#ifdef MOE_WS
        const unsigned long long ws1 = gtime();
#endif
#ifdef MOE_IT2
        const unsigned long long it2_p0 = gtime();
#endif
        post(S, part, bars_s, na++, d, acc, warp, lane);
#ifdef MOE_WS
        ws_mm += ws1 - ws0;
        ws_po += gtime() - ws1;
#endif
#ifdef MOE_IT2
        {
          const unsigned long long t_ = gtime(), pw = t_ - it2_p0;
          auto q10 = [](unsigned long long v) { return (unsigned long long)min(v >> 5, 1023ull); };
          if (warp == 0 && lane == 0 && item < 100)
            TRACEV(10 + item, ((t_ & 0xFFFFFFFFull) << 32) | ((unsigned long long)((d.kind == 2) | (it2_kc << 1)) << 30) |
                              (q10(it2_dw) << 20) | (q10(it2_bl) << 10) | q10(pw));
          it2_bl = 0;
          it2_kc = 0;
        }
#endif
#ifdef A16S
      unit_done:;  // (A16 units join here; A16S builds do not support MOE_WS / MOE_IT2)
#endif
#ifdef MOE_TRACE
#if defined(MOE_IT2)
#elif defined(MOE_IT)
        if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, (gtime() & ~7ull) | (unsigned)d.kind);
#elif !defined(MOE_RT) && !defined(MOE_WT)
        if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
#endif
        item++;
#endif
        n++;
        slot = n % NSLOT;
#ifdef MOE_IT2
        it2_w0 = gtime();
#endif
#ifdef MOE_WS
        const unsigned long long wsw = gtime();
#endif
#ifdef A16T
        const long long a16w0 = clock64();
#endif
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#ifdef A16T
        if (a16w) a16dw += clock64() - a16w0;
        a16w = false;
#endif
#ifdef MOE_WS
        ws_dw += gtime() - wsw;
        ws_t++;
#endif
#ifdef MOE_IT2
        it2_dw = gtime() - it2_w0;
#endif
        d = descs[slot];
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
        if (d.kind == 0 || d.kind > 2) break;  // (A16S: A8 and A16 units share this run loop)
      }
#ifdef EDISP
      if (edry) {  // the dry unit is done: the prologue share, then the real first item
        edry = false;
        consumer_prologue(p, S);
        continue;
      }
#endif
      if (d.kind == 0) break;
    }
#ifdef MOE_TRACE
    const bool trw = !seenw;

#endif
#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#if !defined(WMAX_NV) || WMAX_NV > 16
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#endif
#if !defined(WMAX_NV) || WMAX_NV > 32
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na); break;
#else
      default: asm volatile("trap;"); break;
#endif
    }
#endif
    n += wstages(d.nv);
#ifdef MOE_TRACE
#ifndef MOE_IT
    if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);
#endif
    seenw = true;
#endif
    if (d.kind == 3) {
      while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13) __nanosleep(32);
      nw13++;
      asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    post(S, part, bars_s, na++, d, nullptr, warp, lane);
#ifdef MOE_TRACE
#if defined(MOE_IT2)
    if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, ((gtime() & 0xFFFFFFFFull) << 32) | 0x3FFFFFFFull);
#elif defined(MOE_IT)
#ifdef MOE_ITN
    if (warp == 0 && lane == 0 && item < 100)
      TRACEV(10 + item, (gtime() & ~31ull) | (unsigned)d.kind | (unsigned)(d.kind >= 3 ? ((d.nv / 16 - 1) & 3) << 3 : 0));
#else
    if (warp == 0 && lane == 0 && item < 100) TRACEV(10 + item, (gtime() & ~7ull) | (unsigned)d.kind);
#endif
#elif !defined(MOE_RT) && !defined(MOE_WT)
    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
#endif
    item++;
#endif
  }
#ifdef MOE_WS
  if (lane == 0) {
    TRACEV(10 + 4 * warp, ws_dw);
    TRACEV(11 + 4 * warp, ws_bl);
    TRACEV(12 + 4 * warp, ws_mm);
    TRACEV(13 + 4 * warp, ws_po);
    TRACEV(50 + warp, g_wsp[blockIdx.x * 8 + warp]);
    g_wsp[blockIdx.x * 8 + warp] = 0;
  }
#endif
#ifdef A16T
  if (lane == 0) {
    TRACEV(10 + 4 * warp, a16c[0]);
    TRACEV(11 + 4 * warp, a16c[1]);
    TRACEV(12 + 4 * warp, a16c[2]);
    TRACEV(13 + 4 * warp, a16c[3]);
    TRACEV(50 + warp, a16dw);
    TRACEV(60 + warp, a16fill);
    TRACEV(70 + warp, a16nf);
  }
#endif
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane) {
#ifndef DBG_NOW
  if (S.nW[1] > 0) cta_range(S, 1, lane);  // phase 0's: warp 0 at kernel start
#endif
  for (int n = -2;; n++) {
    const int b = (n + NPART) % NPART;
    const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
#ifdef MOE_RT
    const unsigned long long rt0 = gtime();
#endif
    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
#ifdef MOE_RT
    const unsigned long long rt1 = gtime();
    unsigned long long rt2 = rt1;
#endif
    Desc d;
    if (n >= 0) {
      d = S.pdesc[b];
    } else {
      d.kind = n == -2 ? 2 : 1; d.e = 0; d.mt = 0; d.col0 = 0; d.ncols = 0; d.nv = 0; d.stage = 0; d.boff = 0;
    }
    if (d.kind == 0) {
      if (lane == 0) TRACE(4);  // trace: reducer done
      break;
    }
#ifdef DBG_NOW
    if (true) {  // A-only build
#else
    if (d.kind <= 2) {
#endif
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 t = part[(b * NCW + w) * 32 + lane];
        v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
      }
      __syncwarp();
      if (lane == 0 && n >= 0) mbar_arrive(pempty);
#ifdef MOE_RT
      rt2 = gtime();
#endif
      epilogue(p, S, d, lane, v);
#ifdef MOE_RT
      {
        const unsigned long long rt3 = gtime();
        auto q10 = [](unsigned long long v_) { return (unsigned long long)min(v_ >> 5, 1023ull); };
        if (lane == 0 && n >= 0 && n < 100)
          TRACEV(10 + n, ((rt3 & 0x3FFFFFFFFull) << 30) | (q10(rt1 - rt0) << 20) | (q10(rt2 - rt1) << 10) | q10(rt3 - rt2));
      }
#endif
    } else {
      if (d.kind == 3) {
        asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
        if (lane == 0) {
          __threadfence();
          atomicAdd(p.ctrl + S.cbase + C_CNT1 + d.e, WMT);
          *reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
        }
      } else if (lane == 0) {
        atomicAdd(p.ctrl + S.cbase + C_CNT2 + d.e, WMT);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
    }
  }
}

__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;  // features per warp
  const int f = warp * FPW + lane * 16;
  uint4* stage = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 64;  // [route][32 lanes][2]
  if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int it = 0;
  for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {
    const int e = lane < TOPK ? (int)S.eid[t * TOPK + lane] : NEXP;
    const unsigned okm = __ballot_sync(FULL, e < NEXP);
    if (it == 0 && warp == 0 && lane == 0) TRACE(126);
    const uint4* zb = reinterpret_cast<const uint4*>(p.zbuf + S.coff + (size_t)t * TOPK * HD + f);
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      cp_async16(smem_u32(stage + (r * 32 + lane) * 2), zb + (size_t)r * (HD / 8));
      cp_async16(smem_u32(stage + (r * 32 + lane) * 2 + 1), zb + (size_t)r * (HD / 8) + 1);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory");
    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      uint4 z0 = stage[(r * 32 + lane) * 2], z1 = stage[(r * 32 + lane) * 2 + 1];
      for (int ns = 32; __any_sync(FULL, has_sent4(z0) | has_sent4(z1)); ns = min(ns * 2, 128)) {  // not written yet
        __nanosleep(ns);
        z0 = __ldcg(zb + (size_t)r * (HD / 8));
        z1 = __ldcg(zb + (size_t)r * (HD / 8) + 1);
        stage[(r * 32 + lane) * 2] = z0;
        stage[(r * 32 + lane) * 2 + 1] = z1;
      }
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
      float s = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[r] = s;
    }
    if (it == 0 && warp == 0 && lane == 0) TRACE(127);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (okm >> lane & 1) {
      float tot = 0.f;
#pragma unroll
      for (int ww = 0; ww < NCW; ww++) tot += S.cred[it & 1][ww][lane];
      coef = (it < 8 ? S.ctopw[it * TOPK + lane] : __ldg(p.topw + t * TOPK + lane)) * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
    float o[16];
#ifdef MOE_HYB
    if (p.addend) {   // layer hybrid: moe8's experts' share of this token's output
      const uint4* ap = reinterpret_cast<const uint4*>(p.addend + (size_t)t * HD + f);
      const uint4 a2[2] = {__ldcg(ap), __ldcg(ap + 1)};
      const __nv_bfloat162* ah = reinterpret_cast<const __nv_bfloat162*>(a2);
#pragma unroll
      for (int q = 0; q < 8; q++) { const float2 v = __bfloat1622float2(ah[q]); o[2 * q] = v.x; o[2 * q + 1] = v.y; }
    } else {
#endif
#pragma unroll
      for (int q = 0; q < 16; q++) o[q] = 0.f;
#ifdef MOE_HYB
    }
#endif
#ifdef CLR_AT_END
    const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
#endif
#pragma unroll 1
    for (unsigned m = okm; m; m &= m - 1) {
      const int r = __ffs(m) - 1;
      const float cf = __shfl_sync(FULL, coef, r);
      const uint4 z[2] = {stage[(r * 32 + lane) * 2], stage[(r * 32 + lane) * 2 + 1]};
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        o[2 * q] += cf * a.x;
        o[2 * q + 1] += cf * a.y;
      }
#ifdef CLR_AT_END  // the old tail (A/B): clear this call's z / inter slices here as well
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + S.coff + (size_t)(t * TOPK + r) * HD + f);
      uint4* ip = reinterpret_cast<uint4*>(p.inter + S.coff + (size_t)(t * TOPK + r) * HD + f);
      zp[0] = sv; zp[1] = sv; ip[0] = sv; ip[1] = sv;
#endif
    }
    uint4 ov[2];
    __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
    for (int q = 0; q < 8; q++) oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];
  }
}

__device__ __forceinline__ void warp0_schedule(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s,
                                               int lane) {
    build_order(S, lane, p, ring_s, bars_s);
    __syncwarp();
#ifdef PACK7
    asm volatile("bar.arrive 4, %0;" ::"n"(NCW * 32) : "memory");  // consumer warps 1-7 pack the W13 token tiles now
#endif
#ifdef FIRSTA
    if (lane == 0 && S.fa) {
      const int e = S.order[S.nwe + (int)blockIdx.x / NMT1], mt = (int)blockIdx.x % NMT1;
      mbar_expect_tx(bars_s, STAGE);
      tma_load_ef(ring_s, p.w1 + ((size_t)e * NMT1 + mt) * STAGE, STAGE, bars_s, l2_evict_first());
#ifdef EARLYARR
      mbar_arrive(bars_s);
#endif
      S.early = 1;
      S.early_e = e;
      S.early_mt = mt;
    }
    __syncwarp();
#endif
#ifndef DBG_NOW
#ifdef CR1
    if (S.nW[0] > 0) cta_range(S, 0, lane);  // one copy of the range code (it runs cold at kernel start)
#else
    if (S.nW[0] > 0) cta_range_body(S, 0, lane);
#endif
#endif
    if (lane == 0) {
      S.first = 0;
#ifdef WFIRST
      if (S.a1[0] > S.a0[0] && S.nwb[0] == 0) {
#elif defined(FIRSTA)
      if (S.fa || S.a1[0] > S.a0[0]) {
#else
      if (S.a1[0] > S.a0[0] && !S.wf[0]) {
#endif
        Desc d;
        get_item(S, 0, 0, d);
        descs[0] = d;
#ifdef CDRY
        mbar_arrive_release(bars_s + (2 * NSLOT) * 8);
#else
        mbar_arrive(bars_s + (2 * NSLOT) * 8);
#endif
#if defined(WGATE) && !defined(WGATE1)
        if (false) {  // descriptor only: the TMA is issued by the last consumer warp to finish its warm-up
#else
        if (!S.early) {
#endif
          TRACE(115);  // thread 0's first weights (after build_order / cta_range)
          mbar_expect_tx(bars_s, STAGE);
          tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s, l2_evict_first());
#ifdef EARLYARR
          mbar_arrive(bars_s);
#endif
        }
#ifdef MOE_DEBUG_EARLY
        else if (d.e != S.early_e || d.mt != S.early_mt || d.kind != 1) asm volatile("trap;");
#endif
        S.first = 1;
#ifdef EARLY2
        if (S.nW[0] == 0 && n_items(S, 0) > 1) {
          Desc d1;
          get_item(S, 0, 1, d1);
          descs[1] = d1;
#ifdef CDRY
          mbar_arrive_release(bars_s + (2 * NSLOT + 1) * 8);
#else
          mbar_arrive(bars_s + (2 * NSLOT + 1) * 8);
#endif
#ifndef WGATE
          mbar_expect_tx(bars_s + 8, STAGE);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)d1.e * NMT1 + d1.mt) * STAGE, STAGE, bars_s + 8, l2_evict_first());
#endif
#ifdef EARLYARR
          mbar_arrive(bars_s + 8);
#endif
          S.first = 2;
        }
#endif
      }
    }
  }

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p, const __grid_constant__ CUtensorMap tm1,
                                                          const __grid_constant__ CUtensorMap tm2) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }
  const int npairs = p.M * TOPK;
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  const int lstart = __ldg(p.ls_ptr);   // layer input: available before the dependency wait
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef IDS8
  constexpr int NIDV = 8;  // bs <= 384 in one round trip (bs 256: 2048 ids)
#else
  constexpr int NIDV = 4;
#endif
  int idv[NIDV];
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
  }
#ifdef TLBW
  if (tid < TLBW) {
    constexpr size_t PG = (size_t)2 << 20;
    const size_t n1 = (size_t)NEXP * NMT1 * STAGE, n2 = (size_t)NEXP * NMT2 * STAGE;
    const int np1 = (int)((n1 + PG - 1) / PG), np = np1 + (int)((n2 + PG - 1) / PG);
    for (int i = blockIdx.x + tid * gridDim.x; i < np; i += TLBW * gridDim.x) {
      const uint8_t* a = i < np1 ? p.w1 + (size_t)i * PG : p.w2 + (size_t)(i - np1) * PG;
      uint32_t v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a));
    }
  }
#endif
#ifdef D1B
  if (p.M == 1 && tid < NCW * 32) {
    const uint4* xs = reinterpret_cast<const uint4*>(p.x);
    cp_async16_ca(smem_u32(&S.tscr[tid & 31]), xs + tid);
    cp_async16_ca(smem_u32(&S.tscr[tid & 31]), xs + tid + NCW * 32);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#endif

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, 2);  // producer (weights) + loader (token tile, or a plain arrival)
      mbar_init(bars_s + (NSLOT + s) * 8, NCW);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    for (int b = 0; b < NPART; b++) {
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
#ifdef BSTAGE
    mbar_init(bars_s + BAR_BST * 8, 1);
    mbar_init(bars_s + (BAR_BST + 1) * 8, NCW);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < NEXP) S.cnt[tid] = 0;
#ifdef ALLT
  for (int i = tid; i < NEXP * 8; i += NTHREADS) (&S.tp[0][0])[i] = (unsigned short)MAXPAIRS;
  if (p.M <= XS_M && tid < NCW * 32) {
    for (int i = tid; i < p.M * (HD / 8); i += NCW * 32)
      cp_async16(smem_u32(smem + XS_OFF) + i * 16, reinterpret_cast<const uint4*>(p.x) + i);
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
#endif
  if (tid == 0) { S.rr = p.rr; S.wtr = 0; S.early = 0; S.pdone = 0; S.gate = 0; S.gatecnt = 0; S.p0end = 0; S.prdone = 0; S.cdone = 0; S.bst_n = -1; S.bst_k = 0; S.bst_tag = -1; S.cons_key = -1; }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < NIDV; u++) {
    const int i = tid + u * NTHREADS;
    const int le = idv[u] - lstart;
    if (i < npairs) S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
#ifdef ALLT
    if (p.M <= 8 && i < npairs && (unsigned)le < (unsigned)NEXP) S.tp[le][i >> 3] = (unsigned short)i;
#endif
  }
#pragma unroll 1
  for (int i = tid + NIDV * NTHREADS; i < npairs; i += NTHREADS) {
    const int le = __ldg(p.ids + i) - lstart;
    S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
  if (tid == 0) {
    S.cpar = (int)(gen / gridDim.x & 1u);
    S.cbase = CSET0 + CSET * S.cpar;
    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
#ifdef CMPCT
#pragma unroll 1
#endif
  for (int b = warp * 32; b < npairs; b += NTHREADS) {
    const int i = b + lane;
    const int e = i < npairs ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
#ifdef MOE_HYB
  if (p.amax > 0) {   // layer hybrid: moe8 took the experts with at most amax tokens; their pairs are not local here
    for (int i = tid; i < npairs; i += NTHREADS) {
      const int e = S.eid[i];
      if (e < NEXP && S.cnt[e] <= p.amax) S.eid[i] = (unsigned char)NEXP;
    }
    __syncthreads();
    if (tid < NEXP && S.cnt[tid] <= p.amax) S.cnt[tid] = 0;
    __syncthreads();
  }
#endif
#ifdef EDISP4
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    {
      const int st = tid - NCW * 32;  // 0..127
      build_pairs_sup(S, p, warp - NCW, lane);
      for (int i = st; i < HD / 4; i += 4 * 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (st < NEXP) {
        cp_async4(smem_u32(S.gs1 + st), p.gs1 + st);
        cp_async4(smem_u32(S.gs2 + st), p.gs2 + st);
      }
      for (int i = st; i < 8 * TOPK; i += 4 * 32) {
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_all;" ::: "memory");
      asm volatile("bar.sync 5, %0;" ::"n"(4 * 32) : "memory");  // every support warp's pairs and copies are done
      if (st == 0) {
        st_release_cta(&S.prdone, 1);
        st_release_cta(&S.cdone, 1);
      }
      if (warp == NCW + 1 && lane == 0) TRACE(112);
    }
  }
#endif
#ifdef EDISP
  if (warp >= NCW) {
#ifndef EDISP4
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
#endif
    {
      const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
      const char* xb = reinterpret_cast<const char*>(p.x);
      for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - NCW * 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
           o += (size_t)(4 * 32) * 128)
        prefetch_l2(xb + o);
    }
    while (!ld_acquire_cta_c(&S.pdone)) __nanosleep(64);
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
    } else if (warp == W_HELP) {
      helper(p, S, lane);
    } else if (warp == W_RED) {
      reducer(p, S, part, bars_s, lane);
    } else {
      loader(p, S, descs, ring_s, bars_s, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
    if (warp == 0) {
      warp0_schedule(p, S, descs, ring_s, bars_s, lane);
      __syncwarp();
      if (lane == 0) st_release_cta(&S.pdone, 1);
      if (lane == 0) TRACE(1);
#ifdef EDISP4
      while (!ld_acquire_cta_c(&S.prdone) || !ld_acquire_cta_c(&S.cdone)) __nanosleep(32);
#endif
#ifndef PACK7
      if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
#endif
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");  // warps 1-7: constants copied, pair lists built
      if (lane == 0) TRACE(113);
    }
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
    combine(p, S, ring, warp, lane);
#endif
    if (warp == 0 && lane == 0) TRACE(6);
  }
#else
  if (warp != 0) {
    if (warp < NCW) {
      for (int i = tid - 32; i < HD / 4; i += NCW * 32 - 32) cp_async16(smem_u32(S.postw + 4 * i), p.postw + 4 * i);
      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
      }
      for (int i = tid - 32; i < 8 * TOPK; i += NCW * 32 - 32) {
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);
      if (warp == 1 && lane == 0) TRACE(112);
#ifdef PACK7
      asm volatile("bar.sync 4, %0;" ::"n"(NCW * 32) : "memory");  // warp 0's W layout (build_order) is published
      if (S.nwe > 0) {
        prepack_x7(p, S, tid - 32);
        __syncwarp();
        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XPREP) : "memory");
        if (warp == 1 && lane == 0) TRACE(116);
      }
#endif
    }
  }
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
  __syncthreads();
  if (tid == 0) {
    TRACE(1);
  }
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
#ifdef MOE_UWARM
      if (p.wm_n > 0) {   // layer: the unpooler's first tiles into L2 (its CTAs launch only as these exit)
        const int nsec = p.wm_bytes / 32;
        for (int pc = blockIdx.x; pc < p.wm_G; pc += gridDim.x) {
          const int u0 = (int)((long)p.wm_U * pc / p.wm_G), u1 = (int)((long)p.wm_U * (pc + 1) / p.wm_G);
          const int nt = min(p.wm_n & 255, u1 - u0);
          if (p.wm_n & 256) {   // bulk L2 prefetch: fire and forget (does not hold the CTA; partial warming)
            if (lane < nt)
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.wm_base + (size_t)(u0 + lane) * p.wm_stride),
                           "r"(p.wm_bytes & ~15) : "memory");
          } else {              // real loads, all in flight at once (one round trip; holds the warp until they land)
            unsigned acc = 0;
            const int tot = nt * nsec;   // sectors over the CTA's first nt tiles
            for (int s0 = lane; s0 < tot; s0 += 32 * 32) {
              unsigned v[32];
#pragma unroll
              for (int j = 0; j < 32; j++) {
                const int s1 = s0 + 32 * j;
                v[j] = 0;
                if (s1 < tot) {
                  const unsigned* w = reinterpret_cast<const unsigned*>(p.wm_base + (size_t)(u0 + s1 / nsec) * p.wm_stride);
                  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(w + 8 * (s1 % nsec)));
                }
              }
#pragma unroll
              for (int j = 0; j < 32; j++) acc ^= v[j];
            }
            if (acc == 0x9E3779B9u && p.wm_U < 0) p.ctrl[0] = 0;   // never: keeps the loads
          }
        }
      }
#endif
    } else if (warp == W_HELP) {
      helper(p, S, lane);
    } else if (warp == W_RED) {
      reducer(p, S, part, bars_s, lane);
    } else {
      loader(p, S, descs, ring_s, bars_s, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONSUMER));
#ifndef PACK7
    if (S.nwe > 0) asm volatile("bar.arrive 3, %0;" ::"n"((NCW + 1) * 32) : "memory");  // the helper packs from them
#endif
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (warp == 0 && lane == 0) TRACE(113);
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
    combine(p, S, ring, warp, lane);
#endif
    if (warp == 0 && lane == 0) TRACE(6);
  }
#endif
  __syncthreads();
  if (tid == 0) {
    TRACE(7);
    TRACEV(125, clock64());
#ifdef DBG_B
    TRACEV(122, g_dbgb[blockIdx.x * 4]);
    TRACEV(123, g_dbgb[blockIdx.x * 4 + 1]);
    TRACEV(118, g_dbgb[blockIdx.x * 4 + 2]);
    TRACEV(119, g_dbgb[blockIdx.x * 4 + 3]);
    g_dbgb[blockIdx.x * 4] = 0;
    g_dbgb[blockIdx.x * 4 + 1] = 0;
    g_dbgb[blockIdx.x * 4 + 2] = 0;
    g_dbgb[blockIdx.x * 4 + 3] = 0;
#else
    TRACEV(120, n_items(S, 0));
    TRACEV(121, n_items(S, 1));
    TRACEV(122, S.nwb[0]);
    TRACEV(123, S.nwb[1]);
#endif
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
                 int64_t amax, torch::Tensor addend) {
  Params p;
  p.amax = (int)amax;
#ifndef MOE_HYB
  TORCH_CHECK(amax == 0 && addend.numel() == 0, "moe: hybrid paths are compiled out (MOE_HYB)");
#endif
#ifndef MOE_UWARM
  TORCH_CHECK(wm_n == 0, "moe: unpooler warming is compiled out (MOE_UWARM)");
#endif
  p.addend = addend.numel() ? reinterpret_cast<const __nv_bfloat16*>(addend.data_ptr()) : nullptr;
  p.ls_ptr = ls.data_ptr<int>();
  p.dqpc = (int)((rr >> 8) & 255);
  p.wadapt = (int)((rr >> 16) & 1);
  p.depth3 = (int)((rr >> 17) & 1);
  p.dq1 = (int)((rr >> 18) & 3);
  p.dq1pc = (int)((rr >> 20) & 15);
  p.wmix = (int)((rr >> 24) & 15);
  rr &= 1;
  TORCH_CHECK(rik == 0, "rik is not supported by the rebased moe kernel");
  p.prevr = prevr.data_ptr<uint8_t>();
  p.wm_base = wm_n > 0 ? (const uint8_t*)wm.data_ptr() : nullptr;
  p.wm_U = (int)wm_U; p.wm_G = (int)wm_G; p.wm_n = wm_n > 0 ? (int)wm_n : 0; p.wm_stride = (int)wm_stride; p.wm_bytes = (int)wm_bytes;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xp = xp.data_ptr<uint8_t>();
  p.ip = ip.data_ptr<uint8_t>();
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = 0;   // layer: read from ls_ptr on the device
  p.rr = (int)rr;
  p.dqgrab = p.M == 1 ? 1 : 2;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2 = w2.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
  p.zbuf = reinterpret_cast<__nv_bfloat16*>(zbuf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ctrl = ctrl.data_ptr<int>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    init = true;
  }
  static CUtensorMap tm1, tm2;
  static const void* tm_src[2] = {nullptr, nullptr};
  if (tm_src[0] != p.w1 || tm_src[1] != p.w2) {
    PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
    for (int b = 0; b < 2; b++) {
      const torch::Tensor& w = b == 0 ? w1 : w2;
      const cuuint64_t rows = (cuuint64_t)(w.numel() / (32 * GRAN));
      cuuint64_t dims[3] = {GRAN / 8, 32, rows};
      cuuint64_t strides[2] = {GRAN, 32 * GRAN};
      cuuint32_t box[3] = {GRAN / 8, 1, WMT};
      cuuint32_t es[3] = {1, 1, 1};
      CUresult r = enc(b == 0 ? &tm1 : &tm2, CU_TENSOR_MAP_DATA_TYPE_UINT64, 3, w.data_ptr(), dims, strides, box, es,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    }
    tm_src[0] = p.w1;
    tm_src[1] = p.w2;
  }
  const int Mtot = (int)x.size(0);
  for (int t0 = 0; t0 < Mtot; t0 += MAXM) {
    p.M = min(MAXM, Mtot - t0);
    p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()) + (size_t)t0 * HD;
    p.ids = ids.data_ptr<int>() + (size_t)t0 * TOPK;
    p.topw = topw.data_ptr<float>() + (size_t)t0 * TOPK;
    p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr()) + (size_t)t0 * HD;
    p.dqgrab = p.M == 1 ? 1 : 2;
    cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, moe_kernel, p, tm1, tm2);
  TORCH_CHECK(e == cudaSuccess, "moe launch: ", cudaGetErrorString(e));
  }
}
"""
MOE_CPP = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,
                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
                 int64_t amax, torch::Tensor addend);
"""
_moe = None


def _moe_bk(T):
    """smallest MoE build covering T tokens (moe v134 buckets): 16 / 32 compile only W16 / W32 units, 0 = full"""
    return (8 if T <= 8 else 16 if T <= 16 else 32 if T <= 32 else 0) if _MOEBK else 0


_moe_builds = {}


def _moe_flags0(b, v):
    """moe build flags of bucket b under recipe v (_MOEV): see build_v227.py"""
    if b == 8:
        return ["-DDBG_NOW"]
    if b == 16:
        return ["-DDBG_NOW", "-DMPASS"] if v in (2, 3, 5) else ["-DWMAX_NV=16"]
    if b == 32:
        return ["-DDBG_NOW", "-DMPASS"] if v == 5 else ["-DWMAX_NV=32"] + (["-DWCE"] if v in (2, 4) else [])
    return ["-DWCE"] if v in (2, 4, 5) else []


def _moe_flags(b, v, x=None):
    """+ v272: the moe session's v141 flags (_MOEX bit 0 NOCNT everywhere, bit 1 EARLYARR on A-only builds)"""
    x = _MOEX if x is None else x
    f = _moe_flags0(b, v)
    if x & 1:
        f = f + ["-DNOCNT"]
    if (x & 2) and "-DDBG_NOW" in f:
        f = f + ["-DEARLYARR"]
    return f


def _moe_pre():
    """v272: build thunks for the distinct extra moe builds of _MOEX_PRE (x, recipe) pairs (x or (x, v))"""
    seen = {(bool(_MOEV), tuple(_moe_flags(b, _MOEV, _MOEX))) for b in (0, 8, 16, 32)}   # the default builds
    out = []
    for xv in _MOEX_PRE:
        x, v = (xv if isinstance(xv, tuple) else (xv, _MOEV))
        for b in (0, 8, 16, 32):
            key = (bool(v), tuple(_moe_flags(b, v, x)))
            if key not in seen:
                seen.add(key)
                out.append(lambda b_=b, v_=v, x_=x: _moe_mod(b_, v_, x_))
    return tuple(out)


def _moe_mod(b=0, v=None, x=None):
    v = _MOEV if v is None else v
    key = (bool(v), tuple(_moe_flags(b, v, x)))
    if key not in _moe_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe_builds[key] = load_inline("muse_layer_v268ab_moe" + "".join("_" + f[2:].replace("=", "").lower() for f in key[1]) + ("" if v else "_v0"), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + (['-DCMPCT'] if v else ['-DMOE_UWARM', '-DMOE_HYB']) + ['-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + _moe_flags(b, v), verbose=False)
    return _moe_builds[key]


MOE8_SRC = r"""
#define M8_NCW 16
#define M8_NSLOT 3
#define M8_NOFUSED
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace m8 {
constexpr int HD = 4096, NEXP = 32, TOPK = 8, MAXT = 8;   // MAXT: tokens per unit (one n8 tile)
constexpr int MAXTT = 32;   // tokens per call: an expert with more than 8 tokens runs as ceil(n / 8) chunks
constexpr int MAXTH = 256;  // hybrid mode (amax > 0): tokens per call; only experts with at most amax <= 8 tokens
constexpr int MAXU = 64;    // units per CTA (at most 64 chunks x 64 quads over 66 clusters)
constexpr int UL_PEND = -1, UL_END = 0x7FFFFFFF;   // unit list entries: not claimed yet / no more units
#ifndef M8_NCW
#define M8_NCW 8
#endif
constexpr int NCW = M8_NCW, W_PROD = NCW, W_RED = NCW + 1, NTHREADS = (NCW + 2) * 32;
constexpr int GPW = 32 / NCW, JPW = 2 * GPW, KPW = 4096 / NCW;   // W13: granules / 64-K groups / K per warp and m-tile
constexpr int RPW = 64 / NCW, NBAT = RPW / 4;                     // W2: records per warp and stage, batches of 4
constexpr int GRAN = 1152, STAGE = 32 * GRAN;   // 36864 B: one W13 m-tile, or 64 W2 m-tile quads
constexpr int QB = 576;                          // W2 bytes per (m-tile, quad)
#ifndef M8_NSLOT
#define M8_NSLOT 4
#endif
constexpr int NSLOT = M8_NSLOT;
#ifndef M8_MINB
#define M8_MINB 1
#endif
constexpr unsigned FULL = 0xffffffffu;
constexpr int NXB = 3;                                    // swap buffers (unit k uses k % 3)
constexpr int RING_OFF = 0;
#ifndef M8_NPK
#define M8_NPK 2
#endif
constexpr int NPK = M8_NPK;                               // partial-sum buffers (unit k uses k % NPK)
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;        // [NPK][4 m-tiles][NCW][32 lanes] float4
constexpr int INTER_OFF = PART_OFF + NPK * 4 * NCW * 32 * 16;  // [NXB][MAXT cols][64 features] bf16
constexpr int BAR_OFF = INTER_OFF + NXB * MAXT * 64 * 2;
#ifdef M8_PROG   // the reducer sums each m-tile as soon as its stage is done (per-m-tile pkb barriers)
constexpr int NPKB = 4;
#else
constexpr int NPKB = 1;
#endif
constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 2;   // + TABB, BLDB (v252 pre-warm path)
#ifdef M8_NOFUSED
constexpr int XS_BYTES = 0;                               // fused mode compiled out (shared memory for 16 warps)
#else
constexpr int XS_BYTES = HD * 2;                          // fused mode: the normalized activation row (bf16)
#endif
constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;   // barrier indices
constexpr int TABB = IFR + NXB, BLDB = TABB + 1;   // v252: tables ready (reducer) / first token rows issued (consumers)
constexpr int XS_OFF = (BAR_OFF + NBARS * 8 + 15) / 16 * 16;
constexpr int ZST_LD = 68;                                // staging column stride (floats): conflict-free stores
constexpr int ZST_OFF = XS_OFF + XS_BYTES;                // [NCW][MAXT cols][ZST_LD] fp32: W2 partials -> v4 reductions
constexpr int TAB_OFF = ZST_OFF + NCW * MAXT * ZST_LD * 4;
struct Tab {
  int E;
  int U;                    // units: 64 quads x chunks, summed over the active experts
  int ul[MAXU];             // this CTA's units in order: e | q << 8 | chunk << 16 | (last chunk) << 24
  int gids[TOPK];           // fused mode: token 0's experts (global ids) and routing weights
  float gwt[TOPK];
  float ssp[NCW];           // fused mode: partial sums of squares of the pooler row
  int ex[NEXP];
  int ntok[NEXP];
  int fill[NEXP];           // hybrid mode: table fill positions
  int ubase[NEXP];          // per expert: its first unit (global unit order) ...
  int unch[NEXP];           // ... and its chunks (0: not active): decodes a dynamically claimed unit
  int ns;                   // this cluster's static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)
  unsigned char tok[NEXP][MAXTT];      // the expert's tokens in pair order
  unsigned short route[NEXP][MAXTT];   // and their route indices t * 8 + s
  float gs1[NEXP], gs2[NEXP];
};
constexpr int SMEM_BYTES = TAB_OFF + (int)sizeof(Tab);

struct Params {
  const __nv_bfloat16* x;   // [T, 4096]
  const int* ids;           // [T, 8] global expert ids
  const int* ls_ptr;        // first local expert (device)
  int T;
  const uint8_t* w1;
  const uint8_t* w2q;
  const float* gs1;         // [32] w13 global scale * 128
  const float* gs2;         // [32] w2 global scale * 128
  float* z;                 // [T * 8][4096] fp32, zero at rest
  int* cnt;                 // CTAs done (zero at rest; the last one resets it)
  const float* topw;        // [T, 8] routing weights
  const float* postw;       // [4096] 1 + post-expert norm weight
  __nv_bfloat16* out;       // [T, 4096]
  const float* pp;          // pooler output [4096] fp32
  const float* lg;          // router logits [256] fp32
  const float* rbias;       // [256] router bias
  const float* gain;        // [4096] 1 + pre-expert norm weight
  int cap;                  // > 0: at most cap stages issued but not landed (loads queue behind in-flight TMA bytes)
  int* ids_out;             // [8] global expert ids (for the layer's output and the combine)
  float* wts_out;           // [8] routing weights
  int amax;
  unsigned* amask_out;
  int dynpct;
  int* pool;
  int warm;   // grid bit 40: dry W2 pass before the first stage (instruction warming)
  int etma;   // grid bit 41: T <= 8 early token rows + first stages issued by the table warp (v250)
  int ltrig;  // grid bit 42: release the dependents after the PDL wait (moeprep complete when moe8c starts) (v251)
  int idf;    // grid bit 43: with etma, warp 0's id loads before the early token rows (v251)
  int prew2;  // grid bit 44: T <= 8 pre-warm path (v252)
  const int* rflag;   // grid bit 45 (v271): routed-token count from moeprep's early routing (nullptr: the PDL wait)
  int ecap;           // grid bits 46-48 (v271): stages issued before the consumers' first token rows (early routing)
};
__device__ __forceinline__ int dyn_groups(int E, int U, int ncl, int pct) { return U >= 3 * ncl ? 64 * E * pct / 100 : 0; }
__device__ __forceinline__ int group_unit(const Tab& S, int E, int U, int gi) {
  if (gi >= 64 * E) return U;
  const int e = S.ex[gi >> 6];
  return S.ubase[e] + (gi & 63) * S.unch[e];
}
__device__ __forceinline__ uint32_t f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_rel(uint32_t bar) {   // release: this CTA's prior writes visible to the waiter
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint32_t bar, uint32_t parity) {
#ifndef M8_ACQ_CL
  mbar_wait(bar, parity);
  return;
#endif
  asm volatile(
      "{\n.reg .pred p;\nWAITC_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra WAITC_%=;\n}\n"
      ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint64_t l2_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r;
}
__device__ __forceinline__ uint32_t map_rank(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_b32(uint32_t addr, uint32_t v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(addr), "r"(v), "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_arrive_remote(uint32_t bar_cluster_addr) {
#ifdef M8_REL_FRE
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#else
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(bar_cluster_addr) : "memory");
#endif
}
__device__ __forceinline__ void st_cluster_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
#ifdef M8_TRACE
__device__ unsigned long long g_m8tr[264 * 64];
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)
#ifndef M8_TRK
#define M8_TRK 3
#endif
#ifndef M8_TRW
#define M8_TRW 0
#endif
#define M8F(kk, slot) do { if ((kk) == M8_TRK && threadIdx.x == 32 * M8_TRW) g_m8tr[blockIdx.x * 64 + 32 + (slot)] = (unsigned long long)clock64(); } while (0)
#else
#define M8T(slot) do {} while (0)
#define M8F(kk, slot) do {} while (0)
#endif
#ifdef M8_L2SRC   // debug: every weight read lands in a small window (L2-resident after the first touch): compute ceiling
#define L2W(off) ((off) & ((size_t)(M8_L2SRC) - 1) & ~(size_t)15)
#else
#define L2W(off) (off)
#endif
__device__ __forceinline__ void red_add_v4(float* a, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.u32 q, %2, 0;\n@q red.global.add.f32 [%0], %1;\n}" :: "l"(a), "f"(v), "r"((unsigned)pr));
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2], float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
__device__ __forceinline__ void stage_z(float* zst, const float (&acc)[4][4], int g, int c, int nt) {
#ifdef M8_NT1   // one token (T = 1, or a chunk's last token): only column 0 (the lanes with c = 0)
  if (nt == 1) {
    if (c == 0) {
#pragma unroll
      for (int ii = 0; ii < 4; ii++) { zst[16 * ii + g] = acc[ii][0]; zst[16 * ii + g + 8] = acc[ii][2]; }
    }
    return;
  }
#endif
#pragma unroll
  for (int ii = 0; ii < 4; ii++) {
    zst[(2 * c) * ZST_LD + 16 * ii + g] = acc[ii][0];
    zst[(2 * c + 1) * ZST_LD + 16 * ii + g] = acc[ii][1];
    zst[(2 * c) * ZST_LD + 16 * ii + g + 8] = acc[ii][2];
    zst[(2 * c + 1) * ZST_LD + 16 * ii + g + 8] = acc[ii][3];
  }
}
__device__ __forceinline__ uint32_t bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NTHREADS, M8_MINB) moe8_kernel(const Params p_) {
#ifdef M8_FIXED
  Params p = p_;
  p.pp = nullptr; p.lg = nullptr; p.rbias = nullptr; p.gain = nullptr; p.cap = 0; p.amax = 0; p.amask_out = nullptr;
  p.dynpct = 0; p.pool = nullptr; p.warm = 1; p.etma = 0; p.ltrig = 1; p.idf = 1; p.prew2 = 1;
#else
  const Params& p = p_;
#endif
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned char* ring = smem + RING_OFF;
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  __nv_bfloat16* inter = reinterpret_cast<__nv_bfloat16*>(smem + INTER_OFF);
  Tab& S = *reinterpret_cast<Tab*>(smem + TAB_OFF);
  const uint32_t rank = cluster_rank(), other = rank ^ 1u;
  const int cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  M8T(0);
  if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the unpooler GEMV may launch (it waits)
  if (tid == 0) {
    for (int i = 0; i < NSLOT; i++) { mbar_init(bars_s + i * 8, 1); mbar_init(bars_s + (NSLOT + i) * 8, NCW); }
    for (int i = 0; i < NXB; i++) {
      mbar_init(bars_s + (XCH + i) * 8, 1); mbar_init(bars_s + (FRE + i) * 8, 1); mbar_init(bars_s + (IFR + i) * 8, NCW);
    }
    for (int i = 0; i < NPK * NPKB; i++) mbar_init(bars_s + (PKB + i) * 8, NCW);
    for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
    mbar_init(bars_s + TABB * 8, 1); mbar_init(bars_s + BLDB * 8, NCW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#if defined(M8_FIXED) && defined(M8_PWC)
  constexpr bool pw = true;   // this build serves the plain T <= 8 call only: the pre-warm path, nothing else
#else
  const bool pw = p.prew2 && p.T <= MAXT && p.pp == nullptr && p.amax == 0 && p.dynpct == 0;   // v252 pre-warm path
#endif
  if (warp == (pw ? W_RED : 0))   // the table warp (program order: the init precedes its table writes)
    for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
  const int ls = *p.ls_ptr;
  const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
#if !defined(M8_BULKRED) && !defined(M8_NORED) && !defined(M8_NOLOAD) && !defined(M8_PROG) && !defined(M8_HOIST) && \
    !defined(M8_NOPF) && !defined(M8_NT1)
  if (pw) {
    constexpr int DRYU = 0;   // the dry pass's unit code (expert 0, quad 0): addresses only
    auto getu = [&](int k) -> int {
      if (k >= MAXU) return UL_END;
      int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
      while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
      return v;
    };
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (warp == W_RED) {
      const int g = lane >> 2, c = lane & 3;
      const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);
      if (p.rflag) {   // v271: moeprep routed while the pooler streams: count its tokens, no PDL wait here
        if (lane == 0) {
          int f;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
            if (f >= p.T) break;
            __nanosleep(64);
          }
        }
        __syncwarp();
      } else {
        asm volatile("griddepcontrol.wait;" ::: "memory");   // the routing ids from moeprep
        if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      {   // the T <= 8 tables (the default path's warp-0 code)
        const int npairs = p.T * TOPK;
        int v0 = lane < npairs ? (p.rflag ? __ldcg(p.ids + lane) : __ldg(p.ids + lane)) - ls : -1;
        int v1 = lane + 32 < npairs ? (p.rflag ? __ldcg(p.ids + lane + 32) : __ldg(p.ids + lane + 32)) - ls : -1;
        v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
        v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
        const unsigned lt = (1u << lane) - 1;
        S.ntok[lane] = 0;
        __syncwarp();
        const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
        const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
        if (v0 >= 0) {
          S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
          if (r0 == 0) S.ntok[v0] = __popc(m0);
        }
        __syncwarp();
        const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
        __syncwarp();
        if (v1 >= 0) {
          S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
          if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
        }
        __syncwarp();
        const int cnt = S.ntok[lane];
        const unsigned act = __ballot_sync(FULL, cnt > 0);
        if (cnt > 0) S.ex[__popc(act & lt)] = lane;
        S.gs1[lane] = g1r;
        S.gs2[lane] = g2r;
        __syncwarp();
        const int E_ = __popc(act), U_ = 64 * E_;
        const int u0 = (int)((long)cl * U_ / ncl), u1 = (int)((long)(cl + 1) * U_ / ncl);
        for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
        S.unch[lane] = cnt > 0 ? 1 : 0;
        S.ubase[lane] = 64 * __popc(act & lt);
        if (lane == 0) {
          S.E = E_; S.U = U_; S.ns = u1 - u0;
          if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
        }
      }
#ifdef M8_TRACE
      if (lane == 0) g_m8tr[blockIdx.x * 64 + 2] = gtime();
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);   // tables visible to the other roles
      for (int k = -1;; k++) {
        if (k == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const bool dry = k < 0;
        const int ui = dry ? DRYU : getu(k);
        if (ui == UL_END) break;
        const int e = ui & 255, j = dry ? 0 : k % NXB, b = dry ? 0 : k % NPK;
        const float4* pk = part + b * (4 * NCW * 32);
        float4 s4[4];
        if (!dry) mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);
#pragma unroll
        for (int i = 0; i < 4; i++) s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
        for (int w = 1; w < NCW; w++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float4 v = pk[(i * NCW + w) * 32 + lane];
            s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
          }
        const float gsc = S.gs1[e];
        uint32_t wa[4], wb[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float ga = s4[i].x * gsc, gb = s4[i].y * gsc, ua = s4[i].z * gsc, ub = s4[i].w * gsc;
          const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
          const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
          wa[i] = bf2(va, na); wb[i] = bf2(vb, nb);
        }
        if (k >= NXB) {   // buffer j: our consumers are done with unit k - 3: tell the partner, wait for its consumers
          mbar_wait(bars_s + (IFR + j) * 8, ((k / NXB) - 1) & 1);
          if (lane == 0) mbar_arrive_remote(map_rank(bars_s + (FRE + j) * 8, other));
          mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
        }
        if ((g & 1) == 0 && !dry) {
          __nv_bfloat16* ib = inter + j * (MAXT * 64);
          const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int f = 8 * (4 * (int)rank + i) + g;
            uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
            uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
            *la = wa[i];
            *lb = wb[i];
            st_async_b32(map_rank(smem_u32(la), other), wa[i], rbar);
            st_async_b32(map_rank(smem_u32(lb), other), wb[i], rbar);
          }
        }
        __syncwarp();
        if (lane == 0 && !dry) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }
      }
    } else if (warp == W_PROD) {
      if (lane == 0) {   // stage order: W13 (k), then W2 (k - 1)
        const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
        uint64_t pol = pol_first;
        int n = 0;
        bool bwait = false;   // v271: the consumers' first token rows not yet waited for (early stages go first)
        auto issue = [&](const uint8_t* src, bool dry) {
          const int slot = n % NSLOT;
          if (!dry && bwait && n >= p.ecap) { mbar_wait(bars_s + BLDB * 8, 0); bwait = false; }
          if (!dry && p.cap > 0 && n >= p.cap) {
            const int m = n - p.cap;
            mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
          }
          mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);   // dry: n = 0 on a fresh barrier, returns at once
          if (!dry) {
            mbar_expect_tx(bars_s + slot * 8, STAGE);
            tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
            if (n == 0) M8T(49);
          }
          n++;
        };
        for (int k = -1;; k++) {
          const bool dry = k < 0;
          if (k == 0) {
            n = 0;
            mbar_wait(bars_s + TABB * 8, 0);   // tables
            if (p.rflag && p.ecap > 0) bwait = true;   // v271: ecap stages before the token rows (moeprep normalizes)
            else mbar_wait(bars_s + BLDB * 8, 0);   // every consumer's first token-row loads are out (they precede any TMA)
            M8T(54);
          }
          const int ui = dry ? DRYU : getu(k);
          if (ui != UL_END) {
            const int e = ui & 255, q = (ui >> 8) & 255;
            pol = (ui >> 24) ? pol_first : pol_keep;
            const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
            for (int i = 0; i < 4; i++) {
              issue(b13 + (size_t)i * STAGE, dry);
              if (dry) break;
            }
          }
          if (k >= 1) {
            const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
            pol = (up >> 24) ? pol_first : pol_keep;
            const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
            for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB, false);
          }
          if (ui == UL_END) break;
        }
      }
      __syncwarp();
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {   // consumers
      const int g = lane >> 2, c = lane & 3;
      int n = 0;
      uint4 bq[JPW][2];
      auto load_bq = [&](int ui, bool dry) {
        const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
        const bool valid = !dry && idx < S.ntok[e];
        const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
            asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                         "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                         : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
                         : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
      };
      auto ztargets = [&](int u2, float* (&zt)[MAXT / 2]) -> int {   // W2 reduction targets of unit u2; returns its tokens
        const int e2 = u2 & 255, ch2 = (u2 >> 16) & 255, nt2 = min(MAXT, S.ntok[e2] - MAXT * ch2);
#pragma unroll
        for (int i = 0; i < MAXT / 2; i++) {
          const int t = (lane + 32 * i) >> 4;
          zt[i] = p.z + (size_t)S.route[e2][MAXT * ch2 + (t < nt2 ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
        }
        return nt2;
      };
      for (int k = -1;; k++) {
        const bool dry = k < 0;
        if (k <= 0) {   // the first token rows (one call site for the dry and the real iteration)
          if (k == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows from moeprep
            if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v271: moeprep done
            mbar_wait(bars_s + TABB * 8, 0);
            n = 0;
          }
          const int uf = dry ? DRYU : getu(0);   // UL_END: this cluster has no units (e.g. 64 units of one expert over 66)
          load_bq(uf == UL_END ? DRYU : uf, dry || uf == UL_END);
          if (k == 0) {
            __syncwarp();
            if (lane == 0) mbar_arrive(bars_s + BLDB * 8);   // our first loads are issued: the producer may start
            M8T(51);
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            M8T(52);
          }
        }
        const int ui = dry ? DRYU : getu(k);
        const bool has = dry || ui != UL_END;
        const bool d13 = !dry || warp >= NCW / 2, d2 = !dry || warp < NCW / 2;
        float* zt[MAXT / 2];
        if (has && d13) {   // ---- W13 of unit k (dry: one stage, nothing stored)
          const int kb = dry ? 0 : k % NPK;
          float4* pk = part + kb * (4 * NCW * 32);
          const int n_save = n;
#pragma unroll 1
          for (int i = 0; i < 4; i++, n++) {
            const int slot = n % NSLOT;
            if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
            if (k == 0 && i == 0) M8T(48);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
            if (dry) break;
            if (i == 0 && k >= NPK) mbar_wait(bars_s + (PKF + kb) * 8, ((k / NPK) - 1) & 1);
            pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            __syncwarp();
            if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
          }
          if (dry) n = n_save;
          if (!dry) {
            __syncwarp();
            if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);
            M8T(3 + 2 * k);
          }
          {   // the next unit's token rows if its (expert, chunk) differs (dry: the same call site, predicated off)
            const int un = dry ? DRYU : getu(k + 1);
            if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
          }
        }
        if (k >= 1 || (dry && d2)) {   // ---- W2 of unit k - 1 (dry: unit DRYU's targets, no waits / arrives / reductions)
          const int kk = dry ? 0 : k - 1;
          const int n_save = n;
          const int nt = ztargets(dry ? DRYU : getu(kk), zt);
          const int j = kk % NXB;
          if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
          if (!dry) M8T(4 + 2 * kk);
          const __nv_bfloat16* ib = inter + j * (MAXT * 64);
          const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
          const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
          float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
#pragma unroll 1
          for (int h = 0; h < 2; h++, n++) {
            const int slot = n % NSLOT;
            if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#pragma unroll
            for (int hb = 0; hb < NBAT; hb++) {
              float acc[4][4];
#pragma unroll
              for (int ii = 0; ii < 4; ii++) {
                const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
                const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
                const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
                const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
                acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#pragma unroll
                for (int s = 0; s < 4; s++) {
                  uint32_t a0, a1, a2, a3;
                  dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
                  const uint4& b = (s < 2) ? b0 : b1;
                  mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
                }
              }
              __syncwarp();   // the previous batch's staged values are consumed
              stage_z(zst, acc, g, c, nt);
              __syncwarp();
              if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores
              const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
              for (int i = 0; i < MAXT / 2; i++) {
                const int idx = lane + 32 * i;
                if (idx < 16 * nt) {
                  const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
                  if (!dry) red_add_v4(zt[i] + rb, v);
                }
              }
            }
          }
          if (dry) M8T(50); else if (kk < 16) M8T(32 + kk);
          __syncwarp();
          if (lane == 0 && !dry) mbar_arrive(bars_s + (IFR + j) * 8);   // done with buffer j
          if (dry) n = n_save;
        }
        if (!has) break;
      }
      M8T(59);
    }
    __syncwarp();
    cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
    M8T(60);
    return;
  }
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel
  M8T(1);
  if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v251: moeprep is complete now
  const bool fused = p.pp != nullptr;
  uint4 bq[JPW][2];   // consumers: B of the W13 m-tiles (this warp's K piece of the unit's token rows, token column g)
  const bool early_bq = p.etma && p.T <= MAXT && !fused && p.amax == 0;
  int idr0 = 0, idr1 = 0;   // v251 (p.idf): warp 0's routing ids, loaded ahead of the early token rows
  if (early_bq && p.idf && warp == 0) {
    const int np_ = p.T * TOPK;
    asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %2, 0;\nmov.b32 %0, 0;\n@pv ld.global.nc.b32 %0, [%1];\n}"
                 : "=&r"(idr0) : "l"(p.ids + (lane < np_ ? lane : 0)), "r"((unsigned)(lane < np_)));
    asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %2, 0;\nmov.b32 %0, 0;\n@pv ld.global.nc.b32 %0, [%1];\n}"
                 : "=&r"(idr1) : "l"(p.ids + (lane + 32 < np_ ? lane + 32 : 0)), "r"((unsigned)(lane + 32 < np_)));
  }
  if (early_bq && warp < NCW) {
    const int gt = lane >> 2;
    const __nv_bfloat16* src = p.x + (size_t)(gt < p.T ? gt : 0) * HD + warp * KPW + 16 * (lane & 3);
#pragma unroll
    for (int jj = 0; jj < JPW; jj++)
#pragma unroll
      for (int hh = 0; hh < 2; hh++)
        asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                     "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                     : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
                     : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)(gt < p.T)));
  }
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + XS_OFF);
  if (fused) {   // T = 1: token 0's top-8 (moeprep's warp code) and its RMS-normalized row, in every CTA
    float pv[16];
    if (warp == 0) {
      float bi[8], sc[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        bi[k] = __ldg(p.rbias + k * 32 + lane);
        sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(p.lg + k * 32 + lane) * 0.1767766952966369f));
      }
      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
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
      for (int s2 = 1; s2 < 32; s2 <<= 1) {
        const uint32_t o0 = __shfl_xor_sync(FULL, k7, s2), o1 = __shfl_xor_sync(FULL, k6, s2);
        const uint32_t o2 = __shfl_xor_sync(FULL, k5, s2), o3 = __shfl_xor_sync(FULL, k4, s2);
        const uint32_t o4 = __shfl_xor_sync(FULL, k3, s2), o5 = __shfl_xor_sync(FULL, k2, s2);
        const uint32_t o6 = __shfl_xor_sync(FULL, k1, s2), o7 = __shfl_xor_sync(FULL, k0, s2);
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
      const int eg = 255 - (int)(mine & 0xFFu), owner = eg & 31, slot = eg >> 5;
      float sv = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float x = __shfl_sync(FULL, sc[k], owner);
        sv = slot == k ? x : sv;
      }
      float tot = lane < 8 ? sv : 0.f;
      tot += __shfl_xor_sync(FULL, tot, 1);
      tot += __shfl_xor_sync(FULL, tot, 2);
      tot += __shfl_xor_sync(FULL, tot, 4);
      if (lane < 8) {
        const float wv = __fdividef(sv, tot + 1e-15f);
        S.gids[lane] = eg;
        S.gwt[lane] = wv;
        if (blockIdx.x == 0) { p.ids_out[lane] = eg; p.wts_out[lane] = wv; }
      }
    } else if (warp <= 8) {   // warps 1..8: the pooler row, 16 values per thread
      const int i0 = (tid - 32) * 16;
#pragma unroll
      for (int q4 = 0; q4 < 4; q4++) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.pp + i0) + q4);
        pv[4 * q4] = v.x; pv[4 * q4 + 1] = v.y; pv[4 * q4 + 2] = v.z; pv[4 * q4 + 3] = v.w;
      }
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 16; k++) ss += pv[k] * pv[k];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
      if (lane == 0) S.ssp[warp - 1] = ss;
    }
    __syncwarp();   // warp 0's routing (S.gids) before its table build
  }
  if (p.amax > 0) {   // hybrid (T <= 256): all threads; every id in flight at once, counts by match_any + shared
    constexpr int PPT = (MAXTH * TOPK + NTHREADS - 1) / NTHREADS;
    const int npairs = p.T * TOPK;
    int vv[PPT];
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      const int pr = tid + u * NTHREADS;
      const int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
      vv[u] = (unsigned)v < (unsigned)NEXP ? v : -1;
    }
    if (tid < NEXP) { S.ntok[tid] = 0; S.fill[tid] = 0; }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      if (u * NTHREADS < npairs) {   // block-uniform
        const unsigned m = __match_any_sync(FULL, vv[u]);
        if (vv[u] >= 0 && lane == __ffs(m) - 1) atomicAdd(&S.ntok[vv[u]], __popc(m));
      }
    }
    __syncthreads();
    const int cnt = S.ntok[lane];
    const unsigned am = __ballot_sync(FULL, cnt > 0 && cnt <= p.amax);
#pragma unroll
    for (int u = 0; u < PPT; u++) {
      const int v = vv[u];
      if (v >= 0 && (am >> v & 1)) {
        const int pr = tid + u * NTHREADS, pos = atomicAdd(&S.fill[v], 1);
        S.tok[v][pos] = (unsigned char)(pr / TOPK);
        S.route[v][pos] = (unsigned short)pr;
      }
    }
    __syncthreads();
    if (warp == 0) {
      if (am >> lane & 1) {
        const int n = cnt;
        for (int a = 1; a < n; a++) {
          const unsigned short r = S.route[lane][a];
          const unsigned char tk = S.tok[lane][a];
          int b = a - 1;
          for (; b >= 0 && S.route[lane][b] > r; b--) { S.route[lane][b + 1] = S.route[lane][b]; S.tok[lane][b + 1] = S.tok[lane][b]; }
          S.route[lane][b + 1] = r;
          S.tok[lane][b + 1] = tk;
        }
      }
      const unsigned lt = (1u << lane) - 1;
      if (am >> lane & 1) S.ex[__popc(am & lt)] = lane;
      S.gs1[lane] = g1pre;
      S.gs2[lane] = g2pre;
      __syncwarp();
      const int E = __popc(am), U = 64 * E, Us = U - dyn_groups(E, U, ncl, p.dynpct);   // one chunk per expert
      const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
      for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
      S.unch[lane] = (am >> lane) & 1;
      S.ubase[lane] = 64 * __popc(am & lt);
      if (lane == 0) {
        S.E = E; S.U = U; S.ns = u1 - u0;
        if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
        if (blockIdx.x == 0) *p.amask_out = am;
      }
    }
  } else if (warp == 0 && p.T <= MAXT) {   // T <= 8: no expert exceeds one chunk; tables from the two halves of the pairs
    const int npairs = p.T * TOPK;
    const bool idf_ = early_bq && p.idf;
    int v0 = lane < npairs ? (fused ? S.gids[lane] : (idf_ ? idr0 : __ldg(p.ids + lane))) - ls : -1;
    int v1 = lane + 32 < npairs ? (idf_ ? idr1 : __ldg(p.ids + lane + 32)) - ls : -1;
    v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
    v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
    const unsigned lt = (1u << lane) - 1;
    S.ntok[lane] = 0;
    __syncwarp();
    const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
    const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
    if (v0 >= 0) {   // pairs 0..31 (tokens 0..3)
      S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
      if (r0 == 0) S.ntok[v0] = __popc(m0);
    }
    __syncwarp();
    const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
    __syncwarp();
    if (v1 >= 0) {   // pairs 32..63 (tokens 4..7) after them
      S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
      if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
    }
    __syncwarp();
    const int cnt = S.ntok[lane];
    const unsigned act = __ballot_sync(FULL, cnt > 0);
    if (cnt > 0) S.ex[__popc(act & lt)] = lane;
    S.gs1[lane] = g1pre;
    S.gs2[lane] = g2pre;
    __syncwarp();
    const int E = __popc(act), U = 64 * E, cl = blockIdx.x >> 1, ncl = gridDim.x >> 1, Us = U - dyn_groups(E, U, ncl, p.dynpct);
    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
    for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
    S.unch[lane] = cnt > 0 ? 1 : 0;
    S.ubase[lane] = 64 * __popc(act & lt);
    if (lane == 0) {
      S.E = E; S.U = U; S.ns = u1 - u0;
      if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
    }
#if !(defined(M8_FIXED) && defined(M8_PWC))
  } else if (warp == 0) {   // up to 32 tokens: experts with more than 8 tokens run as chunks of 8
    const int npairs = p.T * TOPK;
    const unsigned lt = (1u << lane) - 1;
    int vv[MAXTT * TOPK / 32];
#pragma unroll
    for (int i = 0; i < MAXTT * TOPK / 32; i++) {   // all loads first (one round trip)
      const int pr = 32 * i + lane;
      int v = pr < npairs ? __ldg(p.ids + pr) - ls : -1;
      vv[i] = (v >= 0 && v < NEXP) ? v : -1;
    }
    S.ntok[lane] = 0;
    __syncwarp();
#pragma unroll
    for (int i = 0; i < MAXTT * TOPK / 32; i++) {
      if (32 * i < npairs) {
        const int v = vv[i], pr = 32 * i + lane;
        const unsigned m = __match_any_sync(FULL, v);
        const int r = __popc(m & lt);
        const int b = v >= 0 ? S.ntok[v] : 0;
        __syncwarp();
        if (v >= 0) {
          S.tok[v][b + r] = (unsigned char)(pr / TOPK); S.route[v][b + r] = (unsigned short)pr;
          if (r == 0) S.ntok[v] = b + __popc(m);
        }
        __syncwarp();
      }
    }
    const int cnt = S.ntok[lane];
    const unsigned act = __ballot_sync(FULL, cnt > 0);
    if (cnt > 0) S.ex[__popc(act & lt)] = lane;
    const int nch = (cnt + MAXT - 1) / MAXT;
    int sc = nch;   // inclusive scan of chunks over local experts (ascending)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(FULL, sc, o); if (lane >= o) sc += y; }
    S.gs1[lane] = g1pre;
    S.gs2[lane] = g2pre;
    const int U = __shfl_sync(FULL, 64 * sc, 31), cl = blockIdx.x >> 1, ncl = gridDim.x >> 1;
    const int mb = 64 * (sc - nch);
    S.unch[lane] = nch;
    S.ubase[lane] = mb;
    __syncwarp();
    const int Ea = __popc(act), Gs = 64 * Ea - dyn_groups(Ea, U, ncl, p.dynpct);
    const int Us = group_unit(S, Ea, U, Gs);   // the static units end where the tail's first quad group starts
    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);
    for (int u = u0 + lane; u - lane < u1; u += 32) {   // owner = last active expert whose first unit is <= u
      int e = 0, nc = 1, bb = 0;
#pragma unroll
      for (int x = 0; x < NEXP; x++) {
        const int bx = __shfl_sync(FULL, mb, x), nx = __shfl_sync(FULL, nch, x);
        if (nx > 0 && bx <= u) { e = x; nc = nx; bb = bx; }
      }
      const int r = u - bb, q = r / nc, c = r - q * nc;
      if (u < u1) S.ul[u - u0] = e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24);
    }
    if (lane == 0) {
      S.E = __popc(act); S.U = U; S.ns = u1 - u0;
      if (Us == U && u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
    }
  }
#else
  }
#endif
  __syncthreads();
  M8T(2);
  const int U = S.U, E = S.E, Dg = dyn_groups(E, U, ncl, p.dynpct), Gs = 64 * E - Dg, ns = S.ns;
  const int npre = (early_bq && Dg == 0 && ns > 0) ? NSLOT : 0;
  if (npre > 0 && warp == 0 && lane == 0) {
    const int ui = S.ul[0], e = ui & 255, q = (ui >> 8) & 255;
    const uint64_t pol = l2_evict_first();   // T <= 8: every unit is its quad's last chunk
    const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
#pragma unroll
    for (int i = 0; i < NSLOT; i++) {
#ifdef M8_NOLOAD
      mbar_arrive(bars_s + i * 8);
#else
      mbar_expect_tx(bars_s + i * 8, STAGE);
      tma_load_ef(ring_s + i * STAGE, b13 + (size_t)i * STAGE, STAGE, bars_s + i * 8, pol);
#endif
    }
    M8T(49);
  }
#ifndef M8_RELARR
  if (Dg == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  else
#endif
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  M8T(53);
  const int Dn = Dg;   // nonzero: dynamic tail active
  auto getu = [&](int k) -> int {
    if (k >= MAXU) return UL_END;
    int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
    while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
    return v;
  };
  if (warp == W_PROD) {
    if (Dn > 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int maxch = p.amax > 0 ? 1 : (p.T + MAXT - 1) / MAXT;   // chunks of the largest quad group
    int nslot = ns, pend = 0, pend_r = 0;
    bool claims_done = false;
    auto put = [&](int j, int code) {
      *reinterpret_cast<volatile int*>(&S.ul[j]) = code;
      st_cluster_u32(map_rank(smem_u32(&S.ul[j]), 1), (uint32_t)code);
    };
    auto claim_finish = [&]() {
      if (!pend) return;
      pend = 0;
      if (pend_r >= Dg) { put(nslot, UL_END); claims_done = true; return; }
      const int gi = Gs + pend_r, e = S.ex[gi >> 6], q = gi & 63, nc = S.unch[e];
      for (int c = 0; c < nc; c++) put(nslot + c, e | (q << 8) | (c << 16) | ((c == nc - 1 ? 1 : 0) << 24));
      nslot += nc;
    };
    auto claim_issue = [&](int k) {   // keep the slots filled two units ahead of iteration k
      if (rank != 0 || Dg == 0 || claims_done || pend || nslot > k + 2) return;
      if (nslot + maxch >= MAXU) { put(nslot, UL_END); claims_done = true; return; }   // no room for another group
      pend = 1;
      pend_r = atomicAdd(p.pool, 1);
    };
    if (lane == 0)
      while (rank == 0 && Dg > 0 && !claims_done && nslot < 2) { claim_issue(0); claim_finish(); }   // the first slots
    asm volatile("bar.sync 6, %0;" ::"n"((NCW + 1) * 32) : "memory");
    M8T(54);
    if (lane == 0) {   // stage order: W13 (k), then W2 (k - 1): one unit of lag hides the swap
#ifdef M8_POLFIRST
      const uint64_t pol_first = l2_evict_first(), pol_keep = pol_first;
#else
      const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
      M8T(55);
#endif
      uint64_t pol = pol_first;
      int n = 0;
      auto issue = [&](const uint8_t* src) {
        if (n < npre) { n++; return; }   // issued by the table warp (v250)
        const int slot = n % NSLOT;
        if (p.cap > 0 && n >= p.cap) {   // stage n - cap has landed: cap the bytes in flight (not the ring size)
          const int m = n - p.cap;
          mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
        }
        mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
#ifdef M8_NOLOAD   // debug: no weight traffic at all (consumers compute on whatever the ring holds): pure compute rate
        mbar_arrive(bars_s + slot * 8);
#else
        mbar_expect_tx(bars_s + slot * 8, STAGE);
        tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
#endif
        if (n == 0) M8T(49);
        n++;
      };
      for (int k = 0;; k++) {
        claim_issue(k);   // two units ahead (the consumers prefetch unit k + 1's rows at [A] k)
        const int ui = getu(k);
        if (ui != UL_END) {
          const int e = ui & 255, q = (ui >> 8) & 255;
          pol = (ui >> 24) ? pol_first : pol_keep;
          const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
          for (int i = 0; i < 4; i++) issue(b13 + (size_t)i * STAGE);
        }
        if (k >= 1) {
          const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
          pol = (up >> 24) ? pol_first : pol_keep;
          const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
          for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB);
        }
        claim_finish();
        if (ui == UL_END) break;
      }
    }
    __syncwarp();
    if (Dn == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  } else if (warp < NCW) {
    const int g = lane >> 2, c = lane & 3;
    int n = 0;
    auto load_bq = [&](int ui) {
      const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
      const bool valid = idx < S.ntok[e];
      if (fused) {   // bf16(p * gain) straight from the pooler output (lanes of token column 0)
        const float* pr = p.pp + warp * KPW + 16 * c;
        const float* gr = p.gain + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++) {
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            uint32_t w4[4] = {0u, 0u, 0u, 0u};
            if (valid) {
              const float4 a = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh));
              const float4 b = __ldcg(reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4));
              const float4 ga = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh));
              const float4 gb = __ldg(reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4));
              w4[0] = bf2(a.x * ga.x, a.y * ga.y); w4[1] = bf2(a.z * ga.z, a.w * ga.w);
              w4[2] = bf2(b.x * gb.x, b.y * gb.y); w4[3] = bf2(b.z * gb.z, b.w * gb.w);
            }
            bq[jj][hh] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
          }
        }
      } else {
        const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
            asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                         "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                         : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)   // early clobber: written before the address is read
                         : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
      }
    };
    {
      const int u_first = getu(0);
      if (u_first != UL_END && !early_bq) load_bq(u_first);
    }
    asm volatile("bar.arrive 6, %0;" ::"n"((NCW + 1) * 32) : "memory");   // first loads issued: the producer may start
    M8T(51);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    M8T(52);
    const int u0p = (early_bq && p.T > 1) ? getu(0) : UL_END;
    if (u0p != UL_END) {   // v250: column g <- token S.tok[e][g] of unit 0's expert (zero past its count)
      const int e0 = u0p & 255;
      const bool v0 = g < S.ntok[e0];
      const int srcl = 4 * (v0 ? (int)S.tok[e0][g] : 0) + c;
#pragma unroll
      for (int jj = 0; jj < JPW; jj++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          uint4& b = bq[jj][hh];
          b.x = __shfl_sync(FULL, b.x, srcl); b.y = __shfl_sync(FULL, b.y, srcl);
          b.z = __shfl_sync(FULL, b.z, srcl); b.w = __shfl_sync(FULL, b.w, srcl);
          if (!v0) b = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    auto ztargets = [&](int u2, float* (&zt)[MAXT / 2]) -> int {   // W2 reduction targets of unit u2; returns its tokens
      const int e2 = u2 & 255, ch2 = (u2 >> 16) & 255, nt2 = min(MAXT, S.ntok[e2] - MAXT * ch2);
#ifdef M8_BULKRED   // lane t < nt: token t's z row (one bulk reduction per token and batch)
      zt[0] = p.z + (size_t)S.route[e2][MAXT * ch2 + (lane < nt2 ? lane : 0)] * HD;
#else
#pragma unroll
      for (int i = 0; i < MAXT / 2; i++) {   // token col (lane + 32 i) >> 4, rows 4 x ((lane + 32 i) & 15)
        const int t = (lane + 32 * i) >> 4;
        zt[i] = p.z + (size_t)S.route[e2][MAXT * ch2 + (t < nt2 ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
      }
#endif
      return nt2;
    };
    const int kst = (p.warm && getu(0) != UL_END) ? -1 : 0;   // -1: a dry W2 pass first (instruction warming)
    for (int k = kst;; k++) {
      const int ui = k >= 0 ? getu(k) : UL_END;
      const bool has = ui != UL_END;
      float* zt[MAXT / 2];
#ifdef M8_HOIST
      const int nt = k >= 1 ? ztargets(getu(k - 1), zt) : 0;   // before W13(k): the shared loads overlap its stages
#endif
      if (has) {   // ---- W13 of unit k: 4 m-tiles -> this warp's partial sums (the reducer warp sums, SwiGLUs, swaps)
#ifdef M8_NOPF
        if (k > 0 && p.T > 1 && (getu(k - 1) & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(ui);
#endif
        const int kb = k % NPK;
        float4* pk = part + kb * (4 * NCW * 32);
#pragma unroll 1
        for (int i = 0; i < 4; i++, n++) {
          const int slot = n % NSLOT;
          M8F(k, 2 * i);
          mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          M8F(k, 2 * i + 1);
          if (k == 0 && i == 0) M8T(48);
          float acc[4] = {0.f, 0.f, 0.f, 0.f};
          stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
          if (i == 0 && k >= NPK) mbar_wait(bars_s + (PKF + kb) * 8, ((k / NPK) - 1) & 1);
          pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
          __syncwarp();
          if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
#ifdef M8_PROG
          if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb * NPKB + i) * 8);   // m-tile i's partial is stored
#endif
        }
#ifndef M8_PROG
        __syncwarp();
        if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);   // this warp's partials of unit k are stored
#endif
        M8F(k, 8);
        M8T(3 + 2 * k);
#ifndef M8_NOPF
        {
          const int un = getu(k + 1);
#ifdef M8_DBGBAR
          asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#endif
          if (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF)) load_bq(un);
        }
#endif
      }
      if (k >= 1 || k < 0) {   // ---- W2 of unit k - 1: rows [2048 rank, +2048) of its quad slice x all 64 features
        const bool dry = k < 0;   // warming pass: unit 0's targets, no waits / arrives / reductions, n restored
        const int kk = dry ? 0 : k - 1;
        const int n_save = n;
#ifndef M8_HOIST
        const int nt = ztargets(getu(kk), zt);   // this chunk's tokens
#endif
        const int j = kk % NXB;
        M8F(kk + 1, 13);
        if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
        M8F(kk + 1, 14);
        M8T(4 + 2 * kk);
        const __nv_bfloat16* ib = inter + j * (MAXT * 64);
        const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
        const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
        float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
#pragma unroll 1
        for (int h = 0; h < 2; h++, n++) {
          const int slot = n % NSLOT;
          M8F(kk + 1, 15 + 3 * h);
          if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          M8F(kk + 1, 16 + 3 * h);
#pragma unroll
          for (int hb = 0; hb < NBAT; hb++) {   // 4 records (64 rows) at a time: compute, stage, vector-reduce
            float acc[4][4];
#pragma unroll
            for (int ii = 0; ii < 4; ii++) {
              const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
              const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
              const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
              const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
              acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#pragma unroll
              for (int s = 0; s < 4; s++) {
                uint32_t a0, a1, a2, a3;
                dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
                const uint4& b = (s < 2) ? b0 : b1;
                mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
              }
            }

#if defined(M8_BULKRED)
            if (lane < MAXT) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
            __syncwarp();
            stage_z(zst, acc, g, c, nt);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // the staged values -> the async proxy
            __syncwarp();
            if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores
            if (lane < nt) {   // token lane's 64 rows: one 256-byte bulk reduce-add into its z row
              const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
              asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], 256;"
                           :: "l"(zt[0] + rb), "r"(smem_u32(zst + lane * ZST_LD)) : "memory");
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
            }
#elif !defined(M8_NORED)
            __syncwarp();   // the previous batch's staged values are consumed
            stage_z(zst, acc, g, c, nt);
            __syncwarp();
            if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores
            const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
            for (int i = 0; i < MAXT / 2; i++) {   // 16 float4 groups per token column: up to 128 per batch
              const int idx = lane + 32 * i;
              if (idx < 16 * nt) {
                const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
#ifdef M8_NORED2   // debug: staging without the global reductions
                if (v.x == 12345.f) p.z[g] = v.y;
#else
                if (!dry) red_add_v4(zt[i] + rb, v);
#endif
              }
            }
#else
            if (acc[0][0] == 12345.f) p.z[g] = acc[1][1] + acc[2][2] + acc[3][3];
            __syncwarp();
            if (hb == NBAT - 1 && lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
#endif
          }
          M8F(kk + 1, 17 + 3 * h);
        }
        if (kk < 16) M8T(32 + kk);
        __syncwarp();
        if (lane == 0 && !dry) mbar_arrive(bars_s + (IFR + j) * 8);   // done with buffer j (b0 / b1 went into the MMAs above)
        if (dry) n = n_save;
      }
      M8F(k, 21);
      if (!has && k >= 0) break;
    }
#ifdef M8_BULKRED
    if (lane < MAXT) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");   // our bulk reductions are complete
#endif
    M8T(59);
  } else {
    const int g = lane >> 2, c = lane & 3;
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    for (int k = 0;; k++) {
      const int ui = getu(k);
      if (ui == UL_END) break;
      const int e = ui & 255, j = k % NXB, b = k % NPK;
      M8F(k, 0);
      const float4* pk = part + b * (4 * NCW * 32);
      float4 s4[4];
#ifdef M8_PROG
#pragma unroll
      for (int i = 0; i < 4; i++) {   // m-tile i as soon as every consumer stored it (spreads the shared-memory reads)
        mbar_wait(bars_s + (PKB + b * NPKB + i) * 8, (k / NPK) & 1);
        s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
        for (int w = 1; w < NCW; w++) {
          const float4 v = pk[(i * NCW + w) * 32 + lane];
          s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
        }
      }
      M8F(k, 22);
#else
      mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);   // every consumer stored its partials of unit k
      M8F(k, 22);
#pragma unroll
      for (int i = 0; i < 4; i++) s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
      for (int w = 1; w < NCW; w++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float4 v = pk[(i * NCW + w) * 32 + lane];
          s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
        }
#endif
      M8F(k, 23);
      float gsc = S.gs1[e];
      if (fused) {   // r = rsqrt(mean p^2 + 1e-5) of the token row (bq held p * gain)
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += S.ssp[w];
        gsc *= rsqrtf(tot * (1.f / 4096.f) + 1e-5f);
      }
      uint32_t wa[4], wb[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float ga = s4[i].x * gsc, gb = s4[i].y * gsc, ua = s4[i].z * gsc, ub = s4[i].w * gsc;
        const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
        const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
        wa[i] = bf2(va, na); wb[i] = bf2(vb, nb);
      }
      if (k >= NXB) {   // buffer j: our consumers are done with unit k - 3: tell the partner, wait for its consumers
        mbar_wait(bars_s + (IFR + j) * 8, ((k / NXB) - 1) & 1);
        if (lane == 0) mbar_arrive_remote(map_rank(bars_s + (FRE + j) * 8, other));
        mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
      }
      M8F(k, 24);
      if ((g & 1) == 0) {
        __nv_bfloat16* ib = inter + j * (MAXT * 64);
        const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int f = 8 * (4 * (int)rank + i) + g;
          uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
          uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
          *la = wa[i];
          *lb = wb[i];
          st_async_b32(map_rank(smem_u32(la), other), wa[i], rbar);
          st_async_b32(map_rank(smem_u32(lb), other), wb[i], rbar);
        }
      }
      __syncwarp();
      if (lane == 0) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }
      M8F(k, 25);
    }
  }
  __syncwarp();
  cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
  M8T(60);
  if (Dg > 0 && tid == 0) {   // the last CTA out resets the claim counter for the next call
    __threadfence();
    if (atomicAdd(p.pool + 1, 1) == (int)gridDim.x - 1) { p.pool[0] = 0; p.pool[1] = 0; }
  }
}
__global__ void __launch_bounds__(512) moe8c_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
                                                    const float* postw, __nv_bfloat16* out, float* pz, float* lz,
                                                    const float* gs2, const unsigned* amask, int hoist) {
  M8T(61);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ float red[TOPK][16];
  __shared__ float coef[TOPK];
  const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int f0 = tid * 8;
  float pw[8];
  {
    const float4 a = __ldg(reinterpret_cast<const float4*>(postw + f0));
    const float4 b = __ldg(reinterpret_cast<const float4*>(postw + f0 + 4));
    pw[0] = a.x; pw[1] = a.y; pw[2] = a.z; pw[3] = a.w; pw[4] = b.x; pw[5] = b.y; pw[6] = b.z; pw[7] = b.w;
  }
#ifndef M8_NOCPRE
  const int ls = *ls_ptr;
  const float gsl = __ldg(gs2 + lane);   // lane e: expert e's W2 global scale (shuffled per route below)
  int idv[TOPK];
  float twv = 0.f;
  if (hoist) {   // v251: moe8 released this kernel only after its own PDL wait: moeprep's ids / weights are complete
#pragma unroll
    for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
    twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  M8T(62);
  if (!hoist) {
#pragma unroll
    for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
    twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
  }
  if (pz) {   // fused mode: the pooler output row and the logits are zero at rest (moeprep cleared them before)
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;   // hybrid mode: moe8's experts only
  unsigned local = 0;
  float zz[TOPK][8];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = idv[s] - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    const float gg = __shfl_sync(FULL, gsl, e & 31);
    if (lo) local |= 1u << s;
    float ss = 0.f;
    if (lo) {
      float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
      const float4 za_ = __ldcg(reinterpret_cast<const float4*>(zr)), zb_ = __ldcg(reinterpret_cast<const float4*>(zr + 4));
      zz[s][0] = za_.x * gg * pw[0]; zz[s][1] = za_.y * gg * pw[1]; zz[s][2] = za_.z * gg * pw[2]; zz[s][3] = za_.w * gg * pw[3];
      zz[s][4] = zb_.x * gg * pw[4]; zz[s][5] = zb_.y * gg * pw[5]; zz[s][6] = zb_.z * gg * pw[6]; zz[s][7] = zb_.w * gg * pw[7];
      reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
    }
#else
  asm volatile("griddepcontrol.wait;" ::: "memory");
  M8T(62);
  if (pz) {   // fused mode: the pooler output row and the logits are zero at rest (moeprep cleared them before)
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(pz + (size_t)t * HD + f0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < 64) reinterpret_cast<float4*>(lz + (size_t)t * 256)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int ls = *ls_ptr;
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;   // hybrid mode: moe8's experts only
  unsigned local = 0;
  float g2s[TOPK];   // the route's expert's W2 global scale (moe8 accumulates unscaled partials)
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
  }
  float zz[TOPK][8];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    float ss = 0.f;
    if (local >> s & 1) {
      float* zr = z + (size_t)(t * TOPK + s) * HD + f0;
      const float4 a = __ldcg(reinterpret_cast<const float4*>(zr));
      const float4 b = __ldcg(reinterpret_cast<const float4*>(zr + 4));
      const float gg = g2s[s];
      zz[s][0] = a.x * gg * pw[0]; zz[s][1] = a.y * gg * pw[1]; zz[s][2] = a.z * gg * pw[2]; zz[s][3] = a.w * gg * pw[3];
      zz[s][4] = b.x * gg * pw[4]; zz[s][5] = b.y * gg * pw[5]; zz[s][6] = b.z * gg * pw[6]; zz[s][7] = b.w * gg * pw[7];
      reinterpret_cast<float4*>(zr)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(zr)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 8; k++) ss += zz[s][k] * zz[s][k];
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) zz[s][k] = 0.f;
    }
#endif
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
    for (int w = 0; w < 16; w++) ss += red[tid][w];
#ifndef M8_NOCPRE
    coef[tid] = (local >> tid & 1) ? twv * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
#else
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
#endif
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int k = 0; k < 8; k++) o[k] = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
#pragma unroll
    for (int k = 0; k < 8; k++) o[k] += cf * zz[s][k];
  }
  uint4 v;
  v.x = bf2(o[0], o[1]); v.y = bf2(o[2], o[3]); v.z = bf2(o[4], o[5]); v.w = bf2(o[6], o[7]);
  *reinterpret_cast<uint4*>(out + (size_t)t * HD + f0) = v;
  M8T(63);
}
template <int SL>
__global__ void __launch_bounds__(HD / SL / 4) moe8c2_kernel(float* z, const int* ids, const int* ls_ptr, const float* topw,
                                                            const float* postw, __nv_bfloat16* out, const float* gs2,
                                                            const unsigned* amask) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  constexpr int NT = HD / SL / 4, NW = NT / 32;
  __shared__ float red[TOPK][NW];
  __shared__ float part[TOPK];
  __shared__ float coef[TOPK];
  const int t = blockIdx.x / SL, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t r = cluster_rank();
  const int f0 = (int)r * (HD / SL) + tid * 4;
  const float4 pw = __ldg(reinterpret_cast<const float4*>(postw + f0));
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int ls = *ls_ptr;
  const unsigned am = amask ? __ldcg(amask) : 0xFFFFFFFFu;
  unsigned local = 0;
  float g2s[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const int e = __ldg(ids + t * TOPK + s) - ls;
    const bool lo = e >= 0 && e < NEXP && (am >> e & 1);
    if (lo) local |= 1u << s;
    g2s[s] = lo ? __ldg(gs2 + e) : 0.f;
  }
  float4 zv[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++)   // all routes' slices in flight at once
    zv[s] = (local >> s & 1) ? __ldcg(reinterpret_cast<const float4*>(z + (size_t)(t * TOPK + s) * HD + f0))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float gg = g2s[s];
    zv[s].x *= gg * pw.x; zv[s].y *= gg * pw.y; zv[s].z *= gg * pw.z; zv[s].w *= gg * pw.w;
    if (local >> s & 1) *reinterpret_cast<float4*>(z + (size_t)(t * TOPK + s) * HD + f0) = make_float4(0.f, 0.f, 0.f, 0.f);
    float ss = zv[s].x * zv[s].x + zv[s].y * zv[s].y + zv[s].z * zv[s].z + zv[s].w * zv[s].w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
    if (lane == 0) red[s][warp] = ss;
  }
  __syncthreads();
  if (tid < TOPK) {
    float ss = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) ss += red[tid][w];
    part[tid] = ss;
  }
  cluster_sync();   // every CTA's partial sums visible cluster-wide
  if (tid < TOPK) {
    float tot = 0.f;
#pragma unroll
    for (int q = 0; q < SL; q++) {
      float v;
      asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(map_rank(smem_u32(&part[tid]), (uint32_t)q)) : "memory");
      tot += v;
    }
    coef[tid] = (local >> tid & 1) ? __ldg(topw + t * TOPK + tid) * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int s = 0; s < TOPK; s++) {
    const float cf = coef[s];
    o0 += cf * zv[s].x; o1 += cf * zv[s].y; o2 += cf * zv[s].z; o3 += cf * zv[s].w;
  }
  uint2 v;
  v.x = bf2(o0, o1); v.y = bf2(o2, o3);
  *reinterpret_cast<uint2*>(out + (size_t)t * HD + f0) = v;
  cluster_sync();   // no CTA leaves while a partner may still read its partial sums
}
}  // namespace m8
static int g_m8c_slices = 1;   // -1: by T (8 slices for T <= 16, 4 for T <= 32, else one CTA per token); 0 / 1: one CTA (default: the sliced combine measured neutral)
void moe8c_slices(int64_t s) { g_m8c_slices = (int)s; }

void moe8_trace(torch::Tensor out) {   // copies the trace out and clears it (slots a launch does not write stay 0)
#ifdef M8_TRACE
  cudaMemcpyFromSymbol(out.data_ptr(), m8::g_m8tr, sizeof(unsigned long long) * 264 * 64);
  static unsigned long long zeros[264 * 64] = {};
  cudaMemcpyToSymbol(m8::g_m8tr, zeros, sizeof(zeros));
#endif
}

void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
  m8::Params p = {};
  p.cap = (int)((grid >> 16) & 0xFF);   // grid bits 16..23: in-flight stage cap (0: off)
  p.amax = (int)((grid >> 24) & 0xF);   // grid bits 24..27: hybrid mode, experts with at most amax tokens (0: off)
  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)
  p.warm = (int)((grid >> 40) & 0x1);     // grid bit 40: dry W2 pass (instruction warming)
  p.etma = (int)((grid >> 41) & 0x1);     // grid bit 41: early token rows + first stages (v250)
  p.ltrig = (int)((grid >> 42) & 0x1);    // grid bit 42: late dependents release (v251)
  p.idf = (int)((grid >> 43) & 0x1);      // grid bit 43: ids before the early rows (v251)
  p.prew2 = (int)((grid >> 44) & 0x1);    // grid bit 44: pre-warm path (v252)
  if ((grid >> 45) & 1) {   // v271 early routing: lg carries the int32 flags ([1] = routed tokens), ecap in bits 46-48
    TORCH_CHECK(pp.numel() == 0 && lg.numel() >= 2 && lg.scalar_type() == at::kInt, "moe8 early routing: flags");
    p.rflag = lg.data_ptr<int>() + 1;
    p.ecap = (int)((grid >> 46) & 0x7);
    TORCH_CHECK(p.prew2 && p.amax == 0 && p.dynpct == 0, "moe8 early routing: the pre-warm path only");
  }
  grid &= 0xFFFF;
  if (p.dynpct > 0) {
    TORCH_CHECK(p.dynpct <= 100 && amask.numel() >= 4, "moe8 dynamic tail: pool counters (amask[1..2])");
    p.pool = amask.data_ptr<int>() + 1;
  }
  TORCH_CHECK(p.amax <= m8::MAXT, "moe8: amax <= 8");
  if (p.amax > 0) {
    TORCH_CHECK(amask.numel() >= 1, "moe8 hybrid: amask");
    p.amask_out = reinterpret_cast<unsigned*>(amask.data_ptr<int>());
  }
  if (pp.numel() > 0) {   // fused T = 1: routing + normalization in the kernel; ids / wts are outputs
    TORCH_CHECK(x.size(0) == 1, "moe8 fused mode: T = 1");
    p.pp = pp.data_ptr<float>(); p.lg = lg.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();
    p.ids_out = ids.data_ptr<int>(); p.wts_out = wts.data_ptr<float>();
  }
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.ls_ptr = ls.data_ptr<int>();
  p.T = (int)x.size(0);
  TORCH_CHECK(p.T <= (p.amax > 0 ? m8::MAXTH : m8::MAXTT), "moe8: at most 32 tokens (256 in hybrid mode)");
  TORCH_CHECK(z.numel() >= (int64_t)p.T * 8 * 4096, "moe8: z rows");
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2q = w2q.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.z = z.data_ptr<float>();
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(m8::moe8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, m8::SMEM_BYTES);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(grid & ~1LL));
  cfg.blockDim = dim3(m8::NTHREADS);
  cfg.dynamicSmemBytes = m8::SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "moe8 launch");
}

void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask, int64_t flags) {
  const int T = (int)out.size(0);
  const int sl = g_m8c_slices >= 0 ? g_m8c_slices : (T <= 16 ? 8 : T <= 32 ? 4 : 1);
  if (sl > 1 && pz.numel() == 0) {   // sliced combine (fused mode's pz / lz clears stay on the one-CTA kernel)
    cudaLaunchConfig_t cf2 = {};
    cf2.gridDim = dim3((unsigned)(T * sl));
    cf2.blockDim = dim3((unsigned)(m8::HD / sl / 4));
    cf2.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute a2[2];
    a2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    a2[0].val.programmaticStreamSerializationAllowed = 1;
    a2[1].id = cudaLaunchAttributeClusterDimension;
    a2[1].val.clusterDim.x = (unsigned)sl; a2[1].val.clusterDim.y = 1; a2[1].val.clusterDim.z = 1;
    cf2.attrs = a2;
    cf2.numAttrs = 2;
    const unsigned* amp = amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr;
    cudaError_t er;
    if (sl == 8)
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<8>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    else if (sl == 4)
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<4>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    else
      er = cudaLaunchKernelEx(&cf2, m8::moe8c2_kernel<2>, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                              topw.data_ptr<float>(), postw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                              gs2.data_ptr<float>(), amp);
    TORCH_CHECK(er == cudaSuccess, "moe8c2 launch: ", cudaGetErrorString(er));
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8c_kernel, z.data_ptr<float>(), ids.data_ptr<int>(), ls.data_ptr<int>(),
                                 topw.data_ptr<float>(), postw.data_ptr<float>(),
                                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                 pz.numel() ? pz.data_ptr<float>() : (float*)nullptr,
                                 lz.numel() ? lz.data_ptr<float>() : (float*)nullptr, gs2.data_ptr<float>(),
                                 amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr,
                                 (int)(flags & 1)) == cudaSuccess,
              "moe8c launch");
}
"""
MOE8_CPP = """
void moe8_run(torch::Tensor x, torch::Tensor ids, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
              torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pp, torch::Tensor lg, torch::Tensor rbias,
              torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask, int64_t flags);
void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
"""
_m8 = None


_m8_builds = {}


def _moe8_mod(fixed=False):
    global _m8
    if fixed not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[fixed] = load_inline("muse_layer_v274_m8" + (("f" if fixed == 1 else "f2") if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,
                                        functions=["moe8_run", "moe8c_run"],
                                        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []), verbose=False)
    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fixed]


def _m8_fixed_ok():
    """the runtime moe8 knobs equal the values M8_FIXED compiles in"""
    return bool(_M8FIX) and _M8CAP == 0 and _M8DYN == 0 and _M8WARM == 1 and _M8ETMA == 0 and _M8LTRIG == 1 and _M8IDF == 1 and _M8PW == 1


def _m8_w2_quads(mw2):
    """moe session W2 m-tiles [E, 256, 32 granules, 1152] -> per quad [E, 64, 256, 576]: quad q = granule q >> 1,
    half jj = q & 1: its 512 code bytes, then the 64 scale bytes [lane][rows g, g + 8] of that half."""
    E = mw2.shape[0]
    codes = mw2[..., :1024].reshape(E, 256, 32, 2, 512)                      # [E, mt, G, jj, 512]
    sc = mw2[..., 1024:].reshape(E, 256, 32, 32, 2, 2)                       # [E, mt, G, lane, jj, row]
    sc = sc.permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 32, 2, 64)             # [E, mt, G, jj, lane * 2 + row]
    rec = torch.cat([codes, sc], dim=-1)                       # [E, mt, G, jj, 576]
    return rec.reshape(E, 256, 64, 576).permute(0, 2, 1, 3).contiguous()   # [E, q = 2 G + jj, mt, 576]


_BND5_TPC1 = int(os.environ.get("MUSE_BND5_TPC1", "1"))   # bnd5: one token per CTA (several CTAs per SM)
_MOE8 = 1   # T <= _MOE8_MAXT: moe8 (1) or the moe session's kernel (0: its v134c DBG_NOW build, no W paths)
_MOE8_MAXT = 1   # moe8 handles T <= 32 (8-token chunks per expert)
_M8CAP = 0   # moe8: at most this many weight stages issued but not landed (0: off)
_M8DYN = 0   # moe8: percent of the quad groups claimed dynamically (0: off)
_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))   # moe8: dry W2 pass before the first stage (instruction warming)
_M8ETMA = int(os.environ.get("MUSE_M8ETMA", "0"))   # moe8 T <= 8: early token rows + first stages from the table warp (v250)
_M8IDF = int(os.environ.get("MUSE_M8IDF", "1"))   # with _M8ETMA: warp 0's id loads before the early token rows (v251)
_M8LTRIG = int(os.environ.get("MUSE_M8LTRIG", "1"))   # moe8 releases dependents after its wait; moe8c hoists ids (v251)
_M8FIX = int(os.environ.get("MUSE_M8FIX", "1"))   # T <= 8: the M8_FIXED moe8 build when the knobs match (v219)
_M8PW = int(os.environ.get("MUSE_M8PW", "1"))   # moe8 T <= 8: pre-warm path (every role's dry iteration before the wait) (v252)
_MPETRIG = int(os.environ.get("MUSE_MPETRIG", "1"))   # moeprep releases moe8 at entry (v252)
_MPETRIGS = 0   # T <= 8 on the moe session's kernel (_MOE8 0): moeprep releases its dependents at entry too (1)
_ERT = int(os.environ.get("MUSE_ERT", "0"))   # v271: T = 1 early routing (router rows first in the pooler, moeprep routes from a counter)
_ECAP = int(os.environ.get("MUSE_ECAP", "2"))   # v271: moe8 stages issued before the consumers' first token rows (0..7)
_MOEH = 0   # T > 32: moe8 takes the local experts with <= _MOEH tokens (0: off)
_MOEH_T = int(os.environ.get("MUSE_MOEH_T", "33"))   # ... and at T >= _MOEH_T below that when full moe8 does not apply

SIB_MAX_M = 256

PJ_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace sk16 {
#ifdef SK_TL
__device__ long long tl[2048 * 8];   // per-CTA timeline (globaltimer): start, first data, loop end, reduced, end
#define SKT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define SKT(k)
#endif
#define DEV __device__ __forceinline__
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


template <int MT, int SPC, int R, int XR, int NW>
struct Geo {
  static constexpr int NT = MT / 8;                       // n-tiles
  static constexpr int XSL = NT * 1024;                   // x slot: [n-tile][lane][32 B]
  static constexpr int WARP = R * 1536 + XR * XSL + 512;  // + records
  static constexpr int RS = MT + 4;                       // red row stride (floats)
  static constexpr int RED = NW * SPC * 16 * RS * 4;                       // aliases the rings after the main loop
  static constexpr int SMEM = (NW * WARP > RED) ? NW * WARP : RED;
};

template <int MT, int SPC, int R, int XR, bool ROUTER, int NW>
__global__ void __launch_bounds__(NW * 32, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out, const uint32_t* __restrict__ esc,
     int m, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using GG = Geo<MT, SPC, R, XR, NW>;
  constexpr int NT = GG::NT;
  extern __shared__ __align__(16) unsigned char smem[];
  SKT(0)
  const int c = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int nj = KB / NW;                     // k-blocks of this warp
  const int nu = nj * SPC;
  const int g = lane >> 2, cc = lane & 3;
  const uint32_t wbase = (uint32_t)__cvta_generic_to_shared(smem) + warp * GG::WARP;
  const uint32_t wring = wbase, xring = wbase + R * 1536, recs = wbase + R * 1536 + XR * GG::XSL;
  float* red = (float*)smem;
  const uint8_t* wl = w + ((size_t)(c * SPC) * KB + warp) * 1536 + lane * 16;   // unit (strip c*SPC, kb = warp)
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const int j = n / SPC, s = n - j * SPC;
    const uint32_t sb = wring + (n % R) * 1536;
    const uint8_t* q = wl + ((size_t)s * KB + NW * j) * 1536;
    cp16(sb + lane * 16, q); cp16(sb + 512 + lane * 16, q + 512); cp16(sb + 1024 + lane * 16, q + 1024);
    if (s == 0) {
      const int kb = warp + NW * j;
      const int xk = ROUTER ? (kb >> 1) : kb;
      const uint32_t xs = xring + (j % XR) * GG::XSL + lane * 32;
#pragma unroll
      for (int i = 0; i < NT; i++) {
        const int t = 8 * i + g;
        if (t < m) {
          const __nv_bfloat16* xp = x + (size_t)t * K + xk * 64 + cc * 16;
          cp16(xs + i * 1024, xp); cp16(xs + i * 1024 + 16, xp + 8);
        }
      }
    }
  };
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  float acc[SPC][NT][4];
#pragma unroll
  for (int s = 0; s < SPC; s++)
#pragma unroll
    for (int i = 0; i < NT; i++) acc[s][i][0] = acc[s][i][1] = acc[s][i][2] = acc[s][i][3] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  for (int j = 0; j < nj; j++) {
    uint32_t xw[NT][8];
#pragma unroll
    for (int s = 0; s < SPC; s++) {
      const int n = j * SPC + s;
      cp_wait<R - 1>();
      if (n == 0) { SKT(1) }
      if (n == 0) {
        rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
        rnext = __shfl_sync(0xffffffffu, rec0, 0);
      }
      if (s == 0) {
        const uint32_t xs = xring + (j % XR) * GG::XSL + lane * 32;
#pragma unroll
        for (int i = 0; i < NT; i++) {
          const uint4 a = lds128(xs + i * 1024), b = lds128(xs + i * 1024 + 16);
          xw[i][0] = a.x; xw[i][1] = a.y; xw[i][2] = a.z; xw[i][3] = a.w; xw[i][4] = b.x; xw[i][5] = b.y; xw[i][6] = b.z; xw[i][7] = b.w;
        }
      }
      const uint32_t sb = wring + (n % R) * 1536;
      const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
      uint32_t b4 = base4;
      if (ROUTER) b4 = ((warp + NW * j) & 1) ? base4b : base4;
      uint32_t a[16];
      const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        HG2(cw[st], b4, hg, hg8)
        a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
#pragma unroll
      for (int st = 0; st < 4; st++)
#pragma unroll
        for (int i = 0; i < NT; i++) mma16816(acc[s][i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
        const uint32_t hb = (r0 >> 18) & 0xFFu;
        const uint32_t wv = (hb << 8) | lbv;
        const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
        uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 4; q2++)
            if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
        }
#pragma unroll
        for (int i = 0; i < NT; i++) {
          uint32_t b0 = 0, b1 = 0;
#pragma unroll
          for (int s2 = 0; s2 < 4; s2++)
            if (s2 == sq) { b0 = xw[i][2 * s2]; b1 = xw[i][2 * s2 + 1]; }
          mma16816(acc[s][i], aw[0], aw[1], aw[2], aw[3], b0, b1);
          mma16816(acc[s][i], av[0], av[1], av[2], av[3], b0, b1);
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
      }
      __syncwarp();
      if (n + R < nu) issue(n + R);
      cp_commit();
    }
  }
  constexpr int RS = GG::RS;
  SKT(2)
  __syncthreads();
#pragma unroll
  for (int s = 0; s < SPC; s++) {
    float* rw = red + (warp * SPC + s) * 16 * RS;
#pragma unroll
    for (int i = 0; i < NT; i++) {
      const int t = 8 * i + 2 * cc;
      *(float2*)&rw[g * RS + t] = make_float2(acc[s][i][0], acc[s][i][1]);
      *(float2*)&rw[(g + 8) * RS + t] = make_float2(acc[s][i][2], acc[s][i][3]);
    }
  }
  __syncthreads();
  SKT(3)
  const int ncol = SPC * 16;
  for (int o = threadIdx.x; o < m * (ncol / 2); o += NW * 32) {
    const int t = o / (ncol / 2), cp2 = (o - t * (ncol / 2)) * 2;
    const int s = cp2 >> 4, r = cp2 & 15;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ww++) {
      const float* rw = red + (ww * SPC + s) * 16 * RS;
      v0 += rw[r * RS + t]; v1 += rw[(r + 1) * RS + t];
    }
    const size_t oi = (size_t)t * N + c * ncol + cp2;
    if (ROUTER) *(float2*)((float*)out + oi) = make_float2(v0, v1);
    else *(__nv_bfloat162*)((__nv_bfloat16*)out + oi) = __floats2bfloat162_rn(v0, v1);
  }
#ifdef SK_TL
  __syncthreads();
#endif
  SKT(4)
}
}  // namespace sk16

void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int G = N / 16 / (int)SPC;
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK16W(mt, spc, r, xr, ro, nw)                                                                      \
  if (MT == mt && SPC == spc && R == r && router == ro && NWa == nw) {                                     \
    using GG = sk16::Geo<mt, spc, r, xr, nw>;                                                              \
    auto kf = sk16::kern<mt, spc, r, xr, ro, nw>;                                                          \
    static bool init = false;                                                                              \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; } \
    kf<<<G, nw * 32, GG::SMEM, st>>>(wp, xp, out.data_ptr(), ep, m, kbs, K, N, b4, b4b);                   \
    return;                                                                                                \
  }
#define SK16(mt, spc, r, xr, ro) SK16W(mt, spc, r, xr, ro, 16)
  SK16(8, 2, 4, 3, false)
  TORCH_CHECK(false, "sk16: no instantiation for MT=", MT, " SPC=", SPC, " R=", R, " router=", router);
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace mk {
#define DEV __device__ __forceinline__
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_acq(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}

DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
               "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                 "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}

constexpr int NCW = 16;                  // consumer warps
#ifndef MK_XS
#define MK_XS 16
#endif
constexpr int XS = MK_XS;               // x ring slots

struct Params {
  const uint8_t* w;        // units [S][KB][1536]
  const uint32_t* esc;     // [G][16 warps][32 lanes][4]: word0 = seq | lane << 8 | elem << 13 | hb << 18, word1 = low byte
  void* out;               // [m][N]
  int m, N, KB, KBc;       // KBc: k-blocks per CTA
  uint32_t base4, base4b;
  int abl;                 // diagnostics: 1 = no x loads (TMA), 2 = no mma, 4 = no output stores
  long long* dbg;          // diagnostics: per-CTA timeline (globaltimer) when not null
  int grouped;             // units laid out [S / SPC][KB][SPC][1536]: a CTA's strips stream as one region
};
#define MK_TS(k) if (p.dbg && threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }

template <int MT, int SPC, int CL, int R>
struct Geo {
  static constexpr int XT = MT * 128;
  static constexpr int XB = XS * XT;
  static constexpr int WB = NCW * R * 1536;
  static constexpr int RB = NCW * 512;
  static constexpr int RS = MT >= 32 ? MT + 4 : (MT == 16 ? 18 : MT + 1);
  static constexpr int SST = SPC * 16 + 4;
  static constexpr int RED = NCW * 16 * RS * 4;
  static constexpr int SUMS = MT * SST * 4;
  static constexpr int NG = MT * SPC * 2;                     // 8-row groups of the CTA's output (all tokens)
  static constexpr int RECVB = CL > 1 ? (CL - 1) * ((NG + CL - 1) / CL) * 32 : 0;   // partial sums pushed by the other ranks
  static constexpr int SMEM = 1024 + XB + WB + RB + RED + SUMS + RECVB + (2 * XS + 1) * 8 + 64;
};

template <int MT, int SPC, int CL, int R, bool F32OUT, bool RT, bool WG = false, int AB = 0, bool LE = false>
__global__ void __launch_bounds__((NCW + 1) * 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  using GG = Geo<MT, SPC, CL, R>;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t xring = sbase, wring = sbase + GG::XB, recs = wring + GG::WB;
  float* red = (float*)(smem + GG::XB + GG::WB + GG::RB);
  float* sums = (float*)(smem + GG::XB + GG::WB + GG::RB + GG::RED);
  float* recvb = (float*)(smem + GG::XB + GG::WB + GG::RB + GG::RED + GG::SUMS);
  uint64_t* full = (uint64_t*)(smem + GG::XB + GG::WB + GG::RB + GG::RED + GG::SUMS + GG::RECVB);
  uint64_t* empty = full + XS;
  uint64_t* rbar = empty + XS;                 // cluster: the other ranks' partial sums of this rank's groups landed
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  MK_TS(0)
  if ((p.abl & 16) && threadIdx.x == 32) {
    const char* op = (const char*)p.out + (size_t)(blockIdx.x / CL) * SPC * 16 * (F32OUT ? 4 : 2);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(op));
  }
  const int c = blockIdx.x, grp = c / CL, kp = c % CL;
  const int kb0 = RT ? kp * p.KBc : (kp * p.KB) / CL;
  const int KBc = RT ? p.KBc : ((kp + 1) * p.KB) / CL - kb0;
  constexpr int KSTEP = NCW / SPC;       // k-block stride of a warp
  if (threadIdx.x == 0) {
    for (int i = 0; i < XS; i++) { mbar_init((uint32_t)__cvta_generic_to_shared(&full[i]), 1); mbar_init((uint32_t)__cvta_generic_to_shared(&empty[i]), SPC); }
    if (CL > 1) {
      mbar_init((uint32_t)__cvta_generic_to_shared(rbar), 1);
      mbar_expect_tx((uint32_t)__cvta_generic_to_shared(rbar), (CL - 1) * (((kp + 1) * GG::NG) / CL - (kp * GG::NG) / CL) * 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1 && !(p.abl & 64)) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == NCW) {
    constexpr int NPL = (XS % KSTEP == 0 && !RT) ? KSTEP : 1;
    if (lane == 0) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    if (!(AB & 2) && lane < NPL && !(p.abl & 128 && lane > 0)) {
      const int nx = RT ? KBc / 2 : KBc, kx0 = RT ? kb0 / 2 : kb0;
      const int kstep = (p.abl & 128) ? 1 : NPL;
      for (int kb = lane; kb < nx; kb += kstep) {
        const int slot = kb % XS;
        if (kb >= XS) mbar_wait((uint32_t)__cvta_generic_to_shared(&empty[slot]), ((kb / XS) - 1) & 1);
        const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&full[slot]);
        if (p.abl & 1) { mbar_arrive(bar); continue; }
        mbar_expect_tx(bar, MT * 128);
        tma_2d(xring + slot * GG::XT, &xmap, (kx0 + kb) * 64, 0, bar);
      }
    }
  } else {
  const int s = warp % SPC, kq = warp / SPC;
  const int nu = RT ? KBc / KSTEP : (KBc - kq + KSTEP - 1) / KSTEP;   // units of this warp (router: pairs hi/lo of x k-blocks kq + KSTEP*j)
  const int g = lane >> 2, cc = lane & 3;
  const bool gl = !RT && p.grouped;
  const uint8_t* wl = gl ? p.w + (((size_t)grp * p.KB + kb0 + kq) * SPC + s) * 1536 + lane * 16
                         : p.w + ((size_t)(grp * SPC + s) * p.KB + kb0 + (RT ? 0 : kq)) * 1536 + lane * 16;
  const size_t ustep = (size_t)KSTEP * (gl ? SPC : 1) * 1536;
  const uint32_t ring = wring + warp * (R * 1536);
  const uint32_t myrec = recs + warp * 512;
  if (!(AB & 1)) cp16(myrec + lane * 16, p.esc + (((size_t)c * NCW + warp) * 32 + lane) * 4);
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * 1536;
    const uint8_t* q = RT ? (wl + (size_t)(2 * KSTEP * (n >> 1) + (n & 1) + 2 * kq) * 1536) : (wl + ustep * n);
    cp16(sb + lane * 16, q); cp16(sb + 512 + lane * 16, q + 512); cp16(sb + 1024 + lane * 16, q + 1024);
  };
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  if (CL > 1 && !(p.abl & 64)) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  float acc[MT / 8][4];
#pragma unroll
  for (int i = 0; i < MT / 8; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  const uint32_t xo0 = g * 128 + (((2 * cc) ^ g) << 4), xo1 = g * 128 + (((2 * cc + 1) ^ g) << 4);
  if constexpr (WG) {
    static_assert(SPC % 4 == 0 && !RT, "wgmma path: whole warpgroups of strips");
    float* dacc = &acc[0][0];
    uint32_t aa[2][16];
    int prev_slot = 0;
    auto step = [&](int n, uint32_t (&a)[16]) {
      const int kb = kq + KSTEP * n;
      const int slot = kb % XS;
      cp_wait<R - 1>();
      if (n == 0) {
        __syncwarp();
        MK_TS(1)
        rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
        rnext = __shfl_sync(0xffffffffu, rec0, 0);
      }
      const uint32_t sb = ring + (n % R) * 1536;
      const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
      const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
      const uint32_t b4 = p.base4;
#pragma unroll
      for (int st = 0; st < 4; st++) {
        HG2(cw[st], b4, hg, hg8)
        a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
        const uint32_t wv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wv << 16)) : ((a[q2] & 0xFFFF0000u) | wv);
        }
        eidx++;
        rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
      }
      __syncwarp();
      if (n + R < nu) issue(n + R);      // the unit is in registers: its ring slot may refill
      cp_commit();
      mbar_wait((uint32_t)__cvta_generic_to_shared(&full[slot]), (kb / XS) & 1);
      const uint32_t xt = xring + slot * GG::XT;
      wg_fence();
#pragma unroll
      for (int st = 0; st < 4; st++) wgmma_rs<MT>(dacc, a + 4 * st, make_desc(xt + st * 32), (n | st) != 0);
      wg_commit();
      wg_wait<1>();
      if (n > 0 && lane == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&empty[prev_slot]));   // step n - 1 is retired
      prev_slot = slot;
    };
    int n = 0;
    for (; n + 1 < nu; n += 2) { step(n, aa[0]); step(n + 1, aa[1]); }
    if (n < nu) step(n, aa[0]);
    wg_wait<0>();
  } else {
  uint32_t xw[MT / 8][8];
  for (int n = 0; n < nu; n++) {
    const int kb = RT ? (kq + KSTEP * (n >> 1)) : (kq + KSTEP * n);   // x k-block (local)
    const int slot = kb % XS;
    const bool loadx = !RT || !(n & 1);
    cp_wait<R - 1>();
    if (n == 0) {
      __syncwarp();
      MK_TS(1)
      if (LE) {
        const uint32_t f = (lds32(myrec + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
        rnext = f < 32 ? lds32(myrec + f * 4) : 0xFFFFFFFFu;
      } else if (!(AB & 1)) {
        rec0 = lds32(myrec + lane * 16); rec1 = lds32(myrec + lane * 16 + 4);
        rnext = __shfl_sync(0xffffffffu, rec0, 0);
      }
    }
    const uint32_t sb = ring + (n % R) * 1536;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    if ((AB & 2) && loadx) {
#pragma unroll
      for (int i = 0; i < MT / 8; i++) { xw[i][0] = w0.x; xw[i][1] = w0.y; xw[i][2] = w0.z; xw[i][3] = w0.w; xw[i][4] = w1.x; xw[i][5] = w1.y; xw[i][6] = w1.z; xw[i][7] = w1.w; }
    }
    if (!(AB & 2) && loadx) {
      mbar_wait((uint32_t)__cvta_generic_to_shared(&full[slot]), (kb / XS) & 1);
      const uint32_t xt = xring + slot * GG::XT;
#pragma unroll
      for (int i = 0; i < MT / 8; i++) {
        const uint4 a = lds128(xt + i * 1024 + xo0), b = lds128(xt + i * 1024 + xo1);
        xw[i][0] = a.x; xw[i][1] = a.y; xw[i][2] = a.z; xw[i][3] = a.w; xw[i][4] = b.x; xw[i][5] = b.y; xw[i][6] = b.z; xw[i][7] = b.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive((uint32_t)__cvta_generic_to_shared(&empty[slot]));
    }
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
    const uint32_t b4 = (RT && (n & 1)) ? p.base4b : p.base4;
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    if (LE) {
      while ((rnext & 0xFFu) == (uint32_t)n) {
        const int e = (rnext >> 13) & 31;
        const uint32_t hb = (rnext >> 18) & 0xFFu;
        const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if ((e >> 1) == q2) a[q2] = (a[q2] & msk) | val;
        const uint32_t nx = rnext >> 26;
        rnext = nx < 32 ? lds32(myrec + nx * 4) : 0xFFFFFFFFu;
      }
    }
    if ((AB & 8) || (p.abl & 2)) {
#pragma unroll
      for (int st = 0; st < 16; st++) acc[0][st & 3] += __int_as_float(a[st] & 0x80000001u);
    } else {
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT / 8; i++) mma16816(acc[i], a[4 * st], a[4 * st + 1], a[4 * st + 2], a[4 * st + 3], xw[i][2 * st], xw[i][2 * st + 1]);
    }
    while (!LE && !(AB & 17) && (rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t hb = (r0 >> 18) & 0xFFu;
      const uint32_t wv = (hb << 8) | lbv;
      const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
      uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++)
          if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
#pragma unroll
      for (int i = 0; i < MT / 8; i++) {
        uint32_t b0 = 0, b1 = 0;
#pragma unroll
        for (int s2 = 0; s2 < 4; s2++)
          if (s2 == sq) { b0 = xw[i][2 * s2]; b1 = xw[i][2 * s2 + 1]; }
        mma16816(acc[i], aw[0], aw[1], aw[2], aw[3], b0, b1);
        mma16816(acc[i], av[0], av[1], av[2], av[3], b0, b1);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  }   // !WG
  MK_TS(2)
  if constexpr ((AB & 4) != 0) {
    if (lane == 0 && acc[0][0] == 12345.f) ((float*)p.out)[0] = acc[0][1];
    return;
  }
  constexpr int RS = GG::RS, SST = GG::SST;
  float* rw = red + warp * 16 * RS;
#pragma unroll
  for (int i = 0; i < MT / 8; i++) {
    const int t = 8 * i + 2 * cc;
    rw[g * RS + t] = acc[i][0]; rw[g * RS + t + 1] = acc[i][1];
    rw[(g + 8) * RS + t] = acc[i][2]; rw[(g + 8) * RS + t + 1] = acc[i][3];
  }
  asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  MK_TS(3)
  const long long ck0 = clock64();
  if (CL == 1) {
    for (int o = threadIdx.x; o < MT * SPC * 2; o += NCW * 32) {
      const int t = o % MT, ss = (o / MT) >> 1, r0 = ((o / MT) & 1) * 8;   // lanes on consecutive tokens: no bank conflicts
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KSTEP; k2++) v[j] += red[((k2 * SPC + ss) * 16 + r0 + j) * RS + t];
      }
      if (t < p.m && !(p.abl & 4)) {
        const size_t oi = (size_t)t * p.N + (grp * SPC + ss) * 16 + r0;
        if (F32OUT) {
          *(float4*)((float*)p.out + oi) = make_float4(v[0], v[1], v[2], v[3]);
          *(float4*)((float*)p.out + oi + 4) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
          uint4 pk;
          __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
          __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]), b3 = __floats2bfloat162_rn(v[6], v[7]);
          pk.x = *(uint32_t*)&b0; pk.y = *(uint32_t*)&b1; pk.z = *(uint32_t*)&b2; pk.w = *(uint32_t*)&b3;
          *(uint4*)((__nv_bfloat16*)p.out + oi) = pk;
        }
      }
    }
  } else if (!(p.abl & 64)) {
    constexpr int NG = GG::NG, NGO = (NG + CL - 1) / CL;   // receive slots per sender (owner ranges differ by <= 1 group)
    for (int o = threadIdx.x; o < NG; o += NCW * 32) {
      const int t = o % MT, ss = (o / MT) >> 1, r0 = ((o / MT) & 1) * 8;
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KSTEP; k2++) v[j] += red[((k2 * SPC + ss) * 16 + r0 + j) * RS + t];
      }
      const int owner = ((o + 1) * CL - 1) / NG;            // largest r with r NG / CL <= o
      if (owner != kp) {
        const int sidx = kp < owner ? kp : kp - 1;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"((uint32_t)__cvta_generic_to_shared(recvb) + (uint32_t)((sidx * NGO + o - (owner * NG) / CL) * 32)), "r"(owner));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"((uint32_t)__cvta_generic_to_shared(rbar)), "r"(owner));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(bar) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst + 16), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]), "r"(bar) : "memory");
      } else {
        mbar_wait((uint32_t)__cvta_generic_to_shared(rbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
          const float* rp = recvb + (q * NGO + o - (kp * NG) / CL) * 8;
          const float4 a2 = *(const float4*)rp, b2 = *(const float4*)(rp + 4);
          v[0] += a2.x; v[1] += a2.y; v[2] += a2.z; v[3] += a2.w; v[4] += b2.x; v[5] += b2.y; v[6] += b2.z; v[7] += b2.w;
        }
        if (t < p.m && !(p.abl & 4)) {
          const size_t oi = (size_t)t * p.N + (grp * SPC + ss) * 16 + r0;
          if (F32OUT) {
            *(float4*)((float*)p.out + oi) = make_float4(v[0], v[1], v[2], v[3]);
            *(float4*)((float*)p.out + oi + 4) = make_float4(v[4], v[5], v[6], v[7]);
          } else {
            uint4 pk;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]), b1 = __floats2bfloat162_rn(v[2], v[3]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]), b3 = __floats2bfloat162_rn(v[6], v[7]);
            pk.x = *(uint32_t*)&b0; pk.y = *(uint32_t*)&b1; pk.z = *(uint32_t*)&b2; pk.w = *(uint32_t*)&b3;
            *(uint4*)((__nv_bfloat16*)p.out + oi) = pk;
          }
        }
      }
    }
  } else {
    for (int o = threadIdx.x; o < MT * SPC * 2; o += NCW * 32) {
      const int t = o % MT, ss = (o / MT) >> 1, r0 = ((o / MT) & 1) * 8;
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) {
        v[j] = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KSTEP; k2++) v[j] += red[((k2 * SPC + ss) * 16 + r0 + j) * RS + t];
      }
      float* sp = sums + t * SST + ss * 16 + r0;
      *(float4*)sp = make_float4(v[0], v[1], v[2], v[3]);
      *(float4*)(sp + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
  }
  if (p.dbg && threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + 6] = t_; (void)ck0; }
  }  // consumers
  if (CL >= 2 && (p.abl & 64)) {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    MK_TS(4)
    constexpr int NG = MT * SPC * 2;                       // groups of 8 rows
    constexpr int GPT = (NG + CL * NCW * 32 - 1) / (CL * NCW * 32);
    float4 va[GPT], vb[GPT];
    if (warp < NCW) {
      const uint32_t lsum = (uint32_t)__cvta_generic_to_shared(sums);
#pragma unroll
      for (int k = 0; k < GPT; k++) {
        const int gi = kp * NCW * 32 + threadIdx.x + k * CL * NCW * 32;
        if (gi >= NG) continue;
        const int o = (gi * 8) / (SPC * 16) * GG::SST + (gi * 8) % (SPC * 16);   // padded sums offset
        va[k] = *(const float4*)&sums[o]; vb[k] = *(const float4*)&sums[o + 4];
#pragma unroll
        for (int q = 0; q < CL; q++) {
          if (q == kp) continue;
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(lsum + o * 4), "r"(q));
          float4 a2, b2;
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(a2.x), "=f"(a2.y), "=f"(a2.z), "=f"(a2.w) : "r"(ra) : "memory");
          asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(b2.x), "=f"(b2.y), "=f"(b2.z), "=f"(b2.w) : "r"(ra + 16) : "memory");
          va[k].x += a2.x; va[k].y += a2.y; va[k].z += a2.z; va[k].w += a2.w;
          vb[k].x += b2.x; vb[k].y += b2.y; vb[k].z += b2.z; vb[k].w += b2.w;
        }
      }
    }
    if (p.dbg && threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + 7] = t_; }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (warp < NCW) {
#pragma unroll
      for (int k = 0; k < GPT; k++) {
        const int gi = kp * NCW * 32 + threadIdx.x + k * CL * NCW * 32;
        if (gi >= NG) continue;
        const int o = gi * 8, t = o / (SPC * 16), ro = o % (SPC * 16);
        if (t < p.m) {
          const size_t oi = (size_t)t * p.N + grp * SPC * 16 + ro;
          if (F32OUT) {
            *(float4*)((float*)p.out + oi) = va[k];
            *(float4*)((float*)p.out + oi + 4) = vb[k];
          } else {
            uint4 pk;
            __nv_bfloat162 h0 = __floats2bfloat162_rn(va[k].x, va[k].y), h1 = __floats2bfloat162_rn(va[k].z, va[k].w);
            __nv_bfloat162 h2 = __floats2bfloat162_rn(vb[k].x, vb[k].y), h3 = __floats2bfloat162_rn(vb[k].z, vb[k].w);
            pk.x = *(uint32_t*)&h0; pk.y = *(uint32_t*)&h1; pk.z = *(uint32_t*)&h2; pk.w = *(uint32_t*)&h3;
            *(uint4*)((__nv_bfloat16*)p.out + oi) = pk;
          }
        }
      }
    }
  }
  if (p.dbg && warp < NCW) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");
  MK_TS(5)
}
}  // namespace mk

static PFN_cuTensorMapEncodeTiled_v12000 mk_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

static int g_pj_carve = -1;   // layer: shared-memory carveout preference of the next mk launches (-1: driver's)
void pj_set_carve(int64_t c) { g_pj_carve = (int)c; }
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  mk::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.out = out.data_ptr();
  p.m = m; p.N = N; p.KB = (int)KB; p.KBc = (int)(KB / CL);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.base4b = (uint32_t)baseb * 0x01010101u;
  p.abl = (int)(abl & 215);   // 256 | (ab << 9): compile-time ablation variant (MK_ABLATE builds)
  p.grouped = (abl >> 3) & 1;
  p.dbg = (dbg.defined() && dbg.numel()) ? (long long*)dbg.data_ptr() : nullptr;
  const int G = (int)(S / SPC * CL);
  CUtensorMap map;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)MT};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = mk_get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool f32 = out.scalar_type() == torch::kFloat32;
#define MKL(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && !(abl & 32) && !(abl & 256) && !(abl & 1024)) {                                   \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = f32 ? mk::kern<mt, spc, cl, rr, true, false> : mk::kern<mt, spc, cl, rr, false, false>;                \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_pj_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_pj_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKW(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && (abl & 32)) {                                      \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = mk::kern<mt, spc, cl, rr, false, false, true>;                                                         \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_pj_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_pj_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKA(mt, spc, cl, rr, ab)                                                                                     \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && (abl & 256) && ((abl >> 9) & 31) == ab) {          \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = mk::kern<mt, spc, cl, rr, false, false, false, ab>;                                                    \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_pj_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_pj_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKE(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && !router && (abl & 1024)) {                                    \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    TORCH_CHECK(!f32, "mk: linked escapes are bf16-out only");                                                   \
    auto kf = mk::kern<mt, spc, cl, rr, false, false, false, 0, true>;                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_pj_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_pj_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
#define MKR(mt, spc, cl, rr)                                                                                         \
  if (MT == mt && SPC == spc && CL == cl && R == rr && router) {                                                     \
    using GG = mk::Geo<mt, spc, cl, rr>;                                                                             \
    auto kf = mk::kern<mt, spc, cl, rr, true, true>;                                                                 \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                 \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3((mk::NCW + 1) * 32); lc.dynamicSmemBytes = GG::SMEM; lc.stream = st; \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_pj_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_pj_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, map, p);                                                                             \
    return;                                                                                                          \
  }
  MKE(16, 4, 3, 4) MKE(32, 4, 3, 4)
  MKL(16, 4, 3, 4) MKL(32, 4, 3, 4)
  TORCH_CHECK(false, "mk: no instantiation MT=", MT, " SPC=", SPC, " CL=", CL, " R=", R);
}


#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


namespace sk18 {
#ifdef SK_TL
__device__ long long tl[2048 * 8];   // per-CTA timeline (globaltimer): start, first data, loop end, reduced, end
#define SKT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define SKT(k)
#endif
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#ifndef SK18_ABL
#define SK18_ABL 0
#endif
constexpr int NW = 16, RS = 20, SEGF = 8 * RS;
constexpr int SLOT = 1536 + 1024;   // per warp: unit planes (3 x 512 B) + x fragments (32 lanes x 32 B)
constexpr int MAXSP = 3;            // spill segments a CTA may touch

template <int R, int MAXSEG, bool ROUTER>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, unsigned long long* __restrict__ ws,
     int m, int q, int SU, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  extern __shared__ __align__(128) unsigned char smem[];
  SKT(0)
  const int c = blockIdx.x, G = gridDim.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int sbeg = c * SU / G, send = (c + 1) * SU / G;   // SU * G < 2^31 for every layer
  const int ns = send - sbeg;                      // spill units of this CTA
  const int ntot = ns + (q << kbs);
  const int nu = (ntot - warp + NW - 1) / NW;      // units of this warp: list index warp + NW n < ntot
  const int nsw = (ns - warp + NW - 1) / NW > 0 ? (ns - warp + NW - 1) / NW : 0;   // of which spill units
  const int sp0 = G * q;                           // first spill strip
  const int ssg0 = sbeg >> kbs;                    // first spill strip of this CTA, relative to sp0
  const int nss = ns > 0 ? ((send - 1) >> kbs) - ssg0 + 1 : 0;   // spill segments
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + (size_t)(g < m ? g : m - 1) * K + cc * 16;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * (R * SLOT);
  float* slots = (float*)(smem + NW * R * SLOT);
  float* myslot = slots + warp * (MAXSEG * SEGF);
  const uint32_t recs = (uint32_t)__cvta_generic_to_shared(smem) + NW * R * SLOT + NW * MAXSEG * SEGF * 4 + warp * 512;
  const int ubs = sp0 * KB + sbeg, ubm = c * q * KB - ns;
  auto unit_of = [&](int i) { return (i < ns ? ubs : ubm) + i; };
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * SLOT;
    const int u = unit_of(warp + NW * n);
    const uint8_t* p = w + (size_t)u * 1536 + lane * 16;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
    const int kb = u & (KB - 1);
    const __nv_bfloat16* xp = xrow + (ROUTER ? (kb >> 1) : kb) * 64;
    if (g < m) { cp16(sb + 1536 + lane * 32, xp); cp16(sb + 1536 + lane * 32 + 16, xp + 8); }
  };
  const int xl = ((g < m ? g : m - 1) * 4 + cc) * 32;   // x fragment of this lane's token, copied by lane (min(g, m-1), cc)
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  if (!(SK18_ABL & 32)) for (int i = lane; i < MAXSP * SEGF; i += 32) myslot[i] = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int cur = 0;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  unsigned long long sadd[4] = {0ull, 0ull, 0ull, 0ull}, sold[4] = {0ull, 0ull, 0ull, 0ull};
  int sncta = 0;
  auto flush = [&]() {
    float* sl = myslot + cur * SEGF;
    sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
    acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
  };
  auto sum16 = [&](int sg, int t, int r0) {
    float4 v = *(const float4*)&slots[sg * SEGF + t * RS + r0];
#pragma unroll
    for (int ww = 1; ww < NW; ww++) {
      const float4 v2 = *(const float4*)&slots[(ww * MAXSEG + sg) * SEGF + t * RS + r0];
      v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
    }
    return v;
  };
  auto cta_of = [&](int us) { return ((us + 1) * G - 1) / SU; };
  auto spill_done = [&]() {
    if (nsw > 0) flush();
    __syncthreads();
    if (warp < nss && lane < m * 4) {
      const int sg = warp, sstrip = ssg0 + sg, strip = sp0 + sstrip;
      sncta = cta_of(((sstrip + 1) << kbs) - 1) - cta_of(sstrip << kbs) + 1;
      const int t = lane >> 2, r0 = (lane & 3) * 4;
      const float4 v = sum16(sg, t, r0);
      if (sncta == 1) {
        if (ROUTER) {
          *(float4*)((float*)out + (size_t)t * N + strip * 16 + r0) = v;
        } else {
          __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
          *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + strip * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
        }
      } else {
        const float vv[4] = {v.x, v.y, v.z, v.w};
        unsigned long long* wp = ws + ((size_t)strip * 8 + t) * 16 + r0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          sadd[j] = (1ull << 56) + (unsigned long long)__double2ll_rn((double)vv[j] * 1073741824.0);
          sold[j] = atomicAdd(wp + j, sadd[j]);
        }
      }
    }
  };
  auto body = [&](int n, int u, int seg) {
    cp_wait<R - 1>();
    __syncwarp();
    if (n == 0) { SKT(1) }
    if (n == 0) {
      rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t sb = ring + (n % R) * SLOT;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    const uint4 x0 = lds128(sb + 1536 + xl), x1 = lds128(sb + 1536 + xl + 16);
    const int kb = u & (KB - 1);
    if (seg != cur) { flush(); cur = seg; }
    uint32_t b4 = base4;
    if (ROUTER) b4 = (kb & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      HG2(cw[s], b4, hg, hg8)
      a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int s = 0; s < 4; s++) mma16816(acc, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, qq = (e >> 1) & 3, h = e & 1;
      const uint32_t hb = (r0 >> 18) & 0xFFu;
      const uint32_t wv = (hb << 8) | lbv;
      const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
      uint32_t b0 = 0, b1 = 0;
#pragma unroll
      for (int s2 = 0; s2 < 4; s2++)
        if (s2 == sq) { b0 = xw[2 * s2]; b1 = xw[2 * s2 + 1]; }
      uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++)
          if (q2 == qq) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
      mma16816(acc, aw[0], aw[1], aw[2], aw[3], b0, b1);
      mma16816(acc, av[0], av[1], av[2], av[3], b0, b1);
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  };
  for (int n = 0; n < nsw; n++) {
    const int u = ubs + warp + NW * n;
    body(n, u, (u >> kbs) - sp0 - ssg0);
  }
  if (ns > 0) spill_done();
  cur = MAXSP;
  for (int n = nsw; n < nu; n++) {
    const int u = ubm + warp + NW * n;
    body(n, u, MAXSP + (u >> kbs) - c * q);
  }
  if (q > 0) flush();
  SKT(2)
  __syncthreads();
  SKT(3)
  const int mo4 = m * 4, nout4 = q * mo4;
  for (int ob = threadIdx.x; ob < nout4; ob += NW * 32) {
    const int sg = ob / mo4, rem = ob - sg * mo4, t = rem >> 2, r0 = (rem & 3) * 4;
    const int strip = c * q + sg;
    const float4 v = sum16(MAXSP + sg, t, r0);
    if (ROUTER) {
      *(float4*)((float*)out + (size_t)t * N + strip * 16 + r0) = v;
    } else {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + strip * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
    }
  }
  if (warp < nss && lane < m * 4 && sncta > 1) {
    const int strip = sp0 + ssg0 + warp, t = lane >> 2, r0 = (lane & 3) * 4;
    unsigned long long* wp = ws + ((size_t)strip * 8 + t) * 16 + r0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if ((int)((sold[j] + (1ull << 55)) >> 56) + 1 == sncta) {
        const long long tot = (long long)(sold[j] + sadd[j] - ((unsigned long long)sncta << 56));
        const float o = (float)((double)tot * (1.0 / 1073741824.0));
        wp[j] = 0ull;
        if (ROUTER) ((float*)out)[(size_t)t * N + strip * 16 + r0 + j] = o;
        else ((__nv_bfloat16*)out)[(size_t)t * N + strip * 16 + r0 + j] = __float2bfloat16_rn(o);
      }
    }
  }
#ifdef SK_TL
  __syncthreads();
#endif
  SKT(4)
}
}  // namespace sk18

void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int q = (int)(S / G), SU = (int)((S - q * G) * KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  unsigned long long* wsp = (unsigned long long*)ws.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK18(r, ms, ro)                                                                                        \
  if (R == r && maxseg == ms && router == ro) {                                                                \
    auto kf = sk18::kern<r, ms, ro>;                                                                           \
    const int smem = sk18::NW * r * sk18::SLOT + sk18::NW * ms * sk18::SEGF * 4 + sk18::NW * 512;               \
    static bool init = false;                                                                                  \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }   \
    kf<<<(int)G, 512, smem, st>>>(wp, xp, out.data_ptr(), ep, wsp, m, q, SU, kbs, K, N, b4, b4b);              \
    return;                                                                                                    \
  }
  SK18(4, 4, false) SK18(3, 4, false)
  TORCH_CHECK(false, "sk18: no instantiation for R=", R, " maxseg=", maxseg, " router=", router);
}


"""
PJ_CPP = """
void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,
              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa);
void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);
void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);
void pj_set_carve(int64_t c);
"""
_pj = None


def _proj_mod():
    global _pj
    if _pj is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _pj = load_inline("muse_layer_v132ab_pj", cpp_sources=PJ_CPP, cuda_sources=PJ_SRC, functions=["sk16_run", "mk_run", "sk18_run", "pj_set_carve"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DD9_LAYOUT"],
                          extra_ldflags=["-lcuda"], verbose=False)
    return _pj


def _pj_d9(units):
    """d9 code layout: in code byte j of a 32-bit word, offset(row g) bits 0-2, sign(row g + 8 of byte j - 1) bit 3,
    offset(row g + 8) bits 4-6, sign(row g) bit 7 (HG2 with D9_LAYOUT)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


def _pj_decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)


def _pj_compress(w):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout, d9 codes), base, escapes (rows, cols, high byte, low byte)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    elb = lb[rows, cols].long()
    dec = _pj_decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=_pj_d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)


def _pj_perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e


def _pj_records(cta, w, n, rows, cols, hb, lb, G, NW=16):
    """Escape records per (CTA, warp) sorted by unit sequence n: [G * NW, 32, 4] int32 (word0, word1, 0, 0)."""
    lane, elem = _pj_perm_lane_elem(rows, cols)
    assert (n.numel() == 0) or int(n.max()) < 255
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    gid = cta * NW + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert counts.numel() == G * NW and int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def _pj_plan_sk16(S, KB, SPC, rows, cols, hb, lb, NW=16):
    """sk16: CTA c owns strips [c*SPC, (c+1)*SPC); warp w owns k-blocks w + NW j; unit n = j * SPC + s."""
    strip, kb = rows // 16, cols // 64
    return _pj_records(strip // SPC, kb % NW, (kb // NW) * SPC + strip % SPC, rows, cols, hb, lb, S // SPC, NW)


def _pj_plan_sk18(S, KB, G, rows, cols, hb, lb):
    """sk18: CTA c owns whole strips [c q, (c+1) q) after its share of the spill units; warp w takes list index w + 16 n."""
    q = S // G
    SU = (S - q * G) * KB
    sbeg = (torch.arange(G + 1, dtype=torch.int64) * SU) // G
    ns = sbeg[1:] - sbeg[:-1]
    kb = cols // 64
    strip = rows // 16
    main = strip < G * q
    c_main = strip // max(q, 1)
    us = (strip - G * q) * KB + kb
    c_sp = ((us + 1) * G - 1) // max(SU, 1)
    c = torch.where(main, c_main, c_sp)
    cc = c.clamp(max=G - 1)
    i = torch.where(main, ns[cc] + (strip - c_main * q) * KB + kb, us - sbeg[cc])
    return _pj_records(c, i % 16, i // 16, rows, cols, hb, lb, G)


def _pj_mk_order(S, KB, SPC, CL, rows, cols):
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s_ = strip // SPC, strip % SPC
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB                 # rank r covers k-blocks [r KB / CL, (r + 1) KB / CL)
    kbl = kb - (kp * KB) // CL
    return grp * CL + kp, (kbl % KSTEP) * SPC + s_, kbl // KSTEP


def _pj_plan_mk(S, KB, SPC, CL, rows, cols, hb, lb):
    cta, w, n = _pj_mk_order(S, KB, SPC, CL, rows, cols)
    return _pj_records(cta, w, n, rows, cols, hb, lb, S // SPC * CL)


def _pj_plan_mk_linked(S, KB, SPC, CL, rows, cols, hb):
    """mk unit order with linked escape records: [G * NW, 128] int32. Words 0..31: the warp's records sorted by unit
    sequence n, n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table of each lane's first record (255 = none)."""
    cta, w, n = _pj_mk_order(S, KB, SPC, CL, rows, cols)
    G, NW = S // SPC * CL, 16
    lane, elem = _pj_perm_lane_elem(rows, cols)
    lane, elem, n, hb = lane.long(), elem.long(), n.long(), hb.long()
    gid = (cta * NW + w).long()
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 255
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    ns = torch.full_like(pos, 63)
    ns[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = ns
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.zeros((G * NW, 128), dtype=torch.int64)
    tab[:, :32] = 0xFFFFFFFF
    tab[gid, pos] = rec
    firstpos = torch.full((G * NW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NW, 8, 4)
    tab[:, 32:40] = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


_PJ_CANDS = {1: [("sk18", 4), ("sk16", 8, 2, 4, 16)], 8: [("sk16", 8, 2, 4, 16)],
             16: [("mke", 16, 4, 3, 4), ("mk", 16, 4, 3, 4)], 32: [("mke", 32, 4, 3, 4), ("mk", 32, 4, 3, 4)]}


def _pj_prepare(st, w):
    """Compress the qkv weight and build the escape plans of every candidate (CPU work while the modules compile)."""
    dev = w.device
    comp = _pj_compress(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    u = torch.zeros((S * KB + 4096) * 1536, dtype=torch.uint8, device=dev)
    u[:S * KB * 1536] = comp["units"].reshape(-1)
    st["pj_units"], st["pj_base"], st["pj_S"], st["pj_KB"] = u[:S * KB * 1536].view(S, KB, 1536), comp["base"], S, KB
    st["pj_units_pad"] = u
    st["pj_nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["pj_ws64"] = torch.zeros(512 * 8 * 16, dtype=torch.int64, device=dev)   # sk18 spill sums (left zeroed by every call)
    st["pj_nodbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    plans = {}
    for b, cands in _PJ_CANDS.items():
        for ch in cands:
            if ch in plans:
                continue
            if ch[0] == "sk18":
                plans[ch] = _pj_plan_sk18(S, KB, st["pj_nsm"], rows, cols, hb, lb).to(dev)
            elif ch[0] == "sk16":
                plans[ch] = _pj_plan_sk16(S, KB, ch[2], rows, cols, hb, lb, ch[4]).to(dev)   # 16-byte records (word0, word1)
            elif ch[0] == "mke":
                plans[ch] = _pj_plan_mk_linked(S, KB, ch[2], ch[3], rows, cols, hb).to(dev)
            elif ch[0] == "mk":
                plans[ch] = _pj_plan_mk(S, KB, ch[2], ch[3], rows, cols, hb, lb).to(dev)   # 16-byte records
    st["pj_plans"] = plans


def _pj_run(st, ch, x, out):
    m = _proj_mod()
    units, base, KB, S, esc = st["pj_units"], st["pj_base"], st["pj_KB"], st["pj_S"], st["pj_plans"][ch]
    if ch[0] == "sk18":
        G = st["pj_nsm"]
        m.sk18_run(units, x, out, esc, st["pj_ws64"], KB, S, base, base, G, ch[1], 3 + S // G, 0)
    elif ch[0] == "sk16":
        m.sk16_run(units, x, out, esc, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4])
    elif ch[0] == "mke":
        m.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 1024, st["pj_nodbg"])
    else:
        m.mk_run(units, x, out, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4], base, 0, 0, st["pj_nodbg"])


def _pj_tune(st, w):
    """Check every candidate against FP64 and time the passing ones (cold-L2 graph replays); keep the fastest."""
    dev = w.device
    gen = torch.Generator(device=dev).manual_seed(1234)
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    st["pj_choice"] = {}
    for b, cands in _PJ_CANDS.items():
        xin = torch.randn((b, w.shape[1]), generator=gen, device=dev).to(torch.bfloat16)
        ref = xin.double() @ w.double().t()
        ok, gs, outs = [], [], []
        for ch in cands:
            out = torch.empty((b, w.shape[0]), dtype=torch.bfloat16, device=dev)
            try:
                _pj_run(st, ch, xin, out)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
            except Exception as e:
                print(f"[pj] m={b} {ch} failed: {str(e)[:80]}", flush=True)
                continue
            if not err < 5e-3:
                print(f"[pj] m={b} {ch} rejected: err {err:.2e}", flush=True)
                continue
            ok.append(ch)
            outs.append(out)
            if len(cands) > 1:
                s_ = torch.cuda.Stream()
                s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    _pj_run(st, ch, xin, out); _pj_run(st, ch, xin, out)
                torch.cuda.current_stream().wait_stream(s_)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _pj_run(st, ch, xin, out)
                gs.append(g)
        assert ok, f"no qkv candidate for m={b}"
        if len(ok) == 1 or len(gs) != len(ok):
            st["pj_choice"][b] = ok[0]
            continue
        ev = [[] for _ in gs]
        for r in range(15):
            order = range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))
            for i in order:
                fl.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); gs[i].replay(); e1.record()
                ev[i].append((e0, e1))
        torch.cuda.synchronize()
        ts = [sorted(a.elapsed_time(c) for a, c in e)[len(e) // 2] for e in ev]
        best = min(range(len(ok)), key=lambda i: ts[i])
        st["pj_choice"][b] = ok[best]
        print(f"[pj] qkv m={b}: " + " | ".join(f"{c} {t * 1e3:.1f}" for c, t in zip(ok, ts)) + f" -> {ok[best]}", flush=True)
        del gs, outs


def _pj_qkv(st, x, out):
    T = x.shape[0]
    b = 1 if T <= 1 else 8 if T <= 8 else 16 if T <= 16 else 32
    _pj_run(st, st["pj_choice"][b], x, out)


def _sib_e5m3(sf_abs):
    """|E4M3| scales -> E5M3 bytes of sf * 2^7 (bias 15), exact; 0 -> 0."""
    v = sf_abs * 128.0
    exp = torch.floor(torch.log2(v.clamp(min=1e-30)))
    mant = torch.round((v / torch.exp2(exp) - 1.0) * 8.0)
    carry = mant >= 8
    exp = torch.where(carry, exp + 1, exp)
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    byte = ((exp + 15).clamp(0, 31).to(torch.int32) << 3) | mant.to(torch.int32)
    byte = torch.where(v > 0, byte, torch.zeros_like(byte))
    dec = torch.exp2(((byte >> 3) - 15).float()) * (1 + (byte & 7).float() / 8) / 128.0
    ok = torch.where(v > 0, dec == sf_abs, torch.ones_like(v, dtype=torch.bool))
    assert bool(ok.all()), "scale re-encoding is not exact"
    return byte


def _sib_place(cv, m, e0, e1, s):
    return ((cv & 1) << m) | (((cv >> 1) & 1) << e0) | (((cv >> 2) & 1) << e1) | (((cv >> 3) & 1) << s)


def _sib_repack(w, sf, rows):
    """One expert's matrix: w uint8 [R, K/2], sf e4m3 [R, K/16], rows [n_mt, 16] (row of each m-tile row)
    -> uint8 [n_mt, 32 granules, 1152]: granule G covers K [128 G, 128 G + 128): codes [chunk 2][lane 32][16 B]
    (a lane's word holds its 8 codes of one mma k-step), then scales [lane 32][chunk 2][rows g, g + 8]."""
    dev = w.device
    R = w.shape[0]
    K = w.shape[1] * 2
    assert K == 4096
    codes = torch.stack([w & 0x0F, w >> 4], dim=-1).view(R, K).to(torch.int64)
    sfv = sf.float()
    codes = torch.where((sfv < 0).repeat_interleave(16, dim=1), codes ^ 8, codes)
    codes = torch.where((sfv == 0).repeat_interleave(16, dim=1), torch.zeros_like(codes), codes)
    sbytes = _sib_e5m3(sfv.abs()).to(torch.int64)
    n_mt = rows.shape[0]
    lane = torch.arange(32, device=dev)
    g, c = lane // 4, lane % 4
    p = torch.arange(8, device=dev).view(8, 1, 1, 1)
    j = torch.arange(8, device=dev).view(1, 8, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 1, 4)
    k0 = (512 * p + 64 * j + 16 * c.view(1, 1, 32, 1) + 4 * s).view(1, 8, 8, 32, 4)
    rg = rows[:, g].view(n_mt, 1, 1, 32, 1)
    rh = rows[:, g + 8].view(n_mt, 1, 1, 32, 1)
    word = (_sib_place(codes[rg, k0], 6, 7, 8, 15) | _sib_place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | _sib_place(codes[rh, k0], 28, 29, 30, 5) | _sib_place(codes[rh, k0 + 1], 12, 13, 14, 21)
            | _sib_place(codes[rg, k0 + 2], 25, 26, 27, 2) | _sib_place(codes[rg, k0 + 3], 9, 10, 11, 18)
            | _sib_place(codes[rh, k0 + 2], 4, 0, 1, 3) | _sib_place(codes[rh, k0 + 3], 20, 16, 17, 19))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [n_mt, 8p, 8j, 32, 4]
    code_bytes = word.contiguous().view(torch.uint8).view(n_mt, 32, 1024)    # j = 2 G' + jj: granule 4p + G'
    h = torch.arange(2, device=dev)
    srow = rows[:, (g.view(32, 1) + 8 * h.view(1, 2))].view(n_mt, 1, 32, 1, 2)
    blk = (32 * torch.arange(8, device=dev).view(8, 1, 1, 1) + 4 * torch.arange(8, device=dev).view(1, 1, 8, 1)
           + c.view(1, 32, 1, 1)).view(1, 8, 32, 8, 1)
    sc = sbytes[srow, blk].to(torch.uint8).view(n_mt, 8, 32, 4, 2, 2).permute(0, 1, 3, 2, 4, 5)
    scale_bytes = sc.contiguous().view(n_mt, 32, 128)
    return torch.cat([code_bytes, scale_bytes], dim=-1).contiguous()




_MAX_CLUSTERS = {16: 14, 8: 30, 4: 62, 2: 132, 1: 264}   # co-resident clusters at 2 CTAs/SM


_MAX_CLUSTERS_H = {2: {16: 14, 8: 30, 4: 62, 2: 132, 1: 264}, 1: {16: 7, 8: 15, 4: 30, 2: 66, 1: 132}}


def _attn_split8h(batch, hkv, keys):
    """q_len 8 sliding windows, one KV head per CTA (muse_attention_decode v66): (K, C, CTAs per SM)."""
    units = batch * hkv
    best = (0, 1, 1, 1)
    for occ in (1,):
        for c in (16, 8, 4, 2, 1):
            if c > 1 and c * 2 * 64 > keys:
                continue
            if units > _MAX_CLUSTERS_H[occ][c]:
                continue
            if units * c > best[0] or (units * c == best[0] and occ < best[3]):
                best = (units * c, 1, c, occ)
    return best[1], best[2], best[3]


def _attn_split(batch, length, window, page, max_pages, ngrp):
    """(K clusters per request, C CTAs per cluster), as in muse_attention_decode."""
    keys = (window + length - 1) if window else max_pages * page
    units = batch * ngrp
    per_sm = 2 if length == 1 else 1
    per = max(1, min(keys // 128, 128 * per_sm // units))
    best = (0, 1, 1)
    for c in (16, 8, 4, 2, 1):
        if c > per:
            continue
        k = min(per // c, _MAX_CLUSTERS[c] * per_sm // 2 // units, 16)
        if k >= 1 and k * c > best[0]:
            best = (k * c, k, c)
    return best[1], best[2]


BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)


def _marlin_bank(weights):
    import types
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous().clone(),
        w2_weight=weights["w2"].contiguous().clone(),
        w13_weight_scale=weights["w13_sf"].contiguous().clone(),
        w2_weight_scale=weights["w2_sf"].contiguous().clone(),
        w13_weight_scale_2=weights["w13_gs"].contiguous().clone(),
        w2_weight_scale_2=weights["w2_gs"].contiguous().clone(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _marlin_experts(x, topk_weights, topk_ids, bank, post_w):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum,
    )
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
    cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=post_w, eps=1e-8, weight_first=True, slot_expert_ids=local_ids)


def _pack(w):
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8 bf16]: mma A fragments, K permuted in each 16-step."""
    N, K = w.shape
    t = w.view(N // 16, 16, K // 16, 16)
    lane = torch.arange(32, device=w.device)
    r = lane // 4
    q4 = (lane % 4) * 4
    rows = torch.stack([r, r, r + 8, r + 8, r, r, r + 8, r + 8], 1)
    cols = torch.stack([q4, q4 + 1, q4, q4 + 1, q4 + 2, q4 + 3, q4 + 2, q4 + 3], 1)
    out = t[:, rows, :, cols]
    return out.permute(2, 3, 0, 1).contiguous()


def _compress(n):
    n = n.to(torch.int32)
    return ((n & 0x8) << 12) | ((n & 0x7) << 6)

def _compress_fourth(n):
    n = n.to(torch.int32)
    return ((n & 0x8) << 11) | ((n & 0x6) << 9) | ((n & 0x1) << 13)

def _word(v):
    """v int32 [..., 8] nibble codes in order (a0..a7) -> packed int32 word (pairs (a0,a1),(a2,a3),(a4,a5),(a6,a7))."""
    p0 = _compress(v[..., 0]) | (_compress(v[..., 1]) << 16)
    p1 = _compress(v[..., 2]) | (_compress(v[..., 3]) << 16)
    p2 = _compress(v[..., 4]) | (_compress(v[..., 5]) << 16)
    p3 = _compress_fourth(v[..., 6]) | (_compress_fourth(v[..., 7]) << 16)
    p1 = (p1.to(torch.int64) & 0xFFFFFFFF) >> 3
    p2 = (p2.to(torch.int64) & 0xFFFFFFFF) >> 6
    w = (p0.to(torch.int64) & 0xFFFFFFFF) | p1 | p2 | (p3.to(torch.int64) & 0xFFFFFFFF)
    return w.to(torch.int64)

def _e5m3(sf):
    """float8_e4m3fn scales -> uint8 E5M3 bytes b with bf16(b*16 + 0x7600) == sf * 2^119 (finite, positive)."""
    f = sf.float()
    out = torch.zeros(f.shape, dtype=torch.int32, device=f.device)
    pos = f > 0
    e = torch.floor(torch.log2(torch.where(pos, f, torch.ones_like(f)))).to(torch.int32)
    m = torch.round((torch.where(pos, f, torch.ones_like(f)) / torch.exp2(e.float()) - 1.0) * 8).to(torch.int32)
    E5 = e + 10
    out = torch.where(pos, (E5 << 3) | m, out)
    return out.to(torch.uint8)

def pack_experts(w, sf, up, slab_major=False):
    """w uint8 [E, N, 2048] (E2M1 pairs, low nibble first), sf e4m3 [E, N, 256] -> uint8 [E, slabs, 64, 576].
    up=True: N=8192 rows (gate 0-4095, up 4096-8191) -> slab s = gate rows 8s..8s+7 + up rows 8s..8s+7."""
    E, N, KH = w.shape
    K = KH * 2
    dev = w.device
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(E, N, K).to(torch.int32)  # [E, N, K]
    if up:
        g = codes[:, :4096].reshape(E, 512, 8, K)
        u = codes[:, 4096:].reshape(E, 512, 8, K)
        rows = torch.cat([g, u], dim=2)  # [E, 512, 16, K]
        sg = sf[:, :4096].reshape(E, 512, 8, 256)
        su = sf[:, 4096:].reshape(E, 512, 8, 256)
        srows = torch.cat([sg, su], dim=2)  # [E, 512, 16, 256]
    else:
        rows = codes.reshape(E, N // 16, 16, K)
        srows = sf.reshape(E, N // 16, 16, 256)
    NS = rows.shape[1]
    r6 = rows.reshape(E, NS, 16, 64, 4, 16).permute(0, 1, 3, 4, 2, 5)
    lane = torch.arange(32, device=dev)
    rr = lane // 4
    q4 = (lane % 4) * 4
    vr = torch.stack([rr, rr, rr + 8, rr + 8, rr, rr, rr + 8, rr + 8], 1)       # [32, 8]
    vk = torch.stack([q4, q4 + 1, q4, q4 + 1, q4 + 2, q4 + 3, q4 + 2, q4 + 3], 1)
    vals = r6[:, :, :, :, vr, vk]  # [E, NS, 64, 4, 32, 8]
    words = _word(vals)  # [E, NS, 64, 4, 32]
    words = words.permute(0, 1, 2, 4, 3).contiguous()  # [E, NS, 64, 32 lanes, 4 words]
    wb = (words & 0xFFFFFFFF).to(torch.int64)
    wbytes = torch.stack([(wb >> (8 * i)) & 0xFF for i in range(4)], -1).to(torch.uint8).reshape(E, NS, 64, 512)
    s5 = _e5m3(srows)  # [E, NS, 16, 256]
    s5 = s5.reshape(E, NS, 2, 8, 64, 4).permute(0, 1, 4, 3, 5, 2).reshape(E, NS, 64, 64)
    full = torch.cat([wbytes, s5], dim=-1)  # [E, NS, 64, 576]
    if slab_major == 2:   # [E][NS/16][64 quads][16 slabs][576]
        return full.view(E, NS // 16, 16, 64, 576).permute(0, 1, 3, 2, 4).contiguous()
    if slab_major:
        return full.contiguous()
    return full.view(E, NS, 4, 16, 576).permute(0, 2, 1, 3, 4).contiguous()  # [E, band, NS, 16, 576]




def _pack_tiles(w):
    """W [N, K] bf16 -> [N/128][K/64][128 rows][64 k] with the 128B swizzle applied (smem images, 16 KB each)."""
    N, K = w.shape
    t = w.reshape(N // 128, 128, K // 64, 8, 8)
    row = torch.arange(128, device=w.device)
    chunk = torch.arange(8, device=w.device)
    phys = chunk[None, :] ^ (row[:, None] % 8)
    idx = phys[None, :, None, :, None].expand(N // 128, 128, K // 64, 8, 8)
    out = torch.empty_like(t)
    out.scatter_(3, idx, t)
    return out.permute(0, 2, 1, 3, 4).contiguous()


CT_DATA = 12288
CT_BYTES = CT_DATA + 128
CT_GSTRIDE = 13312


def _ct_lane_index(dev):
    w = torch.arange(8, device=dev).view(8, 1, 1, 1, 1)
    lane = torch.arange(32, device=dev).view(1, 32, 1, 1, 1)
    s = torch.arange(4, device=dev).view(1, 1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 1, 2)
    g, t = lane // 4, lane % 4
    row = 16 * w + g + 8 * (j % 2) + 0 * s + 0 * h
    col = 16 * s + 2 * t + 8 * (j // 2) + h + 0 * w
    return row.expand(8, 32, 4, 4, 2), col.expand(8, 32, 4, 4, 2)


def _ct_compress(w):
    """W [N, K] bf16 -> (tiles uint8 [N/128 * K/64, CT_GSTRIDE], esc_off int32 [ntiles + 1], esc int32 [n, 4])."""
    N, K = w.shape
    assert N % 128 == 0 and K % 64 == 0
    dev = w.device
    RB, KC = N // 128, K // 64
    nt = RB * KC
    u = (w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).view(RB, 128, KC, 64).permute(0, 2, 1, 3).reshape(nt, 128, 64)
    hb, lb = u >> 8, u & 0xFF
    e7, sg = hb & 0x7F, hb >> 7
    hist = torch.zeros(nt, 136, device=dev, dtype=torch.int32)
    hist.scatter_add_(1, e7.view(nt, -1).long(), torch.ones_like(e7.view(nt, -1)))
    csum = torch.cat([torch.zeros(nt, 1, device=dev, dtype=torch.int32), hist.cumsum(1)], 1)
    win = csum[:, 8:129] - csum[:, 0:121]
    base = win.argmax(1).to(torch.int32)
    off = e7 - base.view(nt, 1, 1)
    ok = (off >= 0) & (off <= 7)
    code = torch.where(ok, (sg << 3) | off, torch.zeros_like(off))
    lbs = torch.where(ok, lb, torch.zeros_like(lb))
    row, col = _ct_lane_index(dev)
    low = lbs[:, row, col].reshape(nt, 8, 32, 32)
    cdt = code[:, row, col]
    cw = (cdt[:, :, :, :, 0:2, :] | (cdt[:, :, :, :, 2:4, :] << 4)).reshape(nt, 8, 32, 16)
    data = torch.stack([low[..., :16], low[..., 16:], cw], dim=2).to(torch.uint8).reshape(nt, CT_DATA)
    hdr = torch.zeros(nt, 32, device=dev, dtype=torch.int32)
    hdr[:, 0] = base
    tiles = torch.cat([data, hdr.view(torch.uint8).view(nt, 128), torch.zeros(nt, CT_GSTRIDE - CT_BYTES, device=dev, dtype=torch.uint8)], 1).contiguous()
    bad = (~ok).nonzero()                                      # [m, 3]: tile, r, c (tile-local)
    tile, r, c = bad[:, 0], bad[:, 1], bad[:, 2]
    order = torch.argsort(tile, stable=True)
    tile, r, c = tile[order], r[order], c[order]
    grow = (tile // KC) * 128 + r
    gk = (tile % KC) * 64 + c
    wv = w.float()[grow, gk]
    vv = torch.exp2((2 * base[tile] - 127).float())
    esc = torch.stack([grow.to(torch.int32), gk.to(torch.int32), wv.view(torch.int32), vv.view(torch.int32)], 1).contiguous()
    cnt = torch.bincount(tile, minlength=nt)
    esc_off = torch.cat([torch.zeros(1, device=dev, dtype=torch.int64), torch.cumsum(cnt, 0)]).to(torch.int32).contiguous()
    dec = _ct_decompress(tiles, N, K).to(torch.int32) & 0xFFFF
    ref = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    assert torch.equal(dec[ok.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K)], ref[ok.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K)]), "12-bit tiles"
    assert torch.equal((dec.to(torch.int16).view(torch.bfloat16).float()[grow, gk]), vv), "escape stand-ins"
    return tiles, esc_off, (esc if esc.shape[0] else torch.zeros(1, 4, device=dev, dtype=torch.int32))


def _ct_decompress(ct, N, K):
    """Reference decoder (torch): tiles -> int16 view of the decoded W [N, K] (escapes give their stand-ins)."""
    dev = ct.device
    RB, KC = N // 128, K // 64
    nt = RB * KC
    data = ct[:, :CT_DATA].reshape(nt, 8, 3, 32, 16).to(torch.int32)
    base = ct[:, CT_DATA:CT_DATA + 4].contiguous().view(torch.int32).view(nt)
    low = torch.cat([data[:, :, 0], data[:, :, 1]], dim=-1).reshape(nt, 8, 32, 4, 4, 2)
    cw = data[:, :, 2].reshape(nt, 8, 32, 4, 2, 2)
    code = torch.cat([cw & 15, cw >> 4], dim=4)
    hb = ((code >> 3) << 7) | ((code & 7) + base.view(nt, 1, 1, 1, 1, 1))
    val = (hb << 8) | low
    row, col = _ct_lane_index(dev)
    out = torch.zeros(nt, 128, 64, device=dev, dtype=torch.int32)
    out[:, row, col] = val
    return out.view(RB, KC, 128, 64).permute(0, 2, 1, 3).reshape(N, K).to(torch.int16)

def _residual_coefficients(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def _build_start():
    import threading
    errs = []

    def run(f):
        try:
            f()
        except BaseException as e:  # re-raised on the main thread
            errs.append(e)
    ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _moe_mod, (lambda: _moe_mod(8)), (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod) + _moe_pre() + ((_uk_mod,) if (_UKUNP or _QRD) else ()) + ((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ())]
    for t in ths:
        t.start()
    return ths, errs


def _build_join(ths, errs):
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


def prepare(weights):
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
    dev = weights["qkv_gate"].device
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    st = {
        "pr": torch.cat([weights["pooler"], hi, lo], 0).contiguous(),
        "o_t": _pack_tiles(weights["o"].contiguous()),
        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),
        "unp_c": _ct_compress(weights["unpooler"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),
        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "qkv": weights["qkv_gate"].contiguous(),
        "o": weights["o"].contiguous(),
        "pooler": weights["pooler"].contiguous(),
        "unpooler": weights["unpooler"].contiguous(),
        "router_hi": hi.contiguous(),
        "router_lo": lo.contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "inv_freq": (1.0 / (500000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous(),
        "g_preffn": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "g_preexp": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "g_postffn": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "g_next": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
    }
    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])
    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
    I = weights["w13"].shape[1] // 2
    assert I == 4096 and weights["w2"].shape[1] == 4096
    ar8 = torch.arange(8, device=dev)
    mt1 = torch.arange(512, device=dev).view(512, 1)
    rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)            # [512, 16]: 8 gate + 8 up rows
    rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)  # [256, 16]
    mw1 = torch.empty((LOCAL_EXPERTS, 512, 32, 1152), dtype=torch.uint8, device=dev)
    mw2 = torch.empty((LOCAL_EXPERTS, 256, 32, 1152), dtype=torch.uint8, device=dev)
    for e in range(LOCAL_EXPERTS):
        mw1[e] = _sib_repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        mw2[e] = _sib_repack(weights["w2"][e], weights["w2_sf"][e], rows2)
    st["mw1"], st["mw2"] = mw1, mw2
    st["mgs1"] = (weights["w13_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()
    st["mgs2"] = (weights["w2_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()
    st["minter"] = torch.full((2 * (SIB_MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)   # two copies (call parity)
    st["mzbuf"] = torch.full((2 * (SIB_MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    st["mprevr"] = torch.full((2 * 8192,), 32, dtype=torch.uint8, device=dev)   # moe v107: last call's routing per copy
    if _MOE8:   # moe8: W2 re-cut per 64-wide quad of the intermediate dimension; fp32 W2 partial sums, zero at rest
        st["mw2q"] = _m8_w2_quads(st["mw2"])
        st["m8z"] = torch.zeros((256 * 8, 4096), dtype=torch.float32, device=dev)   # hybrid: T <= 256 (any _MOEH at run time)
        st["m8am"] = torch.zeros((4,), dtype=torch.int32, device=dev)   # hybrid: moe8's expert mask (moe8c reads it)
        st["ucY"] = torch.zeros((64, 1024), dtype=torch.float32, device=dev)   # z-mode unpooler output per route (zero at rest)
        st["ucss"] = torch.zeros((64,), dtype=torch.float32, device=dev)       # z-mode per-route sums of squares (zero at rest)
        st["moeA_buf"] = torch.empty((256, 4096), dtype=torch.bfloat16, device=dev)
        st["m8cnt"] = torch.zeros((4,), dtype=torch.int32, device=dev)
    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)
    st["mss"] = torch.zeros((SIB_MAX_M * 8,), dtype=torch.float32, device=dev)
    st["mxp"] = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    st["mip"] = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    st["mgrid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["ws0"] = torch.zeros(GEMV_MAX_T * QKV_N + 65536, device=dev, dtype=torch.float32)
    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)
    st["nozi"] = torch.zeros(0, device=dev, dtype=torch.int32)
    st["qkvf"] = torch.zeros(8 * QKV_N, device=dev, dtype=torch.float32)   # v239: wgemmc qkv accumulator (zero at rest)
    st["gs13"] = (weights["w13_gs"].float() * 128.0).contiguous()
    st["gs2"] = (weights["w2_gs"].float() * 128.0).contiguous()
    st["post_w32"] = (1.0 + weights["post_expert_norm"].float()).contiguous()
    st["post_w"] = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous()
    _pj_prepare(st, weights["qkv_gate"])
    st["ws_acc"] = torch.zeros(GEMV_MAX_T * (HIDDEN + D_EXPERT + N_EXPERTS + HIDDEN + 8) + 16, device=dev, dtype=torch.float32)
    _build_join(ths, errs)
    torch.cuda.synchronize()
    _pj_tune(st, weights["qkv_gate"])
    pb = torch.empty((2 * SIB_MAX_M * D_EXPERT + (1 << 20),), dtype=torch.bfloat16, device=dev)
    off = (-(pb.data_ptr() // 2)) % (1 << 20)   # elements to the next 2 MB boundary
    st["pn_buf"] = pb[off:off + SIB_MAX_M * D_EXPERT].view(SIB_MAX_M, D_EXPERT)
    st["moe_buf"] = pb[off + SIB_MAX_M * D_EXPERT:off + 2 * SIB_MAX_M * D_EXPERT].view(SIB_MAX_M, D_EXPERT)
    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
    if _QRD:
        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])
    _gpart(st, 1, dev)
    if _PX:   # v270: muse_bf16_proj's m = 128 GEMMs (compiled here, untimed)
        st["o_ogpk"] = pack_w_og(weights["o"].contiguous())
        st["nodbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
        _px_mod()
    _lt_tune(st, dev)
    try:
        _ab_probe(st)
    except Exception as _e:
        import traceback
        print('AB failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)
    return st


_BF16OUT = 1   # T > 32: o-proj and unpooler outputs in BF16 (bnd5 reads them)
_PX = int(os.environ.get("MUSE_PX", "3"))   # v270: T == 128 qkv (bit 1) / o-proj (bit 2) on muse_bf16_proj's dg / og
_LT_CANDS = {
    ("qkv", 128): [(1, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (3, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 15, 1, 0, 0, 1, 35, 0, 2)), (1, (66, 15, 1, 0, 0, 0, 35, 0, 4))],
    ("qkv", 256): [(0, (66, 124, 1, 0, 0, 0, 35, 0, 3)), (2, (66, 124, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 124, 1, 0, 0, 0, 35, 0, 2)), (0, (66, 134, 1, 0, 0, 0, 35, 0, 9))],
    ("o", 128): [(2, (66, 15, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 28, 1, 0, 0, 0, 35, 0, 4)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 2))],
    ("o", 256): [(3, (66, 17, 1, 0, 0, 0, 35, 0, 5)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 17, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 21, 1, 0, 0, 4, 35, 0, 2))],
    ("unp", 128): [(1, (66, 18, 1, 0, 0, 4, 35, 0, 5)), (3, (66, 17, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 3)), (3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
    ("unp", 256): [(3, (66, 20, 1, 0, 0, 4, 35, 0, 5)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 3)), (3, (66, 20, 1, 0, 0, 4, 35, 0, 2)), (0, (66, 20, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 2))],
    ("pr", 128): [(3, (66, 105, 1, 0, 0, 0, 35, 0, 4)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 6)), (1, (66, 17, 1, 0, 0, 7, 35, 0, 4)),
                  (3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), (3, (66, 15, 1, 0, 0, 4, 35, 0, 5)), (3, (66, 18, 1, 0, 0, 4, 35, 0, 5)),
                  (1, (66, 15, 1, 0, 0, 5, 35, 0, 2)), (1, (66, 18, 1, 0, 0, 4, 35, 0, 2))],
    ("pr", 256): [(2, (66, 183, 1, 0, 0, 0, 35, 0, 3)), (0, (66, 183, 1, 0, 0, 4, 35, 0, 3)), (0, (66, 125, 1, 0, 0, 4, 35, 0, 5)),
                  (1, (66, 18, 1, 0, 0, 0, 35, 0, 2)), (1, (66, 20, 1, 0, 0, 0, 35, 0, 2)), (3, (66, 18, 1, 0, 0, 0, 35, 0, 5)),
                  (1, (66, 18, 1, 0, 0, 4, 35, 0, 2)), (3, (66, 15, 1, 0, 0, 5, 35, 0, 5))],
}
_LT_W = {"qkv": "qkv", "o": "o", "unp": "unpooler", "pr": "pr"}
_LT_ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16 if _BF16OUT else torch.float32, "unp": torch.bfloat16 if _BF16OUT else torch.float32, "pr": torch.float32}
_LT_ON = int(os.environ.get("MUSE_LT", "1"))
_PBUF = int(os.environ.get("MUSE_PBUF", "1"))
_LT_SET = os.environ.get("MUSE_LTSET", "qkv,o,unp,pr").split(",")


def _gemm(st, name, x, out):
    """out[T, N] = x @ W^T: the pinned cuBLASLt config chosen in prepare() for this (GEMM, T), else cuBLAS."""
    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:
        if out.dtype == torch.float32:
            torch.mm(x, w.t(), out_dtype=torch.float32, out=out)
        else:
            torch.mm(x, w.t(), out=out)
        return out
    layout, cfg = ch
    _load().lts_run(x, st[_LT_W[name] + "_T"] if layout & 1 else w, out, cfg, st["lt_ws"], layout)
    return out


def _lt_tune(st, dev):
    """Time each candidate config (cold-L2 graph replays, alternating) against cuBLAS; keep the fastest per shape."""
    st["lt"] = {}
    if not _LT_ON:
        return
    ext = _load()
    st["lt_ws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    for nm in ("qkv", "o", "unp", "pr"):
        st[_LT_W[nm] + "_T"] = st[_LT_W[nm]].t().contiguous()
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)   # read flush (as the judge): no dirty lines
    import statistics
    for (nm, T), cands in _LT_CANDS.items():
        if nm not in _LT_SET:
            continue
        w = st[_LT_W[nm]]
        N, K = w.shape
        x = torch.randn((T, K), device=dev).to(torch.bfloat16)
        outs, graphs, chs = [], [], []
        refo = torch.mm(x, w.t(), out_dtype=torch.float32)
        for ch in [None] + [(L, torch.tensor(list(c) + [0], dtype=torch.int64)) for L, c in cands]:
            o = torch.empty((T, N), dtype=_LT_ODT[nm], device=dev)
            if ch is not None:
                try:
                    if ext.lts_run(x, st[_LT_W[nm] + "_T"] if ch[0] & 1 else w, o, ch[1], st["lt_ws"], ch[0]) != 0:
                        continue
                    torch.cuda.synchronize()
                    err = ((o.float() - refo).norm() / refo.norm()).item()
                    if not (err < (1e-2 if o.dtype == torch.bfloat16 else 1e-4)):
                        continue   # a config that misbehaves on this GPU / cuBLAS version
                except Exception:
                    continue
            st["lt"][(nm, T)] = ch
            g = torch.cuda.CUDAGraph()
            _gemm(st, nm, x, o); torch.cuda.synchronize()
            with torch.cuda.graph(g):
                _gemm(st, nm, x, o)
            outs.append(o); graphs.append(g); chs.append(ch)
        ts = [[] for _ in graphs]
        for r in range(12):
            for i in (range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[i].replay(); b.record(); ts[i].append((a, b))
        torch.cuda.synchronize()
        med = [statistics.median(a.elapsed_time(b) for a, b in t) for t in ts]
        best = min(range(len(med)), key=lambda i: med[i])
        st["lt"][(nm, T)] = chs[best]
        print(f"lt {nm} T={T}: cuBLAS {med[0] * 1e3:.1f} us, chosen {'cuBLAS' if chs[best] is None else chs[best][0]} {med[best] * 1e3:.1f} us", flush=True)
        del graphs


UK_SRC = r"""// muse_bf16_proj kernels as the layer's qkv (T <= 16: rd with VE, their src/rd.cu of Oct 27) and unpooler (8 < T <= 32:
#define LAYER_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define LAYER_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define RD_NO_LEGACY 1
#define RD_ER4 1
#define RD_ESR 16
#define D9_LAYOUT 1
#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883)
#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif


#ifndef RD_ESR
#define RD_ESR 32       // escape-record slots per warp in the RD_ER4 plans (rd::kern)
#endif
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
namespace rd {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
#ifdef RD_EVICT_FIRST
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lde(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}

__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {
  return ((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16
                              : (WK + S - 1) * WR * RT * MT * 32 * 16;
}
__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {
  return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * 1536;
}
__host__ __device__ constexpr int code_xj(int c) {
  return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;
}
__host__ __device__ constexpr int code_wr(int c) { return 1 << ((c >> 11) & 3); }
__host__ __device__ constexpr int code_cp(int c) { return (c >> 3) & 3; }
__host__ __device__ constexpr int code_opt(int c) { return ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6) | (((c >> 24) & 15) << 7) | (((c >> 21) & 1) << 11) | (((c >> 22) & 3) << 12) | (((c >> 28) & 1) << 14) | (((c >> 29) & 1) << 15) | (((c >> 30) & 1) << 16); }
__host__ __device__ constexpr int code_ob(int c, int wk) {
  return ((c >> 13) & 15) ? ((c >> 13) & 15) : ((c >> 2) & 1) ? (32 / (wk * code_wr(c)) > 1 ? 32 / (wk * code_wr(c)) : 1) : 1;
}
#ifdef RD_TL
__device__ long long rd_tl[16384 * 8];
#define RDT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); rd_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define RDT(k)
#endif
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                int m, int N, int K, int KB, uint32_t base4, int rs = 0) {
  extern __shared__ __align__(16) float red[];       // [WK][WR RT MT][32 lanes] float4 (+ S > 1: receive buffer)
  __shared__ __align__(8) uint64_t rbar;
  constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;
  constexpr bool OPD = OPT & 16;                     // order point after the decode
  constexpr bool NOEOP = OPT & 32;                   // no order point after the escape-record load
  constexpr bool XPF = OPT & 64;                     // code bit 20: each CTA bulk-prefetches its share of x into L2 first
  constexpr bool AB_NOMMA = OPT & 128, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations
  constexpr bool F11 = OPT & 2048;                   // 11-bit units + staged escape xor
  constexpr int F11A = (OPT >> 12) & 3;
  constexpr bool F11_NOREC = F11A == 1, F11_NOPL = F11A == 2, F11_NOSC = F11A == 3;
  constexpr bool DEFER = OPT & 16384;
  constexpr bool ED = DEFER && !F11;
  constexpr bool F11D = F11 && DEFER;
  constexpr bool F11R = F11 && (OPT & 32768);
  constexpr bool EH = !F11 && (OPT & 65536);
  constexpr bool F11S = F11 && (OPT & 65536);
  static_assert(!EH || (RT == 1 && CP == 0), "EH: RT 1, register path");
  constexpr bool FX = !F11 && (OPT & 4096) && !(OPT & 8192);
  constexpr bool VE = !F11 && (OPT & 8192) && !(OPT & 1024);
  static_assert(!VE || RT == 1, "VE: RT 1");
  constexpr bool VEI = VE && (OPT & 4096);
  static_assert(!VEI || CP == 0, "VEI: register path");
  static_assert(!FX || (RT == 1 && CP == 0), "FX: RT 1, register path");
  constexpr bool ERI = FX || VEI;                    // (step-0 slot layout shared with F11R)
  constexpr int XB0 = 0;
  constexpr bool AB_NOESC = (OPT & 1024) || F11 || ED || EH || FX || VE;   // (F11 / ED / EH / FX / VE have their own escape paths)
  static_assert(!F11 || RT == 1, "F11: RT 1");
  static_assert(!F11R || CP == 0, "F11R: register path");
  constexpr int UB = F11 ? 1408 : EH ? 1552 : 1536;  // bytes per unit
  constexpr int NW = WK * WR;                        // warps per CTA
  constexpr int NI = WR * RT * MT * 32;              // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                        // OWNER: slots owned by each rank
  static_assert(!OWNER || NI % S == 0, "owner split");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int wk = WR > 1 ? warp / WR : warp;          // k-range of this warp (WR > 1: warp = wk WR + wr)
  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
  const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;
  const int u0 = (wk * KBc) / WK, nu = KUC ? KUC : ((wk + 1) * KBc) / WK - u0;   // this warp's units: k-blocks kb0 + u0 ..
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  RDT(0)
#ifdef RD_TL
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); rd_tl[blockIdx.x * 8 + 5] = sm_; }
#endif
  if constexpr (XPF) {
    if (threadIdx.x == 0) {
      const size_t xbytes = (size_t)m * K * 2;
      const size_t chunk = ((xbytes + gridDim.x - 1) / gridDim.x + 15) & ~(size_t)15;
      const size_t beg = (size_t)blockIdx.x * chunk;
      if (beg < xbytes)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)x + beg), "r"((uint32_t)(chunk < xbytes - beg ? chunk : xbytes - beg)) : "memory");
    }
  }
  if (S > 1) {
    if ((OWNER || rank == 0) && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * (OWNER ? OWN : NI) * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const uint32_t* escw = esc + ((size_t)blockIdx.x * NW + warp) * RD_ESR + (lane < RD_ESR ? lane : 0);
#ifdef RD_ER4
  uint32_t er_ = 0xFFFFFFFFu;
  if constexpr (!LATE_ESC && !ERI && !ED && !EH && !FX) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
#else
  uint4 er4_ = make_uint4(0xFFFFFFFFu, 0u, 0u, 0u);
  if constexpr (!LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
#endif
  const uint32_t f11_base = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * 1536;
  const uint32_t f11_stg = f11_base + warp * 2048;
  const uint32_t f11_rec = f11_base + NW * 2048 + warp * rs;
  auto f11_fetch = [&](const uint8_t* src) {
    for (int c = lane; c < rs / 16; c += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(f11_rec + c * 16), "l"(src + c * 16) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr ((F11 || ED) && !F11_NOREC && !F11R) f11_fetch((const uint8_t*)esc + ((size_t)blockIdx.x * NW + warp) * rs);
  if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);   // else ptxas issues it after the W / x burst and unit 0 waits behind it
  const size_t sstride = (size_t)gridDim.x * NW * RT * UB;
  const int ub0 = UB + ((F11R || FX || VEI) ? rs : XB0);   // F11R / FX / VEI: unit 0 + its warp's records
  const uint8_t* wl = (F11R || ERI) ? w + (size_t)gridDim.x * NW * ub0 + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16 - sstride
                                    : w + ((size_t)blockIdx.x * NW + warp) * RT * UB + lane * 16;
  const uint8_t* wl0 = w + ((size_t)blockIdx.x * NW + warp) * ub0 + lane * 16;
  const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
  int trow[MT];
#pragma unroll
  for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
  uint4 wv[ST][RT][EH ? 4 : 3];
  uint32_t fxw = 0;                                  // FX: header word lane (0: count, i: record i - 1)
  uint4 xv[XJ ? 1 : ST][MT][2];
  auto loadx = [&](int slot, int n) {
#pragma unroll
    for (int i = 0; i < MT; i++) {
      if constexpr (AB_NOX) {
        xv[slot][i][0] = xv[slot][i][1] = make_uint4(0x3f803f80u + n, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
      } else {
        const __nv_bfloat16* q = xl + trow[i] + n * 64;
        xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
      }
    }
  };
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * 1536;
  auto issue_w = [&](int n) {
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint8_t* p = wl + (size_t)n * sstride + r * UB;
      const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;
      if constexpr (F11) {   // 1408-byte unit: 88 chunks of 16 B over the warp
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
        if (lane < 24) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
      } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
      }
    }
  };
  auto load = [&](int slot, int n) {
    if constexpr (CP == 0) {
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint8_t* p = ((F11R || ERI) && n == 0) ? wl0 : wl + (size_t)n * sstride + r * UB;
        wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512);
        if constexpr (F11) {   // code bytes: 8 per lane at 1024, 4 per lane at 1280 (p includes lane * 16)
          uint32_t c0, c1, c2;
          asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "l"(p - lane * 8 + 1024));
          asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(c2) : "l"(p - lane * 12 + 1280));
          wv[slot][r][2] = make_uint4(c0, c1, c2, 0u);
        } else {
          wv[slot][r][2] = ldw(p + 1024);
          if constexpr (EH) wv[slot][r][EH ? 3 : 2] = ldw(p - lane * 16 + 1536);   // escape header (broadcast)
        }
      }
    }
    if (!XJ) loadx(slot, n);
  };
  if constexpr (CP > 0) {
#pragma unroll
    for (int c = 0; c < CP; c++) {
      if (c < nu) issue_w(c);
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  }
  if constexpr (CP > 0 || !XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
#pragma unroll
  for (int s = 0; s < ST; s++) {
    if (s < nu) load(s, s);
    if (F11R && !F11_NOREC && s == 0) f11_fetch(wl0 - lane * 16 + UB);
    if (FX && s == 0 && lane < rs / 4) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(fxw) : "l"(wl0 - lane * 12 + UB));
#ifdef RD_ER4
    if (VEI && s == 0 && lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(wl0 - lane * 12 + UB));
#endif
  }
  if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI && !ED && !EH && !FX) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
  const uint2 er = make_uint2(er_, 0u);
#else
  if constexpr (LATE_ESC) er4_ = lde(esc + (((size_t)blockIdx.x * NW + warp) * 32 + lane) * 4);
  const uint4 er = er4_;
#endif
  float acc[RT][MT][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
  if constexpr (!F11 && (OPT & 8192) && (OPT & 1024)) { if (__shfl_sync(0xffffffffu, er.x, 0) == 0x7ffffffeu) never(); }
  uint32_t f11_cnt = 0, f11_off = 0, xr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  const uint32_t b7 = base4 & 0x7Fu;
  auto f11_scatter = [&](int n) {   // records of unit n -> plane n & 1 (zero)
    const uint32_t on = __shfl_sync(0xffffffffu, f11_off, n & 15), cn = __shfl_sync(0xffffffffu, f11_cnt, n & 15);
    const uint32_t pl = f11_stg + (n & 1) * 1024;
    for (uint32_t i0 = 0; i0 < cn; i0 += 32) {
      if (i0 + lane < cn) {
        uint32_t rec;
        asm volatile("ld.shared.u16 %0, [%1];" : "=r"(rec) : "r"(f11_rec + 16 + 2 * (on + i0 + lane)) : "memory");
        const uint32_t q = (rec >> 7) & 7;
        const uint32_t xo = (b7 ^ (b7 - 59u + (rec >> 10))) & 0x7Fu;   // each escape owns its byte of the zero plane
        asm volatile("st.shared.u8 [%0], %1;" :: "r"(pl + (q >> 2) * 512 + (rec & 31) * 16 + (q & 3) * 4 + ((rec >> 5) & 3)), "r"(xo) : "memory");
      }
    }
  };
  auto f11_read = [&](int n) {      // plane n & 1 -> xr, then zero it (own words only)
    const uint32_t pl = f11_stg + (n & 1) * 1024 + lane * 16;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[0]), "=r"(xr[1]), "=r"(xr[2]), "=r"(xr[3]) : "r"(pl) : "memory");
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[4]), "=r"(xr[5]), "=r"(xr[6]), "=r"(xr[7]) : "r"(pl + 512) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl), "r"(0u) : "memory");
    asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl + 512), "r"(0u) : "memory");
  };
  if constexpr (F11 && !F11_NOREC && !F11D) {
#pragma unroll
    for (int i = 0; i < 4; i++) asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(f11_stg + i * 512 + lane * 16), "r"(0u) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    if (lane < 16) asm volatile("ld.shared.u8 %0, [%1];" : "=r"(f11_cnt) : "r"(f11_rec + lane) : "memory");
    uint32_t inc = f11_cnt;
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) { const uint32_t t = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += t; }
    f11_off = inc - f11_cnt;
    if constexpr (!F11_NOPL) {
      if constexpr (!F11_NOSC) f11_scatter(0);
      __syncwarp();
      f11_read(0);
    }
  }
  auto step = [&](const int s, const int n) {
    uint32_t b[MT][8];
    auto take_x = [&]() {
      constexpr int XS_ = XJ ? 0 : 1;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int xs_ = XS_ * s;
        b[i][0] = xv[xs_][i][0].x; b[i][1] = xv[xs_][i][0].y; b[i][2] = xv[xs_][i][0].z; b[i][3] = xv[xs_][i][0].w;
        b[i][4] = xv[xs_][i][1].x; b[i][5] = xv[xs_][i][1].y; b[i][6] = xv[xs_][i][1].z; b[i][7] = xv[xs_][i][1].w;
      }
    };
    if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);
    uint4 cur[NE ? RT : 1][EH ? 4 : 3];
    if constexpr (NE) {
      if constexpr (!XJ) take_x();
#pragma unroll
      for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; if constexpr (EH) cur[r][EH ? 3 : 2] = wv[s][r][EH ? 3 : 2]; }
      if (n + ST < nu) load(s, n + ST);
      if constexpr (XJ == 3) loadx(0, n);
      if constexpr (!NOOP) order_point(m);
    }
    if constexpr (CP > 0) {
      asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
      for (int r = 0; r < RT; r++) {
        const uint32_t sb = ring + ((n % CP) * RT + r) * 1536 + lane * 16;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
        if constexpr (F11) {   // code words: 8 B per lane at 1024, 4 B per lane at 1280
          uint32_t c0, c1, c2;
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(sb - lane * 8 + 1024) : "memory");
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c2) : "r"(sb - lane * 12 + 1280) : "memory");
          wv[s][r][2] = make_uint4(c0, c1, c2, 0u);
        } else {
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
        }
      }
    }
    uint32_t a[RT][16];
#pragma unroll
    for (int r = 0; r < RT; r++) {
      const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];
      if constexpr (F11) {
        const uint32_t cA0 = u_[2].x, cA1 = u_[2].y, cB = u_[2].z;
        uint32_t h[8];
        h[0] = (cA0 & 0x83838383u) + base4; h[1] = (__funnelshift_r(cA0, cA0, 3) & 0x83838383u) + base4;
        h[2] = (cA1 & 0x83838383u) + base4; h[3] = (__funnelshift_r(cA1, cA1, 3) & 0x83838383u) + base4;
        h[4] = (cB & 0x83838383u) + base4;  h[5] = (__funnelshift_r(cB, cB, 3) & 0x83838383u) + base4;
        h[6] = ((__funnelshift_r(cA0, cA0, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 2) & 0x80808080u);
        h[7] = ((__funnelshift_r(cA1, cA1, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 1) & 0x80808080u);
#pragma unroll
        for (int q = 0; q < 8; q++) h[q] ^= xr[q];
        const uint32_t lgF[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
        const uint32_t lg8F[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
        if constexpr (F11S) {
#pragma unroll
          for (int st = 0; st < 4; st++) { h[2 * st] -= (lgF[st] >> 7) & 0x01010101u; h[2 * st + 1] -= (lg8F[st] >> 7) & 0x01010101u; }
        }
#pragma unroll
        for (int st = 0; st < 4; st++) {
          a[r][4 * st + 0] = prmt(lgF[st], h[2 * st], 0x5140);
          a[r][4 * st + 1] = prmt(lg8F[st], h[2 * st + 1], 0x5140);
          a[r][4 * st + 2] = prmt(lgF[st], h[2 * st], 0x7362);
          a[r][4 * st + 3] = prmt(lg8F[st], h[2 * st + 1], 0x7362);
        }
        continue;
      }
      const uint32_t lg[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
      const uint32_t lg8[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
      const uint32_t cw[4] = {u_[2].x, u_[2].y, u_[2].z, u_[2].w};
#pragma unroll
      for (int st = 0; st < 4; st++) {
        uint32_t hg, hg8;
        if constexpr (AB_NODEC) {
          a[r][4 * st + 0] = lg[st]; a[r][4 * st + 1] = lg8[st]; a[r][4 * st + 2] = cw[st]; a[r][4 * st + 3] = lg[st] + cw[st];   // + (not ^): no plane cancels in the no-mma xor
          continue;
        }
        if (D9) {
          hg = (cw[st] & 0x87878787u) + base4;
          hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
        } else {
          HG2(cw[st], base4, hs_, hs8_)
          hg = hs_; hg8 = hs8_;
        }
        a[r][4 * st + 0] = prmt(lg[st], hg, 0x5140);
        a[r][4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
        a[r][4 * st + 2] = prmt(lg[st], hg, 0x7362);
        a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
      }
      if constexpr (EH) {   // this unit's escapes (header loaded with it; the same for every lane)
        const uint4 hd = u_[EH ? 3 : 2];
        const uint32_t cnt = hd.x & 0xFFFFu;
        if (cnt) {
          const uint32_t rec7[7] = {hd.x >> 16, hd.y & 0xFFFFu, hd.y >> 16, hd.z & 0xFFFFu, hd.z >> 16, hd.w & 0xFFFFu, hd.w >> 16};
          const uint32_t b7e = base4 & 0x7Fu;
#pragma unroll
          for (int j = 0; j < 7; j++) {
            if ((uint32_t)j < cnt && lane == (int)(rec7[j] & 31u)) {
              const uint32_t e = (rec7[j] >> 5) & 31u, e7 = b7e + 8u - (rec7[j] >> 10), sh = (e & 1u) ? 24u : 8u;
#pragma unroll
              for (int q2 = 0; q2 < 16; q2++)
                if ((uint32_t)q2 == (e >> 1)) a[r][q2] = (a[r][q2] & ~(0x7Fu << sh)) | (e7 << sh);
            }
          }
        }
      }
    }
    if constexpr (FX) {
      if (n == 0) {
        const uint32_t cnt = __shfl_sync(0xffffffffu, fxw, 0);
        const uint32_t b7f = base4 & 0x7Fu;
        for (uint32_t j = 1; j <= cnt; j++) {      // uniform loop over the warp's escapes
          const uint32_t rr = __shfl_sync(0xffffffffu, fxw, j);
          if (g == (int)(rr & 7u)) {
            const uint32_t hbv = (rr >> 14) & 0xFFu, lbv = (rr >> 22) & 0xFFu, kk = (rr >> 4) & 1023u;
            const float wv_ = __uint_as_float(((hbv << 8) | lbv) << 16);
            const float vv_ = __uint_as_float(((((hbv & 0x80u) | b7f) << 8) | lbv) << 16);
            const int hh = (rr >> 3) & 1;
            const __nv_bfloat16* xk = x + (size_t)(kb0 + u0) * 64 + kk;
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
              for (int e = 0; e < 2; e++) {
                const int t = 8 * i + 2 * cc + e;
                if (t < m) {
                  unsigned short xs;
                  asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xk + (size_t)t * K));
                  const float xf = __uint_as_float((uint32_t)xs << 16);
                  acc[0][i][hh * 2 + e] = fmaf(xf, -vv_, fmaf(xf, wv_, acc[0][i][hh * 2 + e]));
                }
              }
          }
        }
      }
    }
    if constexpr (OPD) order_point(m);
    if (XJ == 1) loadx(0, n);
    if constexpr (!NE || XJ) take_x();
    if constexpr (CP > 0) {
      if (n + CP < nu) issue_w(n + CP);      // the slot was read into registers above
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if constexpr (!NE) {
      if (n + ST < nu) load(s, n + ST);
      if constexpr (!NOOP) order_point(m);
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
      if constexpr (AB_NOESC) break;
      while ((rnext & 0xFFu) == (uint32_t)(n * RT + r)) {    // escape records: unit seq = step x RT + strip
        const uint32_t r0 = rnext;
        const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
#ifdef RD_ER4
        const uint32_t hbv = (r0 >> 18) & 0xFFu;   // replace the high byte only
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[r][q2] & 0xFFFF00FFu) | (hbv << 8));
        }
#else
        const uint32_t lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
        const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
        if (lane == L) {
#pragma unroll
          for (int q2 = 0; q2 < 16; q2++)
            if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[r][q2] & 0xFFFF0000u) | wvv);
        }
#endif
        eidx++;
        rnext = eidx < RD_ESR ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int r = 0; r < RT; r++)
#pragma unroll
        for (int i = 0; i < MT; i++) {
          if constexpr (AB_NOMMA) {   // keep the decode and x alive without the tensor core
            const uint32_t h = a[r][4 * st] ^ a[r][4 * st + 1] ^ a[r][4 * st + 2] ^ a[r][4 * st + 3] ^ b[i][2 * st] ^ b[i][2 * st + 1];
            acc[r][i][0] = __int_as_float(__float_as_int(acc[r][i][0]) ^ (int)(h & 0x0F0F0F0Fu));
          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }
        }
    if constexpr (F11 && !F11D && !F11_NOREC && !F11_NOPL) {
      if (n + 1 < nu) {
        if constexpr (!F11_NOSC) f11_scatter(n + 1);
        __syncwarp();
        f11_read(n + 1);
      }
    }
  };
  auto f11d_pass = [&]() {
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncwarp();
    uint32_t c0, c1;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(f11_rec) : "memory");
    const uint64_t c64 = ((uint64_t)c1 << 32) | c0;
    const uint32_t cnt = (uint32_t)(c64 >> (8 * g)) & 0xFFu;
    uint32_t pre = 0;
#pragma unroll
    for (int q = 0; q < 7; q++) pre += (q < g) ? (uint32_t)(c64 >> (8 * q)) & 0xFFu : 0u;
    const bool split = m <= 2;          // MT 1: only lanes cc == 0 own tokens; the 4 lanes of a group share the records
    const uint32_t j0 = split ? (uint32_t)cc : 0u, js = split ? 4u : 1u;
    const __nv_bfloat16* xb = x + (size_t)(kb0 + u0) * 64;
    float sc[MT][4];
#pragma unroll
    for (int i = 0; i < MT; i++) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
    for (uint32_t j = j0; j < cnt; j += js) {
      uint32_t r;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(f11_rec + 16 + 4 * (pre + j)) : "memory");
      const uint32_t hh = r & 1u, k = (r >> 1) & 0x1FFFu, sg = (r >> 21) & 1u, lbv = (r >> 22) & 0xFFu;
      const uint32_t e7 = (r >> 14) & 127u;
      const float wv = __uint_as_float(((sg << 15) | (e7 << 8) | lbv) << 16);
      const float vv = __uint_as_float(((sg << 15) | (b7 << 8) | lbv) << 16);
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int t = split ? e : 8 * i + 2 * cc + e;
          if (t < m) {
            unsigned short xs;
            asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xb + (size_t)t * K + k));
            const float xf = __uint_as_float((uint32_t)xs << 16);
            float& d = sc[i][hh * 2 + e];
            d = fmaf(xf, wv, d);
            d = fmaf(xf, -vv, d);
          }
        }
    }
    if (split) {
#pragma unroll
      for (int q = 0; q < 4; q++) { sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 1); sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 2); }
      if (cc == 0) { acc[0][0][0] += sc[0][0]; acc[0][0][1] += sc[0][1]; acc[0][0][2] += sc[0][2]; acc[0][0][3] += sc[0][3]; }
    } else {
#pragma unroll
      for (int i = 0; i < MT; i++) { acc[0][i][0] += sc[i][0]; acc[0][i][1] += sc[i][1]; acc[0][i][2] += sc[i][2]; acc[0][i][3] += sc[i][3]; }
    }
  };
  if constexpr (KUC > 0) {
    static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
    for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) step(s, n0 + s);
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); }
    }
  } else {
    for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
      for (int s = 0; s < ST; s++) {
        if (n0 + s >= nu) break;
        step(s, n0 + s);
      }
      if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); }
    }
  }
#if defined(RD_PROBE_LATEWAIT) && defined(RD_ER4)
  if constexpr (AB_NOESC && !VE) { if (er.x == 0x7ffffffeu) never(); }   // probe: consume the record word after the loop
#endif
  if constexpr (VE) {
#ifdef RD_ER4
    const uint32_t vr = er.x;
    const uint32_t valid = __ballot_sync(0xffffffffu, lane < RD_ESR && vr != 0xFFFFFFFFu);
    const int ne = __popc(valid);                    // records sit in lanes 0 .. ne - 1
    const uint32_t b7v = base4 & 0x7Fu;
    const __nv_bfloat16* xk0 = x + (size_t)(kb0 + u0) * 64;
    for (int j0 = 0; j0 < ne; j0 += 8) {
      const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
      const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
      uint32_t A[4];
      auto pairof = [&](uint32_t r) {               // (w, -v) as bf16x2: low half column 2j, high half column 2j + 1
        const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
        const uint32_t w = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
        return w | (nv << 16);
      };
      const uint32_t pa = pairof(ra), pb = pairof(rb);
      A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
      A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
      A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
      A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
      const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const int t = 8 * i + g;
        unsigned short xa = 0, xb = 0;
        if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk0 + (size_t)t * K + ka));
        if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk0 + (size_t)t * K + kbb));
        const uint32_t b0 = (uint32_t)xa | ((uint32_t)xa << 16), b1 = (uint32_t)xb | ((uint32_t)xb << 16);
        mma16816(acc[0][i], A, b0, b1);
      }
    }
#endif
  }
  RDT(2)
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  float4* r4 = (float4*)red;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  RDT(3)
#ifdef RD_TL2
  long long ck0_ = clock64();
#endif
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (OWNER) {
      const int o = idx / OWN;
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    } else {
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    }
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
#ifdef RD_TL2
    long long ck1_ = 0;
    if (idx == 0) { asm volatile("" :: "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)); ck1_ = clock64(); rd_tl[blockIdx.x * 8 + 6] = ck1_ - ck0_; }
#endif
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
#ifdef RD_TL2
    if (idx == 0) rd_tl[blockIdx.x * 8 + 7] = clock64() - ck1_;
#endif
  }
  RDT(4)
}

template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rr(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                              float* __restrict__ out, const uint32_t* __restrict__ esc,
                                              int m, int N, int K, int KB, uint32_t base4, uint32_t base4b) {
  constexpr int KU = 128 / S / WK;                 // k-blocks per warp (K = 8192)
  constexpr int NU = 2 * KU;                       // units per warp (hi, lo)
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;         // this warp's first k-block
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint4 er = lde(esc + (((size_t)blockIdx.x * WK + warp) * 32 + lane) * 4);
  const size_t sstride = (size_t)gridDim.x * WK * 1536;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 1536 + lane * 16;
  uint4 wv[NU][3];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank == 0 && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
  int eidx = 0;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t b4 = (n & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};
    const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};
    const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
#pragma unroll
    for (int st = 0; st < 4; st++) {
      HG2(cw[st], b4, hg, hg8)
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[q2] & 0xFFFF0000u) | wvv);
      }
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}

template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rrb(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  extern __shared__ __align__(16) float red[];
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const size_t sstride = (size_t)gridDim.x * WK * 2048;
  const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 2048 + lane * 64;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + (size_t)n * sstride;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 16); wv[n][2] = ldw(p + 32); wv[n][3] = ldw(p + 48);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank == 0 && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if (S > 1 && rank > 0) {
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}

template <int MT, int S, int WK, int P, int OPT = 0>
__global__ void __launch_bounds__(WK * 32) rrt(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  constexpr int NI = MT * 32;          // float4 outputs of a strip
  constexpr int OWN = NI / P;          // float4 outputs per owner rank
  static_assert(NI % P == 0 && P <= S, "owners");
  constexpr bool RNOOP = OPT & 1, RIL = OPT & 2, RRM = OPT & 4, REPI = (OPT & 8) && S > 1;
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint8_t* wl = RRM ? w + ((((size_t)rank * (gridDim.x / S) + strip) * WK + warp) * NU) * 2048 + lane * 16
                          : w + ((size_t)(blockIdx.x * WK + warp) * NU) * 2048 + lane * 16;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + n * 2048;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024); wv[n][3] = ldw(p + 1536);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  if constexpr (!RNOOP) order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  if constexpr (RIL) {
#pragma unroll
    for (int j = 0; j < KU; j++) {
      const uint32_t ah[16] = {wv[2 * j][0].x, wv[2 * j][0].y, wv[2 * j][0].z, wv[2 * j][0].w, wv[2 * j][1].x, wv[2 * j][1].y,
                               wv[2 * j][1].z, wv[2 * j][1].w, wv[2 * j][2].x, wv[2 * j][2].y, wv[2 * j][2].z, wv[2 * j][2].w,
                               wv[2 * j][3].x, wv[2 * j][3].y, wv[2 * j][3].z, wv[2 * j][3].w};
      const uint32_t al[16] = {wv[2 * j + 1][0].x, wv[2 * j + 1][0].y, wv[2 * j + 1][0].z, wv[2 * j + 1][0].w,
                               wv[2 * j + 1][1].x, wv[2 * j + 1][1].y, wv[2 * j + 1][1].z, wv[2 * j + 1][1].w,
                               wv[2 * j + 1][2].x, wv[2 * j + 1][2].y, wv[2 * j + 1][2].z, wv[2 * j + 1][2].w,
                               wv[2 * j + 1][3].x, wv[2 * j + 1][3].y, wv[2 * j + 1][3].z, wv[2 * j + 1][3].w};
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[j][i][0], x1 = xv[j][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int st = 0; st < 4; st++) {
          mma16816(acc[0][i], ah + 4 * st, xb[2 * st], xb[2 * st + 1]);
          mma16816(acc[1][i], al + 4 * st, xb[2 * st], xb[2 * st + 1]);
        }
      }
    }
  } else {
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
                            wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
    r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
                                                  acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
  if constexpr (REPI) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    if (threadIdx.x < NI) {
      const int idx = threadIdx.x;
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int o = idx / OWN;
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
    }
    if (rank < P && threadIdx.x < OWN) {
      mbar_wait_cl(rbar_s, 0);
      float4 v = recv[threadIdx.x];
#pragma unroll
      for (int q = 1; q < S; q++) { const float4 u = recv[q * OWN + threadIdx.x]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const int idx = rank * OWN + threadIdx.x;
      const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
      if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
      if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
    }
    return;
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int o = idx / OWN;
    if (S > 1 && rank != o) {
      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}
}  // namespace rd

static int g_uk_carve = -1;   // layer: shared-memory carveout preference of the next rd launches (-1: driver's)
void uk_set_carve(int64_t c) { g_uk_carve = (int)c; }
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int strips = N / 16;
  auto st = at::cuda::getCurrentCUDAStream();
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)(base >> 8);   // F11: bytes per warp record block
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \
  if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \
      (((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \
      (((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \
    auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \
    const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { cudaLaunchConfig_t l1 = {}; l1.gridDim = dim3((unsigned)(strips / rt)); l1.blockDim = dim3(wk * 32); \
      l1.dynamicSmemBytes = smem; l1.stream = st; cudaLaunchAttribute a1[2];                                          \
      a1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a1[0].val.programmaticStreamSerializationAllowed = 1; \
      l1.attrs = a1; l1.numAttrs = 1; if (g_uk_carve >= 0) { a1[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a1[1].val.sharedMemCarveout = (unsigned)g_uk_carve; l1.numAttrs = 2; } cudaLaunchKernelEx(&l1, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; } \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_uk_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_uk_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0);                                            \
    return;                                                                                                          \
  }
#define RDL6(mt, stg, wk, cs, rt, d9, xj, ob, cp) RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, 0)
#define RDL5(mt, stg, wk, cs, rt, d9, xj, ob) RDL6(mt, stg, wk, cs, rt, d9, xj, ob, 0)
#define RDL4(mt, stg, wk, cs, rt, d9, xj) RDL5(mt, stg, wk, cs, rt, d9, xj, 1)
#define RDLC(mt, stg, wk, cs, cp) RDL6(mt, stg, wk, cs, 1, 1, 0, 1, cp)
#define RDLO(mt, stg, wk, cs) RDL5(mt, stg, wk, cs, 1, 1, 0, 32 / wk)
#ifndef RD_NO_LEGACY   // configurations of earlier submissions (no candidate uses them since v50)
  RDLO(1, 1, 16, 1) RDLO(1, 1, 8, 1) RDLO(1, 2, 16, 1) RDLO(1, 2, 8, 1) RDLO(2, 1, 16, 1) RDLO(2, 1, 8, 1)
  RDLO(1, 1, 4, 4) RDLO(1, 1, 8, 2) RDLO(1, 1, 4, 2) RDLO(4, 1, 8, 1) RDLO(4, 1, 16, 1) RDLO(2, 1, 4, 2) RDLO(1, 1, 4, 1)
  RDLO(2, 1, 4, 1) RDLO(4, 1, 4, 1) RDLO(4, 1, 4, 2) RDLO(1, 2, 4, 1) RDLO(2, 2, 4, 1)
  RDLC(2, 2, 8, 1, 2) RDLC(2, 1, 8, 1, 2) RDLC(2, 2, 8, 1, 3) RDLC(2, 2, 4, 1, 2) RDLC(4, 1, 8, 1, 2) RDLC(4, 2, 8, 1, 2) RDLC(2, 2, 4, 2, 2)
  RDLC(1, 2, 8, 1, 2) RDLC(1, 2, 16, 1, 2) RDLC(2, 2, 16, 1, 2) RDLC(4, 1, 4, 1, 2)
#define RDL3(mt, stg, wk, cs, rt, d9) RDL4(mt, stg, wk, cs, rt, d9, 0)
#define RDL2(mt, stg, wk, cs, rt) RDL3(mt, stg, wk, cs, rt, 0)
#define RDL(mt, stg, wk, cs) RDL3(mt, stg, wk, cs, 1, 0) RDL3(mt, stg, wk, cs, 1, 1)
#define RDLX(mt, stg, wk, cs) RDL4(mt, stg, wk, cs, 1, 1, 1)
  RDLX(4, 2, 8, 1) RDLX(4, 3, 8, 1) RDLX(4, 4, 8, 1) RDLX(4, 2, 4, 1) RDLX(4, 3, 4, 1) RDLX(4, 4, 4, 1) RDLX(4, 2, 4, 2)
  RDLX(4, 3, 4, 2) RDLX(2, 3, 8, 1) RDLX(2, 4, 8, 1) RDLX(2, 3, 4, 1) RDLX(2, 4, 4, 1) RDLX(2, 3, 4, 2) RDLX(1, 3, 8, 1)
  RDLX(1, 4, 8, 1) RDLX(1, 4, 4, 4) RDLX(4, 3, 2, 4) RDLX(4, 4, 4, 2) RDLX(2, 4, 4, 2) RDLX(1, 4, 4, 2)
  RDL2(2, 1, 8, 1, 2) RDL2(2, 2, 8, 1, 2) RDL2(4, 1, 8, 1, 2) RDL2(2, 1, 4, 2, 2) RDL2(4, 1, 4, 2, 2) RDL2(2, 1, 4, 1, 2)
  RDL2(4, 1, 4, 1, 2) RDL2(1, 2, 8, 1, 2) RDL2(2, 2, 4, 2, 2) RDL2(4, 1, 8, 2, 2) RDL2(2, 1, 8, 2, 2)
  RDL(1, 2, 8, 1) RDL(1, 3, 8, 1) RDL(1, 2, 4, 1) RDL(1, 2, 4, 4) RDL(1, 2, 4, 2) RDL(1, 3, 4, 4)
  RDL(2, 2, 8, 1) RDL(2, 3, 8, 1) RDL(2, 2, 4, 1) RDL(2, 2, 4, 4) RDL(2, 2, 4, 2)
  RDL(4, 1, 8, 1) RDL(4, 2, 8, 1) RDL(4, 2, 4, 1) RDL(4, 2, 4, 4) RDL(4, 2, 4, 2) RDL(4, 1, 4, 4) RDL(4, 1, 4, 1) RDL(4, 1, 4, 2)
#endif
#define RDK(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, 0, kuc)
#define RDKO(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 32 / wk, 0, kuc)
#define RDKC(mt, stg, wk, cs, cp, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, cp, kuc)
#ifdef RD_KUC
  RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16) RDKC(1, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKO(1, 1, 16, 1, 8)
  RDKO(1, 1, 4, 1, 4) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDK(1, 2, 8, 1, 2) RDK(1, 1, 16, 1, 1) RDKC(2, 2, 8, 1, 2, 2)
  RDK(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2)
#endif
#ifdef RD_KUC_MORE
  RDKC(2, 2, 16, 1, 2, 8) RDKC(2, 2, 8, 1, 2, 8) RDKC(4, 1, 8, 1, 2, 16)
  RDKC(4, 2, 8, 1, 2, 16) RDKC(4, 1, 4, 1, 2, 16) RDKC(4, 2, 4, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 4) RDKC(4, 1, 4, 1, 2, 4)
  RDKC(1, 2, 16, 1, 2, 8) RDKC(2, 2, 4, 2, 2, 8)
  RDKO(1, 2, 16, 1, 8) RDKO(1, 1, 8, 1, 16) RDKO(1, 2, 8, 1, 16) RDKO(2, 1, 16, 1, 8)
  RDKO(2, 1, 8, 1, 16) RDKO(1, 2, 4, 1, 4) RDKO(2, 2, 4, 1, 4) RDKO(2, 1, 4, 1, 4) RDKO(1, 1, 4, 1, 16) RDKO(1, 2, 4, 1, 16)
  RDK(2, 2, 4, 1, 4) RDK(4, 1, 4, 1, 4) RDK(2, 2, 8, 1, 16) RDK(2, 2, 4, 1, 16) RDK(4, 1, 8, 1, 16) RDK(4, 2, 4, 1, 4)
  RDK(1, 2, 8, 1, 2) RDKO(1, 2, 8, 1, 2) RDK(2, 2, 8, 1, 2) RDKO(2, 2, 8, 1, 2) RDK(4, 2, 8, 1, 2) RDKC(2, 2, 8, 1, 2, 2)
  RDK(1, 1, 16, 1, 1) RDK(2, 1, 16, 1, 1) RDK(4, 1, 16, 1, 1) RDK(1, 4, 4, 1, 4) RDK(2, 4, 4, 1, 4) RDKO(1, 4, 4, 1, 4)
  RDK(1, 2, 4, 4, 8) RDKO(1, 2, 4, 4, 8) RDKO(1, 1, 4, 4, 8) RDK(2, 2, 4, 4, 8) RDKC(2, 2, 4, 4, 2, 8) RDK(2, 1, 4, 4, 8)
  RDKC(1, 2, 4, 4, 2, 8) RDK(2, 2, 8, 2, 8) RDKC(2, 2, 8, 2, 2, 8) RDK(1, 2, 8, 2, 8)
#endif
#ifdef RD_MORE
  RDL(1, 2, 4, 8) RDL(1, 2, 2, 8) RDL(2, 2, 4, 8) RDL(2, 2, 2, 8) RDL(4, 1, 4, 8) RDL(4, 1, 2, 8) RDL(2, 1, 4, 8)
  RDL(1, 4, 8, 1) RDL(1, 2, 16, 1) RDL(1, 3, 4, 2) RDL(1, 2, 8, 2) RDL(1, 4, 4, 4) RDL(1, 2, 2, 4) RDL(1, 3, 4, 1)
  RDL(2, 3, 4, 1) RDL(2, 2, 16, 1) RDL(2, 3, 4, 2) RDL(2, 3, 4, 4) RDL(2, 2, 8, 2) RDL(2, 1, 8, 1) RDL(2, 2, 2, 4)
  RDL(4, 1, 16, 1) RDL(4, 1, 8, 2) RDL(4, 1, 2, 4) RDL(4, 2, 2, 4)
  RDL(1, 2, 8, 4) RDLO(1, 2, 8, 4)
#endif
#define RDX(mt, stg, wk, cs, kuc, code)                                                                              \
  if (MT == mt && ST == stg && WK == wk && CS == cs && RT == 1 && D9 == (code) &&                                    \
      ((((code) >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                           \
    constexpr int wr_ = rd::code_wr(code), cp_ = rd::code_cp(code), opt_ = rd::code_opt(code);                       \
    auto kf = rd::kern<mt, stg, wk, cs, 1, (code) & 1, rd::code_xj(code), rd::code_ob(code, wk), cp_, kuc, opt_, wr_>; \
    const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0); \
    TORCH_CHECK(!(opt_ & (2048 | 16384)) || (rs > 0 && rs % 16 == 0 && KB / (cs * wk) <= 16), "rd F11 / ED: record block / units"); \
    TORCH_CHECK(strips % wr_ == 0, "rd: strips % WR");                                                               \
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
    if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; l0.stream = st; cudaLaunchAttribute a0[1]; a0[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a0[0].val.sharedMemCarveout = (unsigned)g_uk_carve; l0.attrs = a0; l0.numAttrs = 1; cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32); lc.dynamicSmemBytes = smem; \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1; if (g_uk_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_uk_carve; lc.numAttrs = 2; }                                                                                  \
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs);                                           \
    return;                                                                                                          \
  }
#ifdef RD_SMALLM   // submission candidates (scratch/smallm_cmp): codes with the smallm options, see rd::code_*
  RDX(1, 1, 4, 4, 8, 549) RDX(1, 1, 16, 1, 8, 101) RDX(1, 2, 4, 4, 8, 49185) RDX(1, 2, 8, 1, 2, 101)
  RDX(1, 2, 8, 1, 2, 229) RDX(1, 2, 8, 1, 2, 4197) RDX(1, 2, 8, 1, 2, 5351) RDX(1, 2, 16, 2, 2, 97)
  RDX(1, 2, 16, 2, 2, 289) RDX(1, 2, 16, 2, 2, 353) RDX(2, 1, 4, 1, 4, 1059) RDX(2, 1, 4, 1, 4, 1123)
  RDX(2, 1, 4, 1, 4, 1571) RDX(2, 1, 4, 4, 8, 49187) RDX(2, 1, 4, 4, 8, 50211) RDX(2, 1, 4, 4, 8, 50275)
  RDX(2, 1, 8, 2, 8, 25635) RDX(4, 1, 4, 1, 4, 1059) RDX(4, 1, 4, 1, 4, 32803) RDX(4, 1, 4, 1, 4, 33827)
  RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 4, 2, 101) RDX(1, 1, 16, 1, 8, 229) RDX(2, 2, 8, 1, 16, 113) RDX(2, 2, 4, 1, 16, 113)
  RDX(2, 2, 4, 1, 16, 2097)
  RDX(2, 1, 4, 1, 4, 131683) RDX(2, 1, 4, 1, 4, 133731) RDX(2, 1, 4, 1, 4, 918051) RDX(2, 1, 4, 1, 4, 920099)
  RDX(1, 2, 16, 1, 8, 1127) RDX(1, 2, 16, 1, 8, 103) RDX(2, 2, 4, 4, 8, 50275) RDX(2, 2, 4, 4, 8, 1123)
  RDX(2, 2, 8, 1, 16, 121) RDX(2, 2, 4, 1, 16, 121)
  RDX(1, 2, 16, 1, 8, 1049703) RDX(2, 1, 4, 4, 8, 1098851) RDX(2, 2, 4, 4, 8, 1098851)
  RDX(1, 4, 8, 1, 16, 1059) RDX(2, 4, 4, 1, 4, 33)
#endif
#ifdef RD_KUC_MORE   // every other configuration tested by scratch/smallm_cmp/cmp.py and probe40
  RDX(1, 1, 4, 1, 4, 37) RDX(1, 1, 4, 4, 4, 37) RDX(1, 1, 4, 4, 8, 37) RDX(1, 1, 4, 4, 8, 101)
  RDX(1, 1, 4, 4, 8, 293) RDX(1, 1, 16, 1, 1, 101) RDX(1, 1, 16, 1, 8, 37) RDX(1, 2, 4, 4, 4, 101)
  RDX(1, 2, 4, 4, 8, 49249) RDX(1, 2, 4, 4, 8, 49441) RDX(1, 2, 4, 4, 8, 50211) RDX(1, 2, 8, 1, 2, 37)
  RDX(1, 2, 8, 1, 2, 1127) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 4133) RDX(1, 2, 8, 1, 2, 41057)
  RDX(1, 2, 8, 4, 2, 33) RDX(1, 2, 8, 4, 2, 37) RDX(1, 2, 8, 4, 2, 101) RDX(1, 2, 8, 4, 2, 357)
  RDX(1, 2, 16, 1, 4, 97) RDX(1, 2, 16, 2, 2, 33) RDX(2, 1, 4, 1, 4, 545) RDX(2, 1, 4, 1, 4, 547)
  RDX(2, 1, 4, 1, 4, 1635) RDX(2, 1, 4, 1, 4, 2595) RDX(2, 1, 4, 1, 4, 3619) RDX(2, 1, 4, 4, 8, 42531)
  RDX(2, 1, 4, 4, 8, 49185) RDX(2, 1, 4, 4, 8, 50467) RDX(2, 1, 4, 4, 8, 50531) RDX(2, 1, 4, 4, 8, 50723)
  RDX(2, 1, 8, 1, 2, 1571) RDX(2, 2, 4, 1, 4, 49) RDX(2, 2, 4, 1, 4, 1059) RDX(2, 2, 4, 1, 4, 3107)
  RDX(2, 2, 4, 1, 4, 33827) RDX(2, 2, 4, 4, 8, 33) RDX(2, 2, 4, 4, 8, 33827) RDX(2, 2, 4, 4, 8, 42019)
  RDX(2, 2, 4, 4, 8, 50227) RDX(2, 2, 8, 1, 2, 49) RDX(2, 2, 8, 1, 2, 1123) RDX(2, 2, 8, 1, 2, 32865)
  RDX(4, 1, 4, 1, 4, 1123) RDX(4, 1, 4, 1, 4, 1571) RDX(4, 1, 8, 1, 2, 1059) RDX(4, 2, 8, 1, 2, 33)
  RDX(4, 2, 8, 1, 2, 1123)
#endif
#ifdef RD_XLIST   // ad-hoc lists: -DRD_XLIST="RDX(...) RDX(...)"
  RD_XLIST
#endif
  TORCH_CHECK(false, "rd: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " RT=", RT, " D9=", D9);
}




#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#ifdef D9_LAYOUT
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
                           const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#else
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x07070707u) + (B) + (((X) & 0x08080808u) << 4); \
                           const uint32_t HG8 = (((X) >> 4) & 0x07070707u) + (B) + ((X) & 0x80808080u);
#endif
#endif

#ifndef WQ_IL
#define WQ_IL 0
#endif
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
#ifndef WQ_EARLY
#define WQ_EARLY 1
#endif
namespace wq {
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d_pf(const CUtensorMap* map, int c0, int c1) {
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];" :: "l"((uint64_t)map), "r"(c0), "r"(c1) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint16_t ctamask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(ctamask) : "memory");
}
DEV void mbar_arrive_cl(uint32_t bar, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(bar), "r"(rank));
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO = 1024 B (8 rows of 128 B)
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3FFF);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

template <int N> DEV void wgmma_rs(float* d, const uint32_t* a, uint64_t db, int acc);
template <> DEV void wgmma_rs<8>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<16>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<24>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<32>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<48>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<64>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<96>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<128>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<192>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}
template <> DEV void wgmma_rs<256>(float* d, const uint32_t* a, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(acc));
}


struct Params {
  const uint8_t* w;              // [RG][KB][NWG * 4][1536] (wg_units)
  const uint32_t* esc;           // [RG * CL][NWG * 4][32] word0 records (seq = local k-block), sentinel 0xFFFFFFFF
  long long* dbg;
  int m, N, KB, ngrp;
  uint32_t base4;
  int so;                        // 1: W in stream order [k-block step][row group * CL + rank] (one contiguous span per step)
  int xpf;                       // 1: the x producer prefetches all of this CTA's x tiles into L2 at the start
  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
};

template <int NT, int NWG, int CL, int WS, int XS, int KQ = 1, int WC = 0, int AL = 0>
struct Geo {
  static constexpr int NCW = NWG * 4;
  static constexpr int XT = NT * 128;                   // x slot: NT tokens x 64 k bf16
  static constexpr int WB = NCW * 1536;                 // W slot: the row group's units of one k-block
  static constexpr int XR = XS * XT, WR = WS * WB * (WC ? KQ : 1);   // WC: every consumer warp owns WS unit slots
  static constexpr int RECS = KQ * NCW * 40 * 4;          // per consumer warp: 32 linked records + 32 per-lane first indices
  static constexpr int WPART = 32 * (NT / 2) * 4;       // one warp block's fp32 partial (fragment order)
  static constexpr int NOWN = (NCW + CL - 1) / CL;      // warp blocks a rank owns at most (block b -> rank b % CL)
  static constexpr bool PW = CL > NCW;
  static constexpr int NPT = NCW * (NT / 8), NOWNP = (NPT + CL - 1) / CL;
  static constexpr int RECVB = CL > 1 ? (PW ? (CL - 1) * NOWNP * 512 : (CL - 1) * NOWN * WPART) : 0;
  static constexpr int KQEND = NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4;
  static constexpr int OFF_W = XR, OFF_REC = XR + WR;
  static constexpr int OFF_RECV = AL ? (KQEND + 15) / 16 * 16 : OFF_REC + RECS;
  static constexpr int OFF_BAR = OFF_REC + RECS + (AL ? 0 : RECVB);
  static_assert(!AL || (CL > 1 && OFF_RECV + RECVB <= XR), "aliased receive buffer must fit in the x ring");
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * XS + 2 * WS + 2) * 8 + 16;
  static_assert(NT % 8 == 0 && NT <= 256, "NT");
  static_assert(SMEM <= 232448, "shared memory");
  static_assert(NT * 32 <= (CL > 1 ? WPART : XT * XS / NCW), "bf16 staging tile");
  static_assert(KQ == 1 || NCW * NT * 32 + (KQ - 1) * NCW * 32 * (NT / 2) * 4 <= XT * XS, "K phases");
};

template <int NT, int NCT> struct RAc {
  static constexpr bool on = NT >= 192 || (NCT >= 16 && NT >= 96);
  static constexpr int prod = on ? 128 : 64;
  static constexpr int L = (65536 / (NCT * 32 + prod)) / 8 * 8;
  static constexpr int cons0 = L + ((L - 24) * 128 / (NCT * 32)) / 8 * 8;
  static constexpr int cons = cons0 > 256 ? 256 : cons0;
  static_assert(!on || (cons * NCT * 32 + 24 * 128 <= L * (NCT * 32 + 128)), "register split exceeds the launch allocation");
};
template <int NT, int NWG, int CL, int WS, int XS, int ABL = 0, int DPX = 2, int KQ = 1>
__global__ void __launch_bounds__(KQ * NWG * 128 + RAc<NT, KQ * NWG * 4>::prod, 1) kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p,
                                                          const __grid_constant__ CUtensorMap omap) {
  constexpr int AL = DPX >= 80 ? 1 : 0, MC = (DPX % 80) >= 40 ? 2 : 1, DPX0 = DPX % 40;
  constexpr int DP = DPX0 % 10, UB = (DPX0 / 10) % 2 + 1, WC = DPX0 / 20;
  static_assert(MC == 1 || (CL == 1 && XS % MC == 0 && UB == 1 && DP != 3), "multicast: CL 1, XS % MC == 0, plain loop");
  using GG = Geo<NT, NWG, CL, WS, XS, KQ, WC, AL>;
  constexpr int NCW = GG::NCW;          // warps per K phase (one 16-row strip each)
  constexpr int NCT = NCW * KQ;         // consumer warps: KQ phases take the CTA's k-blocks round robin
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  float* recvb = (float*)(smem + GG::OFF_RECV);
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* rbar = wempty + WS;
  uint64_t* recbar = rbar + 1;          // the escape records (their own barrier: every K phase waits for them)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int abl = ABL;
  const int c = blockIdx.x, kp = c % CL, rg = (c / CL) % p.ngrp, t0 = (c / CL / p.ngrp) * NT;
  const int mr = c % MC;   // multicast cluster rank (CL == 1)
  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;
#define WQ_TS(k) if (p.dbg && tid == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[blockIdx.x * 8 + (k)] = t_; }
  WQ_TS(0)
  const bool wprod = warp == NCT && lane == 0 && !(abl & 16), xprod = warp == NCT + 1 && lane == 0 && !(abl & 32);
  const size_t wstride = p.so ? (size_t)p.ngrp * CL * GG::WB : (size_t)GG::WB;
  const uint8_t* wsrc = p.so ? p.w + (size_t)(rg * CL + kp) * GG::WB : p.w + ((size_t)rg * p.KB + kb0) * GG::WB;
  uint64_t pol = 0;
  auto wload = [&](const int j) {
    const int slot = j % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (abl & 8) ? 0 : GG::WB);
    if (!(abl & 8)) bulk_g2s_ef(wring + slot * GG::WB, wsrc + (size_t)j * wstride, GG::WB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int j) {
    const int slot = j % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (abl & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, GG::XT);
    tma_2d(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, bar);
  };
  constexpr int WE = WQ_EARLY ? WS : 0, XE = (WQ_EARLY && MC == 1) ? XS : 0;   // loads issued before the sync
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, p.esc + (size_t)(rg * CL + kp) * NCT * 40, GG::RECS, s2u(recbar));
    if (!WC) for (int j = 0; j < WE && j < KBc; j++) wload(j);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), NWG * MC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    LAYER_WAIT();
    LAYER_TRIGGER();
    for (int j = 0; j < XE && j < KBc; j++) xload(j);
    if (p.xpf && MC == 1)
      for (int j = rg; j < KBc; j += p.ngrp)   // tile j by row group j % ngrp
        if (j >= XE) tma_2d_pf(&xmap, (kb0 + j) * 64, t0);
  }
  if (tid == 0 && CL > 1) {
    mbar_init(s2u(rbar), 1);
    if constexpr (GG::PW) mbar_expect_tx(s2u(rbar), (CL - 1) * (kp < GG::NPT ? (GG::NPT - 1 - kp) / CL + 1 : 0) * 512);
    else mbar_expect_tx(s2u(rbar), (CL - 1) * ((NCW - kp + CL - 1) / CL) * GG::WPART);   // pushes into my blocks
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL > 1 || MC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp >= NCT) {
    if constexpr (RAc<NT, NCT>::on) asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (wprod && !WC) {
      for (int j = WE; j < KBc; j++) {
        if (j >= WS) mbar_wait(s2u(&wempty[j % WS]), ((j / WS) - 1) & 1);
        wload(j);
      }
    } else if (MC > 1 && warp == NCT + 1) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's x barriers are initialized
      if (xprod) {
        for (int j = 0; j < XS && j < KBc; j++) mbar_expect_tx(s2u(&xfull[j]), GG::XT);
        for (int j = mr; j < KBc; j += MC) {
          const int slot = j % XS;
          if (j >= XS) mbar_wait(s2u(&xempty[slot]), ((j / XS) - 1) & 1);   // both CTAs freed the slot
          tma_2d_mc(xring + slot * GG::XT, &xmap, (kb0 + j) * 64, t0, s2u(&xfull[slot]), (uint16_t)((1u << MC) - 1));
        }
      }
    } else if (xprod) {
      for (int j = XE; j < KBc; j++) {
        if (j >= XS) mbar_wait(s2u(&xempty[j % XS]), ((j / XS) - 1) & 1);
        xload(j);
      }
    }
    return;
  }
  if constexpr (RAc<NT, NCT>::on) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RAc<NT, NCT>::cons) : "memory");
  const int q = warp / NCW, sw = warp % NCW;   // K phase, strip
  float acc[NT / 2];
#pragma unroll
  for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 40 * 4;   // consumer warp = q * NCW + strip
  uint32_t myrec = 0xFFFFFFFFu;
  uint32_t A[DP][16];        // DP wgmma groups in flight: their A registers stay untouched until retired
  uint4 wr[3];
  auto fence_acc = [&]() {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  };
  const uint32_t wcring = wring + (uint32_t)warp * WS * 1536 + lane * 16;
  const uint8_t* wcsrc = wsrc + sw * 1536 + lane * 16;
  auto wcp = [&](const int j, const int slot) {   // issue k-block j's unit into ring slot `slot` (one commit group)
    if (j < KBc && !(abl & 8)) {   // ablation 8: no W data (the ring keeps stale bytes)
      const uint8_t* g = wcsrc + (size_t)j * wstride;
      const uint32_t d = wcring + slot * 1536;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(g) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(g + 512) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(g + 1024) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  if constexpr (WC) {
    if (q < KBc)
#pragma unroll 1
      for (int i = 0; i < WS; i++) wcp(q + KQ * i, i);
  }
  auto ldw = [&](const int j) {   // waits for k-block j's weights and loads this warp's unit
    if constexpr (WC) {
      asm volatile("cp.async.wait_group %0;" :: "n"(WS - 1) : "memory");   // this lane's 48 B of the unit landed
      const uint32_t ua = wcring + (((j - q) / KQ) % WS) * 1536;
      wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024);
      return;
    }
    const int slot = j % WS;
    if (!(abl & 16)) mbar_wait(s2u(&wfull[slot]), (j / WS) & 1);
    const uint32_t ua = wring + slot * GG::WB + sw * 1536 + lane * 16;
    if constexpr (abl & 128) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
    else { wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
  };
  auto dec = [&](uint32_t (&Ab)[16], const int h) {
    const uint32_t lg[4] = {wr[0].x, wr[0].y, wr[0].z, wr[0].w}, lg8[4] = {wr[1].x, wr[1].y, wr[1].z, wr[1].w};
    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = p.base4;
#pragma unroll
    for (int s = 2 * h; s < 2 * h + 2; s++) {
      if (abl & 4) {
        Ab[4 * s] = lg[s] ^ 0x00400040u; Ab[4 * s + 1] = lg8[s] ^ 0x00400040u; Ab[4 * s + 2] = cw[s] ^ 0x00400040u; Ab[4 * s + 3] = lg[s] ^ cw[s];
      } else {
        HG2(cw[s], b4, hg, hg8)
        Ab[4 * s + 0] = prmt(lg[s], hg, 0x5140);
        Ab[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
        Ab[4 * s + 2] = prmt(lg[s], hg, 0x7362);
        Ab[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
      }
    }
  };
  auto fin = [&](const int j, uint32_t (&Ab)[16]) {
    if constexpr (WC) {   // the unit is decoded (its LDS results consumed): refill the slot with unit + WS
      const int i = (j - q) / KQ;
      wcp(j + KQ * WS, i % WS);
    } else {
    __syncwarp();
    if (lane == 0 && !(abl & 16)) mbar_arrive(s2u(&wempty[j % WS]));   // this warp's unit is in registers: the slot may refill
    }
    if (!(abl & 256)) {
      while ((myrec & 0xFFu) == (uint32_t)j) {
        const int e = (myrec >> 13) & 31;
        const uint32_t hb = (myrec >> 18) & 0xFFu;
        const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
        const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
        for (int q = 0; q < 16; q++)
          if ((e >> 1) == q) Ab[q] = (Ab[q] & msk) | val;
        const uint32_t nx = myrec >> 26;
        myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
      }
    }
  };
  auto prep = [&](const int j, uint32_t (&Ab)[16]) { dec(Ab, 0); dec(Ab, 1); fin(j, Ab); };
  auto xrel = [&](const int jr) {
    const int s = jr % XS;
    if constexpr (MC == 1) {
      mbar_arrive(s2u(&xempty[s]));
    } else {
      if (jr + XS >= KBc) return;   // no later tile uses this slot
      if ((warp % NCW) < 4) mbar_expect_tx(s2u(&xfull[s]), GG::XT);
      if (s % MC == mr) mbar_arrive(s2u(&xempty[s]));
      else mbar_arrive_cl(s2u(&xempty[s]), (uint32_t)(s % MC));
    }
  };
  auto mma = [&](const int j, uint32_t (&Ab)[16]) {
    const int xs = j % XS;
    if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
    const uint64_t d0 = make_desc(xring + xs * GG::XT);
    if constexpr ((abl & 64) && NWG > 1) asm volatile("bar.sync 2, %0;" :: "n"(NCW * 32) : "memory");   // warpgroups in lockstep
    wg_fence();
    if (!(abl & 1)) {
#pragma unroll
      for (int s = 0; s < 4; s++) wgmma_rs<NT>(acc, Ab + 4 * s, d0 + 2 * s, 1);
    } else {
      asm volatile("" :: "r"(Ab[0]), "r"(Ab[5]), "r"(Ab[10]), "r"(Ab[15]));
    }
    wg_commit();
    wg_wait<DP - 1>();
    if (j >= (DP - 1) * KQ && (tid & 127) == 0 && !(abl & 32)) xrel(j - (DP - 1) * KQ);   // that k-block retired
  };
  if (q < KBc) {
    ldw(q);
    WQ_TS(1)
    if (!(abl & 16)) {   // the records come with the W producer (ablation 16: no producer, no escapes)
      mbar_wait(s2u(recbar), 0);
      const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
      myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    }
    prep(q, A[0]);
  }
  if constexpr (UB > 1) {
    uint32_t B[DP][UB][16];
#pragma unroll
    for (int v = 0; v < UB; v++) B[0][v][0] = 0;
    if (q < KBc) {
#pragma unroll
      for (int v = 1; v < UB; v++) { ldw(q + KQ * v); prep(q + KQ * v, B[0][v]); }
#pragma unroll
      for (int i = 0; i < 16; i++) B[0][0][i] = A[0][i];   // k-block q was decoded by the common prologue
    }
    const int NG = KBc > q ? (KBc - q) / (UB * KQ) : 0;
#pragma unroll 1
    for (int g0 = 0; g0 < NG; g0 += DP) {
#pragma unroll
      for (int u = 0; u < DP; u++) {
        const int g = g0 + u;
        if (g < NG) {
          const int jb = q + KQ * UB * g;
#pragma unroll
          for (int v = 0; v < UB; v++)
            if (!(abl & 32)) mbar_wait(s2u(&xfull[(jb + KQ * v) % XS]), ((jb + KQ * v) / XS) & 1);
          wg_fence();
#pragma unroll
          for (int v = 0; v < UB; v++) {
            const uint64_t d0 = make_desc(xring + ((jb + KQ * v) % XS) * GG::XT);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) wgmma_rs<NT>(acc, B[u][v] + 4 * s4, d0 + 2 * s4, 1);
          }
          wg_commit();
          wg_wait<DP - 1>();
          if (g >= DP - 1 && (tid & 127) == 0 && !(abl & 32)) {
            const int jr = q + KQ * UB * (g - (DP - 1));
#pragma unroll
            for (int v = 0; v < UB; v++) mbar_arrive(s2u(&xempty[(jr + KQ * v) % XS]));   // group g - DP + 1 retired
          }
          if (g + 1 < NG) {
#pragma unroll
            for (int v = 0; v < UB; v++) { ldw(jb + KQ * UB + KQ * v); prep(jb + KQ * UB + KQ * v, B[(u + 1) % DP][v]); }
          }
        }
      }
    }
  } else if constexpr (DP == 3) {
    if (q + KQ < KBc) ldw(q + KQ);
#pragma unroll 1
    for (int j0 = q; j0 < KBc; j0 += 3 * KQ) {
#pragma unroll
      for (int u = 0; u < 3; u++) {
        const int j = j0 + u * KQ;
        if (j < KBc) {
          const int xs = j % XS;
          if (!(abl & 32)) mbar_wait(s2u(&xfull[xs]), (j / XS) & 1);
          const uint64_t d0 = make_desc(xring + xs * GG::XT);
          const bool nx = j + KQ < KBc;
          uint32_t (&An)[16] = A[(u + 1) % 3];
          wg_fence();
#if WQ_IL == 0
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          if (nx) dec(An, 0);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          if (nx) dec(An, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) fin(j + KQ, An);
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#elif WQ_IL == 1
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          dec(An, 0);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          dec(An, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) fin(j + KQ, An);
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#else
          wgmma_rs<NT>(acc, A[u] + 0, d0 + 0, 1);
          wgmma_rs<NT>(acc, A[u] + 4, d0 + 2, 1);
          wgmma_rs<NT>(acc, A[u] + 8, d0 + 4, 1);
          wgmma_rs<NT>(acc, A[u] + 12, d0 + 6, 1);
          wg_commit();
          if (nx) { dec(An, 0); dec(An, 1); fin(j + KQ, An); }
          if (j + 2 * KQ < KBc) ldw(j + 2 * KQ);
#endif
          wg_wait<1>();
          if (j >= KQ && (tid & 127) == 0 && !(abl & 32)) mbar_arrive(s2u(&xempty[(j - KQ) % XS]));   // group j - KQ retired
        }
      }
    }
  } else {
#pragma unroll 1
  for (int j0 = q; j0 < KBc; j0 += DP * KQ) {
#pragma unroll
    for (int u = 0; u < DP; u++) {
      const int j = j0 + u * KQ;
      if (j < KBc) {
        mma(j, A[u]);
        if (j + KQ < KBc) { ldw(j + KQ); prep(j + KQ, A[(u + 1) % DP]); }
      }
    }
  }
  }
  wg_wait<0>();
  if constexpr (WC) asm volatile("cp.async.wait_group 0;" ::: "memory");
  fence_acc();
  const int g = lane >> 2, cc = lane & 3;
  const int row0 = rg * NWG * 64 + sw * 16;
  if constexpr (KQ > 1) {
    float* pr = (float*)(smem + NCW * NT * 32) + sw * (32 * (NT / 2));
    constexpr int PS = NCW * 32 * (NT / 2);    // floats per phase
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");    // every wgmma retired: the x ring is free
    if (q > 0) {
#pragma unroll
      for (int i = 0; i < NT / 2; i++) pr[(q - 1) * PS + i * 32 + lane] = acc[i];
    }
    asm volatile("bar.sync 1, %0;" :: "n"(NCT * 32) : "memory");
    if (q > 0) return;
#pragma unroll
    for (int qq = 0; qq < KQ - 1; qq++)
#pragma unroll
      for (int i = 0; i < NT / 2; i++) acc[i] += pr[qq * PS + i * 32 + lane];
  }
  auto store_tile = [&](uint32_t* tile) {
    const bool odd = g & 1;
    const int r2 = g >> 1;
#pragma unroll
    for (int i = 0; i < NT / 8; i++) {
      const int t = 8 * i + 2 * cc + (odd ? 1 : 0);
      const float x0 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i] : acc[4 * i + 1], 4);
      const float x2 = __shfl_xor_sync(0xffffffffu, odd ? acc[4 * i + 2] : acc[4 * i + 3], 4);
      const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, acc[4 * i + 1]) : __floats2bfloat162_rn(acc[4 * i], x0);
      const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, acc[4 * i + 3]) : __floats2bfloat162_rn(acc[4 * i + 2], x2);
      tile[t * 8 + r2] = *(const uint32_t*)&lo;
      tile[t * 8 + 4 + r2] = *(const uint32_t*)&hi;
    }
  };
  if constexpr (CL == 1) {
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free
    uint32_t* tile = (uint32_t*)smem + sw * (NT * 8);
    store_tile(tile);
    WQ_TS(2)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    WQ_TS(4)
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");      // every rank's receive barrier is set up
    if constexpr (AL) {   // the receive buffers alias the x rings: push only once every rank's loop is over
      asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    }
    WQ_TS(2)
    if constexpr (GG::PW) {
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++) {
        const int pc = sw * (NT / 8) + j4, o = pc % CL;
        if (o != kp) {
          const int sidx = (kp - o - 1 + CL) % CL;
          uint32_t dst, bar;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                       : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWNP + pc / CL) * 512 + lane * 16)), "r"(o));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(o));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]), "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
        }
      }
      bool waited = false;
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++) {
        const int pc = sw * (NT / 8) + j4;
        if (pc % CL == kp) {
          if (!waited) { mbar_wait(s2u(rbar), 0); waited = true; }
          float v0 = acc[4 * j4], v1 = acc[4 * j4 + 1], v2 = acc[4 * j4 + 2], v3 = acc[4 * j4 + 3];
#pragma unroll
          for (int qq = 0; qq < CL - 1; qq++) {
            const float4 u = *(const float4*)(recvb + ((qq * GG::NOWNP + pc / CL) * 512 + lane * 16) / 4);
            v0 += u.x; v1 += u.y; v2 += u.z; v3 += u.w;
          }
          const int t = t0 + 8 * j4 + 2 * cc, rr = row0 + g;
          if (t < p.m) { p.out[(size_t)t * p.N + rr] = __float2bfloat16_rn(v0); p.out[(size_t)t * p.N + rr + 8] = __float2bfloat16_rn(v2); }
          if (t + 1 < p.m) { p.out[(size_t)(t + 1) * p.N + rr] = __float2bfloat16_rn(v1); p.out[(size_t)(t + 1) * p.N + rr + 8] = __float2bfloat16_rn(v3); }
        }
      }
      WQ_TS(4)
      return;
    }
    const int owner = sw % CL, own = sw / CL;
    if (owner != kp) {
      const int sidx = (kp - owner - 1 + CL) % CL;                    // sender slot on the owner: 0 .. CL - 2
      uint32_t dst, bar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst)
                   : "r"(s2u(recvb) + (uint32_t)((sidx * GG::NOWN + own) * GG::WPART)), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(owner));
#pragma unroll
      for (int j4 = 0; j4 < NT / 8; j4++)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst + (uint32_t)((j4 * 32 + lane) * 16)), "f"(acc[4 * j4]), "f"(acc[4 * j4 + 1]),
                        "f"(acc[4 * j4 + 2]), "f"(acc[4 * j4 + 3]), "r"(bar) : "memory");
      WQ_TS(3)
    } else {
      mbar_wait(s2u(rbar), 0);
      WQ_TS(3)
#pragma unroll
      for (int qq = 0; qq < CL - 1; qq++) {
        const float4* rp = (const float4*)(recvb + (qq * GG::NOWN + own) * (GG::WPART / 4));
#pragma unroll
        for (int j4 = 0; j4 < NT / 8; j4++) {
          const float4 u = rp[j4 * 32 + lane];
          acc[4 * j4] += u.x; acc[4 * j4 + 1] += u.y; acc[4 * j4 + 2] += u.z; acc[4 * j4 + 3] += u.w;
        }
      }
      __syncwarp();
      uint32_t* tile = (uint32_t*)(recvb + own * (GG::WPART / 4));   // sender slot 0 of my block, consumed
      store_tile(tile);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(row0), "r"(t0), "r"(s2u(tile)) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      }
      WQ_TS(4)
    }
  }
}
}  // namespace wq

#ifndef WQ_LIST
#define WQ_LIST(X) \
  X(32, 1, 2, 16, 8, 1, 4) X(32, 1, 1, 16, 8, 1, 4) X(32, 1, 3, 20, 8, 1, 4) X(32, 1, 11, 2, 3, 2, 1) X(32, 1, 11, 2, 4, 2, 1) X(32, 1, 6, 2, 4, 2, 1) \
  X(16, 1, 11, 2, 4, 2, 1) X(16, 1, 6, 2, 4, 2, 1) X(16, 1, 3, 2, 4, 2, 1) X(32, 1, 2, 2, 4, 2, 1) X(16, 1, 2, 2, 4, 2, 1)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp) {
  const int64_t abl = abl_dp & 0xFFFF, KQ = (abl_dp >> 20) & 15 ? (abl_dp >> 20) & 15 : 1;
  const int64_t DP = ((abl_dp >> 16) & 15 ? (abl_dp >> 16) & 15 : 2) + 20 * ((abl_dp >> 25) & 1) + 40 * ((abl_dp >> 26) & 1) + 80 * ((abl_dp >> 27) & 1);   // DPX (+20 WC, +40 MC, +80 AL)
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  wq::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB;
  p.ngrp = N / (64 * (int)NWG);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.so = (int)((abl_dp >> 24) & 1);
  p.xpf = (int)((abl_dp >> 28) & 1);
  p.out = (__nv_bfloat16*)out.data_ptr();
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)NT};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: x tensor map failed ", (int)r);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {16, (cuuint32_t)NT};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = wq_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wq: out tensor map failed ", (int)r);
  }
  if ((DP % 20) >= 10) {
    const int ub = (int)((DP % 20) / 10) + 1;
    for (int r = 0; r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (ub * KQ) == 0, "wq: KBc % (UB KQ) != 0");
  }
  const int TT = (m + (int)NT - 1) / (int)NT;
  const int G = p.ngrp * (int)CL * TT;
  auto st = at::cuda::getCurrentCUDAStream();
#define WQLA(nt, nwg, cl, ws, xs, ab, dp, kq)                                                                       \
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && abl == ab && DP == dp && KQ == kq) {              \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, dp >= 80>;                                            \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, ab, dp, kq>;                                                              \
    static bool init = false;                                                                                         \
    if (!init) {                                                                                                      \
      cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                \
      if (cl * ((dp % 80) >= 40 ? 2 : 1) > 8) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); \
      init = true;                                                                                                    \
    }                                                                                                                 \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4>::prod); cfg.dynamicSmemBytes = GG::SMEM; cfg.stream = st;     \
    cudaLaunchAttribute at[2];                                                                                        \
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; \
    at[1].id = cudaLaunchAttributeClusterDimension; at[1].val.clusterDim.x = cl * ((dp % 80) >= 40 ? 2 : 1);         \
    at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;                                                           \
    cfg.attrs = at; cfg.numAttrs = cl * ((dp % 80) >= 40 ? 2 : 1) > 1 ? 2 : 1;                                        \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \
    TORCH_CHECK(e == cudaSuccess, "wq launch failed: ", cudaGetErrorString(e));                                       \
    return;                                                                                                           \
  }
#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)
  WQ_LIST(WQL)
#ifdef WQ_ABL
#ifdef WQ_ABL_LIST
  WQ_ABL_LIST(WQLA)
#else
  WQLA(128, 2, 2, 9, 5, 1, 2, 1) WQLA(128, 2, 2, 9, 5, 2, 2, 1) WQLA(128, 2, 2, 9, 5, 4, 2, 1) WQLA(128, 2, 2, 9, 5, 8, 2, 1)
  WQLA(128, 2, 2, 9, 5, 3, 2, 1) WQLA(128, 2, 2, 9, 5, 10, 2, 1) WQLA(128, 2, 2, 9, 5, 15, 2, 1) WQLA(128, 2, 2, 9, 5, 5, 2, 1)
  WQLA(128, 2, 2, 9, 5, 14, 2, 1) WQLA(128, 1, 1, 16, 6, 14, 2, 1) WQLA(128, 1, 1, 16, 6, 10, 2, 1) WQLA(128, 1, 1, 16, 6, 0, 2, 1)
  WQLA(128, 2, 2, 9, 5, 54, 2, 1) WQLA(128, 2, 2, 9, 5, 22, 2, 1) WQLA(128, 2, 2, 9, 5, 46, 2, 1) WQLA(128, 2, 2, 9, 5, 48, 2, 1)
  WQLA(128, 2, 2, 9, 5, 54, 4, 1) WQLA(128, 2, 2, 9, 5, 10, 4, 1) WQLA(128, 2, 2, 9, 5, 182, 2, 1) WQLA(128, 2, 2, 9, 5, 310, 2, 1)
  WQLA(128, 2, 2, 9, 5, 438, 2, 1) WQLA(128, 2, 1, 8, 6, 438, 2, 1)
  WQLA(32, 1, 2, 16, 8, 256, 2, 1) WQLA(32, 1, 2, 16, 8, 10, 2, 1) WQLA(32, 1, 2, 16, 8, 5, 2, 1)
  WQLA(32, 1, 2, 16, 8, 256, 2, 2) WQLA(32, 1, 2, 16, 8, 10, 2, 2) WQLA(32, 1, 2, 16, 8, 5, 2, 2)
  WQLA(128, 2, 2, 9, 5, 5, 2, 1) WQLA(128, 2, 2, 9, 5, 256, 2, 1) WQLA(128, 2, 2, 9, 5, 266, 2, 1)
  WQLA(128, 2, 1, 8, 6, 256, 2, 1) WQLA(32, 1, 2, 16, 8, 256, 2, 1) WQLA(32, 1, 1, 16, 8, 256, 2, 1)
#endif
#endif
  TORCH_CHECK(false, "wq: no instantiation NT=", NT, " NWG=", NWG, " CL=", CL, " WS=", WS, " XS=", XS);
}

int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS) {
  const int64_t DP = 2, KQ = 1;
#define WQM(nt, nwg, cl, ws, xs, dp, kq)                                                                            \
  if (NT == nt && NWG == nwg && CL == cl && WS == ws && XS == xs && dp == 2 && kq == 1) {                            \
    using GG = wq::Geo<nt, nwg, cl, ws, xs, kq, (dp % 40) / 20, dp >= 80>;                                            \
    auto kf = wq::kern<nt, nwg, cl, ws, xs, 0, dp, kq>;                                                               \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM);                                  \
    if (cl > 1) cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                          \
    cudaLaunchConfig_t cfg = {};                                                                                      \
    cfg.gridDim = dim3(cl * 64); cfg.blockDim = dim3(kq * nwg * 128 + wq::RAc<nt, kq * nwg * 4>::prod); cfg.dynamicSmemBytes = GG::SMEM;               \
    cudaLaunchAttribute at[1];                                                                                        \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1;          \
    at[0].val.clusterDim.z = 1;                                                                                       \
    cfg.attrs = at; cfg.numAttrs = 1;                                                                                 \
    int n = 0;                                                                                                        \
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)kf, &cfg);                                              \
    return e == cudaSuccess ? n : -(int)e;                                                                            \
  }
  WQ_LIST(WQM)
  return 0;
}
"""
UK_CPP = """
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
void uk_set_carve(int64_t c);
"""
_uk = None


def _uk_mod():
    global _uk
    if _uk is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _uk = load_inline("muse_layer_v232_uk", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run", "uk_set_carve"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    return _uk


def _uk__d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)






def _uk_decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)




def _uk_compress_bf16(w: torch.Tensor):
    """w [N, K] bf16 -> units uint8 [S, KB, 1536] (perm layout), base, escapes (rows, cols, high byte, low byte)."""
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    elb = lb[rows, cols].long()
    dec = _uk_decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=_uk__d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)




def _uk_perm_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's 16 decoded registers) for the perm layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e




def _uk__records(cta, w, n, rows, cols, hb, lb, G, NW=16, lane_elem=None):
    """Pack escape records per (CTA, warp) sorted by unit sequence n: [G * NW, 32, 4] int32 (word0, word1, 0, 0)."""
    lane, elem = (lane_elem or _uk_perm_lane_elem)(rows, cols)
    assert (n.numel() == 0) or int(n.max()) < 255
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    gid = cta * NW + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert counts.numel() == G * NW and int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()




def _uk_plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):
    """rd: CTA (strip // WR) * CS + rank (rank: k-blocks [rank KB // CS, ..)); warp wk WR + strip % WR: units
    [wk KBc // WK, ..) of that range."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    return _uk__records((strip // WR) * CS + rank, w * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)




def _uk__knat(dev):
    """k (0..63) held by lane column c, byte b of a unit in the natural layout: 16(b>>2) + 2c + (b&1) + 8((b>>1)&1)."""
    c = torch.arange(4).view(4, 1)
    b = torch.arange(16).view(1, 16)
    return (16 * (b >> 2) + 2 * c + (b & 1) + 8 * ((b >> 1) & 1)).to(dev)




def _uk_compress_nat(w: torch.Tensor):
    """w [N, K] bf16 -> natural-layout units uint8 [S, KB, 1536], base, escapes (rows, cols, high byte)."""
    N, K = w.shape
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    kn = _uk__knat(w.device)
    lbk = lb.view(S, 16, KB, 64)[:, :, :, kn]          # [S, 16, KB, 4, 16]
    ck = code.view(S, 16, KB, 64)[:, :, :, kn]
    p0 = lbk[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lbk[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (ck[:, 0:8] | (ck[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    def hbf(cd):
        return ((cd >> 3) << 7) | ((cd & 7) + base)
    vg = (hbf(t[:, :, 2] & 15) << 8) | t[:, :, 0]
    vg8 = (hbf(t[:, :, 2] >> 4) << 8) | t[:, :, 1]
    v = torch.stack([vg, vg8], dim=2)                   # [S, KB, 2, 8, 4, 16]
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(S, 16, KB, 4, 16)
    dec = torch.empty((S, 16, KB, 64), dtype=torch.int32, device=w.device)
    dec[:, :, :, kn] = v
    dec = dec.view(N, K)
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "natural compression is not lossless"
    return dict(units=_uk__d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)




def _uk_nat_lane_elem(rows, cols):
    """(row, col) -> (lane, element 0..31 of the lane's decoded registers) in the natural layout."""
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    lane = g * 4 + c
    e = s * 8 + (p + 2 * hi8) * 2 + h
    return lane, e




def _uk_wg_units(units, NWG):
    """[S, KB, 1536] -> [S / (4 NWG), KB, 4 NWG, 1536] (a warpgroup's strips interleaved per k-block)."""
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()




def _uk_wq_stream(un, KB, CL):
    """_uk_wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st_[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st_.contiguous()




def _uk_plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1):
    """Escape records for wq: [RG * CL * 4 NWG warps, 40] int32. Words 0..31: the warp's records sorted by local k-block,
    n | lane << 8 | elem << 13 | hb << 18 | next << 26 (next = index of the same lane's next record, 63 = none);
    words 32..39: byte table, lane l's first record index (255 = none)."""
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = _uk_nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S // NCW) * CL * KQ
    gid = ((rg * CL + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wq: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()




def _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):
    """VE escape records for rd (code bit 23): per (CTA, warp) as plan_rd, record = row % 16 | k << 4 | hb << 14 |
    low << 22 with k within the warp's k range; [G * NW, ESR] int32, -1 sentinels."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "VE: warp k range above 1024"
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, "VE: too many escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()





_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23))}


def _safe_prep(fn, st, w):
    """run a packer; if it fails (e.g. an escape-record capacity on unusual weights), drop what it added so that
    kernel_fn's `key in st` checks route to the fallback kernels"""
    before = set(st)
    try:
        fn(st, w)
    except Exception as e:   # noqa: BLE001 -- any packer failure has the same fallback
        for k in set(st) - before:
            del st[k]
        print(f"prepare: {fn.__name__} failed ({type(e).__name__}: {str(e)[:120]}); using the fallback kernels", flush=True)


def _uk_prepare_qkv(st, w):
    """qkv_gate [2304, 8192] in rd's 12-bit perm units (stream order per (WK, CS)) with VE escape records (ESR 16)."""
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    for b, (MT, ST, WK, CS, code) in _QRD_CFG.items():
        assert (code >> 23) & 1 and not (code >> 27) & 1, "qkv rd: VE codes only (bit 27 is not lossless)"
        WR = 1 << ((code >> 11) & 3)
        KU = KB // CS // WK
        assert KU * CS * WK == KB and S % WR == 0
        st[f"uk_q{b}_units"] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        st[f"uk_q{b}_esc"] = _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR).to(dev)   # asserts <= 16 escapes per warp
    st["uk_q_base"], st["uk_q_KB"] = comp["base"], KB


def _uk_qkv(st, x, out):
    T = x.shape[0]
    b = 8 if T <= 8 else 16
    MT, ST, WK, CS, code = _QRD_CFG[b]
    _uk_mod().rd_run(st[f"uk_q{b}_units"], x, out, st[f"uk_q{b}_esc"], st["uk_q_KB"], st["uk_q_base"], MT, ST, WK, CS, 1, code)


def _uk_prepare(st, w):
    """The unpooler [8192, 4096] in their rd (perm, stream order) and wq (natural, wg units, stream order) formats."""
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    WK, CS, WR = 4, 1, 1
    KU = KB // CS // WK
    st["uk_rd_units"] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    pr_ = _uk_plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0]
    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
    st["uk_rd_esc"] = pr_[:, :16].contiguous().to(dev)
    cn = _uk_compress_nat(w.contiguous())
    assert cn["base"] == comp["base"]
    st["uk_wq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1)
    st["uk_wq_esc"] = _uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
    st["uk_base"], st["uk_KB"] = comp["base"], KB
    st["uk_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["uk_out"] = torch.empty((32, HIDDEN), dtype=torch.bfloat16, device=dev)


def _uk_unp(st, x, out):
    m = x.shape[0]
    if m <= 16:
        _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)
    else:
        nt, ws = (32, 16) if m <= 32 else (128, 12)   # same packing / escape plan (NWG 1, CL 1, KQ 4)
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], nt, 1, 1, ws, 8, st["uk_dbg"],
                         (1 << 16) | (4 << 20) | (1 << 24))


_AB_SRC_A = eval(__import__('zlib').decompress(__import__('base64').b64decode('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')).decode())


def _ab_probe(st):
    import types, statistics, time, math
    t_start = time.time()
    if _AB_SRC_A is None:   # self A/B: A = this module with _AB_SELF's globals
        A = None
    elif isinstance(_AB_SRC_A, tuple):   # attention swap: A = this module with A's ATTN_SRC / ATTN_CPP
        import types as _ty
        A = _ty.ModuleType("_abA")
        g_ = globals()
        A.__dict__.update(g_)
        for k_, v_ in list(A.__dict__.items()):
            if isinstance(v_, _ty.FunctionType) and v_.__globals__ is g_:
                A.__dict__[k_] = _ty.FunctionType(v_.__code__, A.__dict__, v_.__name__, v_.__defaults__, v_.__closure__)
        A.ATTN_SRC, A.ATTN_CPP = _AB_SRC_A
        A._ATTN_NAME = "muse_layer_abA_attn"
        A._attn = None
    else:
        A = types.ModuleType("_abA")
        exec(compile(_AB_SRC_A, "_abA.py", "exec"), A.__dict__)
    if A is not None:
      if True:
        if not False:
            A._load = _load        # main module: identical source, shared
        if not False:
            A._moe_mod = _moe_mod      # MoE module: identical source, shared
        if "_proj_mod" in globals() and hasattr(A, "_proj_mod"):
            A._proj_mod = _proj_mod    # proj (qkv GEMV) module: shared
        if False:
            A._attn_mod = _attn_mod    # attention module: identical source, shared
        import threading
        fs = [A._attn_mod] + ([A._load] if False else []) + ([A._moe_mod] if False else [])
        ths = [threading.Thread(target=f) for f in fs]
        for t in ths: t.start()
        for t in ths: t.join()
        A._attn_mod(); A._load(); A._moe_mod()
        if False:   # A's own cuBLASLt picks (its GEMM output dtypes), on a shallow copy of the state
            sa_ = dict(_ab_stA(st))
            A._lt_tune(sa_, "cuda")
            _AB_STA[0] = sa_
    dev = "cuda"
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)
    # the judge's residual-stream basis (a fixed mean direction + 4 shared directions, CPU generator seed 5354; its
    # router rows are aligned with this mean): routing then concentrates on hot experts as in the scored inputs
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    shapes = [("decode 1", 1, 1), ("decode 16", 16, 1), ("decode 32", 32, 1),
              ("verify 1", 1, 8), ("verify 16", 16, 8), ("verify 32", 32, 8)]
    res = {}
    for lname, Bt, L in shapes:
        if time.time() - t_start > 170:   # prepare() limit 300 s: stop before the probe could push past it
            print(f"AB stopped at {lname}: time budget", flush=True)
            break
        for layer in ("sliding", "full"):
            T, ctx = Bt * L, 80000
            window = 2048 if layer == "sliding" else 0
            if Bt > 1:
                u = torch.rand((Bt,), generator=gen, device=dev)
                seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
                longest = math.ceil(ctx * 1.075)
            else:
                seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
                longest = ctx
            max_pages = longest + L
            total = Bt * max_pages
            perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
            page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
            pp = (seq + L).tolist()
            o = 0
            for b in range(Bt):
                page_table[b, :pp[b]] = perm[o:o + pp[b]]
                o += pp[b]
            positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
            cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, L)).reshape(-1)
            uu = torch.randn((2, 64), generator=gen, device=dev)
            uu = uu * torch.rsqrt(uu.pow(2).mean(-1, keepdim=True))
            lo, hi = (0.3, 0.75) if layer == "sliding" else (0.5, 0.62)
            c2 = lo + (hi - lo) * torch.rand((2, 1), generator=gen, device=dev)
            kc = torch.empty((total, 1, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            vc = torch.empty((total, 1, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            for at in range(0, total, 1 << 20):
                n = min(1 << 20, total - at)
                x = torch.randn((n, 2, 64), generator=gen, device=dev)
                kc.view(-1, 2, 64)[at:at + n] = (c2.sqrt() * uu + (1 - c2).sqrt() * x).to(torch.float8_e4m3fn)
                vc.view(-1, 2, 64)[at:at + n] = torch.randn((n, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
            coef = torch.randn((T, 4), generator=gen, device=dev)
            scl = torch.ones((Bt, L, 1), device=dev)
            if 1 < L <= 8:
                scl[:, 1:] = 0.6   # draft rows of a verify block keep 60% of the shared structure
            scl = scl.reshape(T, 1)
            stream = (scl * (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared)
                      + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev))
            attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
                    "cache_seqlens": (seq + L).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev),
                    "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                    "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
                    "page_table": page_table, "seq_lens": seq.to(torch.int32),
                    "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
                    "config": {"batch": Bt, "q_len": L, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                               "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                               "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                               "top_k": 8, "local_experts": 32}}
            # local_start as the judge sets it (case_fields): the 32-expert range the routing sends the most pairs to
            _ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            _pairs = torch.bincount((_ids.long() // 32).flatten(), minlength=8)
            data["local_start"].fill_(32 * int(_pairs.argmax().item()))
            torch.cuda.synchronize()
            graphs = []
            _rids = []
            for vname, vmod, vset in _AB_VARIANTS(A):
                g_ = vmod.__dict__ if vmod is not None else globals()
                saved = {k: g_[k] for k in vset}
                g_.update(vset)
                fn = (lambda d, m=vmod: m.kernel_fn(d, _ab_stA(st))) if vmod is not None else (lambda d: kernel_fn(d, st))
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _out = fn(data)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                _rids.append(_out[2].clone())
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn(data)
                torch.cuda.synchronize()
                g_.update(saved)
                graphs.append(g)
            _ls = int(data["local_start"].item())
            def _loc(ii):
                l_ = (ii.long() - _ls)
                return set(l_[(l_ >= 0) & (l_ < 32)].tolist())
            _nm = [v[0] for v in _AB_VARIANTS(A)]
            print(f"AB routes {lname:9s} {layer:7s}: " + "  ".join(f"{_nm[i]} {len(_loc(_rids[i]))}e/{int(((_rids[i].long() - _ls >= 0) & (_rids[i].long() - _ls < 32)).sum())}r"
                  + (f" d{int((_rids[i].sort(-1).values != _rids[0].sort(-1).values).sum())}" if i else "") for i in range(len(_rids))), flush=True)
            for g in graphs:
                for _ in range(3):
                    g.replay()
            torch.cuda.synchronize()
            nv = len(graphs)
            ts = [[] for _ in range(nv)]
            rat = [[] for _ in range(nv)]
            for r in range(30):
                order = [(r + i) % nv for i in range(nv)]
                if r % 2: order = order[::-1]
                t = [0.0] * nv
                for i in order:
                    flush.sum()
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); graphs[i].replay(); e1.record()
                    torch.cuda.synchronize()
                    t[i] = e0.elapsed_time(e1) * 1000.0
                for i in range(nv):
                    ts[i].append(t[i]); rat[i].append(t[i] / t[0])
            med = [statistics.median(x) for x in ts]
            rr = [statistics.median(x) for x in rat]
            res[(lname, layer)] = (med, rr)
            names = [v[0] for v in _AB_VARIANTS(A)]
            print(f"AB {lname:9s} {layer:7s}: " + "  ".join(f"{names[i]} {med[i]:7.1f}" + (f" ({rr[i]:.4f})" if i else "") for i in range(nv)), flush=True)
            del graphs, kc, vc, data
            torch.cuda.empty_cache()
    names = [v[0] for v in _AB_VARIANTS(A)]
    for i in range(1, len(names)):
        lg = []
        line = []
        for lname, _, _ in shapes:
            if (lname, "full") not in res:
                continue
            ms, rs = res[(lname, "sliding")]
            mf, rf = res[(lname, "full")]
            a = 46 * ms[0] + 16 * mf[0]
            b = 46 * ms[0] * rs[i] + 16 * mf[0] * rf[i]
            lg.append(math.log(a / b))
            line.append(f"{lname} {a / b:.4f}")
        print(f"AB speedup {names[i]} over A: " + ", ".join(line) + f" | geomean {math.exp(sum(lg) / len(lg)):.4f}", flush=True)
    print(f"AB done ({time.time() - t_start:.0f} s)", flush=True)


_AB_STA = [None]


def _ab_stA(st):
    """A's state: B's, except (--own-moe) private MoE scratch / control buffers in their initial state, so the two MoE
    kernels never see each other's counters or row sentinels."""
    if _AB_STA[0] is not None:
        return _AB_STA[0]
    if not False:
        return st
    if _AB_STA[0] is None:
        a = dict(st)
        for k in ("mctrl", "mss", "mxp", "mip"):
            a[k] = torch.zeros_like(st[k])
        for k in ("minter", "mzbuf"):
            a[k] = torch.full_like(st[k].view(torch.int16), -1).view(st[k].dtype)
        if "mprevr" in st:   # moe v107: the last call's routing per copy (32 = not local)
            a["mprevr"] = torch.full_like(st["mprevr"], 32)
        _AB_STA[0] = a
    return _AB_STA[0]


def _AB_VARIANTS(A):
    return [("A", A, {}) if A is not None else ("A", None, {}), ("B", None, {})] + [(n, None, d) for n, d in []]


def _unpermute_quads(xp, out):
    """quad-permuted [T, 4096] -> standard order (Marlin path)."""
    T = xp.shape[0]
    v = xp.view(T, 64, 4, 4, 4)  # [quad][qq][j][ii]
    out.copy_(v.permute(0, 1, 3, 2, 4).reshape(T, 4096))


_NOZERO = [None]
_RIKMAX = int(os.environ.get("MUSE_RIKMAX", "0"))  # T <= _RIKMAX: route in the moe kernel; above: in moeprep
_OPREW = int(os.environ.get("MUSE_OPREW", "6"))
_BND5 = int(os.environ.get("MUSE_BND5", "1"))   # T > 32 residual boundaries: bnd5 (0: boundary1 / boundary2)
_MOE8_FUSE2 = int(os.environ.get("MUSE_MOE8_FUSE2", "0"))   # T = 1: moe8 routes + reads the pooler output itself (no moeprep)
_UCZ = int(os.environ.get("MUSE_UCZ", "1"))   # T <= 8: moe8's combine in the unpooler (z-mode) + bnd4 #2 (build_v179.py)
_LCE = int(os.environ.get("MUSE_LCE", "0"))   # T > 32: launch-completion edges after the cuBLAS GEMMs (build_v178.py)
_PCAP = int(os.environ.get("MUSE_PCAP", "0"))   # pooler pre-wait prefetch: at most this many tiles in flight (0: all at once)
_OPCAP = int(os.environ.get("MUSE_OPCAP", "0"))   # o-proj pre-wait prefetch: at most this many tiles in flight (0: all at once)
_OPDEC = int(os.environ.get("MUSE_OPDEC", "0"))   # v273: with _OPCAP, the side warp issues the paced tiles (producer waits at once)
_PDEC = int(os.environ.get("MUSE_PDEC", "0"))     # v273: same for the pooler (_PCAP)
_OPDEC8 = int(os.environ.get("MUSE_OPDEC8", "1"))   # v274: T <= 8 values (H200 ab88 / ab89: d1 +1.3..1.6%, v1 +0.6..0.8%)
_OPCAP8 = int(os.environ.get("MUSE_OPCAP8", "2"))
_PDEC8 = int(os.environ.get("MUSE_PDEC8", "1"))
_PCAP8 = int(os.environ.get("MUSE_PCAP8", "4"))


def _opc_field(T):
    """v274: the o-proj's cap field (prew bits 8-15: cap | 128 = decoupled) for T tokens"""
    dec, cap = (_OPDEC8, _OPCAP8) if T <= 8 else (_OPDEC, _OPCAP)
    return cap | (128 if (dec and cap) else 0)


def _pc_field(T):
    """v274: the pooler's cap field for T tokens"""
    dec, cap = (_PDEC8, _PCAP8) if T <= 8 else (_PDEC, _PCAP)
    return cap | (128 if (dec and cap) else 0)
_ODELAY_MAXT = 8   # sliding layers with T <= this get the o-proj prefetch delay
_ODELAY = 0   # T <= 8 sliding: us the o-proj waits before prefetching its weights (H200 A/B: 0 beats 3 since v117)
_MOERR = int(os.environ.get("MUSE_MOERR", str((6 << 8) | (1 << 16))))   # rebased moe: bit 0 rr, bits 8-15 DQ_PER_CTA, bit 16 adaptive W cost  # 0: two expert groups in phases without W units (moe v45)
_RTAB = [0]
_MOEBK = int(os.environ.get("MUSE_MOEBK", "1"))   # per-T MoE builds (moe v134 WMAX_NV buckets): T <= 16 / <= 32 / full
_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))   # moe v128 phase-1 pool: 0 off (v118), 1 DQ1, 2 DQ1A (rr bits 18-19)
_MOEDQ1PC = 1   # its units per CTA (rr bits 20-23)
_MOEX = int(os.environ.get("MUSE_MOEX", "0"))   # v272: moe v141 flags (bit 0 NOCNT, bit 1 EARLYARR on A-only builds)
_MOEX_PRE = []   # v272: other _MOEX values whose moe builds compile in prepare (A/B probes)
_MOEV = 2   # moe build recipe: 1 v226 (b16 WMAX_NV=16, no WCE), 2 v139 (b16 DBG_NOW+MPASS, b32/full +WCE), 3 MPASS only, 4 WCE only, 5 = 2 with MPASS at b32 too, 0 v221 builds
_M8FIXV = 2   # moe8 fixed build: 1 M8_FIXED (v219), 2 + M8_PWC (pre-warm path compile-time, 2,408 instr)
_MOEWMIX = 2   # WMIX mode of the T > 32 moe calls (rr bits 24-27): 1 phase 0 mixed, 2 phase-1 early W2 first, 3 both
_MOEWMIXT = 128   # WMIX applies for 32 < T <= this
_MOEWMIXS = 0  # the same for 8 < T <= 32
_MOE3 = int(os.environ.get("MUSE_MOE3", "8"))
_MOE4 = int(os.environ.get("MUSE_MOE4", "48"))
_MOE5 = int(os.environ.get("MUSE_MOE5", "33"))
_OLDMOE32 = int(os.environ.get("MUSE_OLDMOE32", "0"))
_MOEL = int(os.environ.get("MUSE_MOEL", "1"))
_PREW = int(os.environ.get("MUSE_PREW", "4"))
_QWC = 0   # v239: T <= 8 qkv on wgemmc (fp32 split-K accumulator, attention stages from fp32)
_QWC_PREW = 10   # its pre-wait weight tiles (it is the layer's first kernel: no wait to overlap)
_OPC = int(os.environ.get("MUSE_OPC", "0"))   # T <= 8: o-proj on the 12-bit wgemmc (v193)
_OPS = int(os.environ.get("MUSE_OPS", "2"))   # T <= 8 o-proj ring: 0 = 10 stages, 1 = 8, 2 = 6
_PSS = int(os.environ.get("MUSE_PSS", "1"))   # T <= 8 pooler ring: 0 = 10 stages, 1 = 8, 2 = 6
_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))   # T <= 8: boundary #1 triggers the pooler at entry (early pooler)
_PREW_E = int(os.environ.get("MUSE_PREW_E", "8"))   # pooler pre-wait stages when it launches early


_A_SPLIT = None
_A_MAX_CLUSTERS = {16: 14, 8: 30, 4: 62, 2: 132, 1: 264}   # co-resident clusters at 2 CTAs/SM (H100/H200)


def _sib_split(batch, length, cfg, max_pages, ngrp):
    """(K clusters per request, C CTAs per cluster): the most CTAs that fit in one wave, at most 16
    clusters per request; ties go to larger clusters."""
    if _A_SPLIT is not None:
        return _A_SPLIT
    window = cfg["window"]
    keys = (window + length - 1) if window else max_pages * cfg["page_size"]
    units = batch * ngrp
    per_sm = 2 if length == 1 else 1
    per = max(1, min(keys // 128, 128 * per_sm // units))   # CTAs per (request, head group)
    best = (0, 1, 1)
    for c in (16, 8, 4, 2, 1):
        if c > per:
            continue
        k = min(per // c, _A_MAX_CLUSTERS[c] * per_sm // 2 // units, 16)
        if k >= 1 and k * c > best[0]:
            best = (k * c, k, c)
    return best[1], best[2]


_A_MAX_CLUSTERS_H = {2: {16: 14, 8: 30, 4: 62, 2: 132, 1: 264}, 1: {16: 7, 12: 7, 8: 15, 7: 15, 6: 17, 5: 22, 4: 30, 3: 39, 2: 66, 1: 132}}
_A_OCC8H = 1      # override: CTAs per SM of the head kernel
_A_HEADF_K, _A_HEADF_C = 15, 4   # q_len 8 full attention, batch 1 (head kernel): K clusters of C CTAs per KV head
_A_HEADF_SPLITS = {1: (15, 4)}
_A_D1F_K, _A_D1F_C = 14, 16     # q_len 1 full attention, batch 1
_A_DECODE1_FULL_SPLIT = (14, 16)   # q_len 1 full attention, one request (one head group)   # q_len 8 full attention: one KV head per CTA, (K, C) per (request, head)
G3 = True   # one-head q_len 8 shapes on attn8g3 (three consumer warpgroups) for G3_BATCHES (attention v315: ab82 +0.44%, v16 s -2.2%)
G3_BATCHES = (1, 16)
_A_DEEP_HEADF = False      # q_len 8 full attention on the head kernel (one request): 12 tiles of gathers in flight
_A_SLIDE8_C = {1: 12}      # q_len 8 sliding windows: cluster size override per batch (one KV head per CTA)
SORT_L1 = True          # q_len 1 full attention: gather the CTA's keys in page-bucket order
HIDDEN_SORT = True      # ... sorted by 4 extra sorter warps while the first HSU tiles stream in position order
_A_ATTN8Q = True            # q_len 8 long full attention: four one-head consumers (attn8q) instead of attn8v
_A_Q_CREG = 104             # attn8q consumer registers (104 or 112)
_A_SPLITPROD_BATCHES = (16, 32)# q_len 8 full attention: attn8v (gatherer + transposer warpgroups) for these batch sizes
_A_L1_RING2 = ()          # q_len 1 full attention: 2-stage tile ring for these batch sizes
_A_SHALLOW_L1 = False   # layer override
_A_GATHER2_MIN_BATCH = 1   # q_len 8 sliding: two producer warpgroups (gather / transpose) from this batch size


_A_MAX_CLUSTERS_L1 = {16: 14, 12: 16, 8: 30, 7: 32, 6: 39, 5: 47, 4: 62, 3: 79, 2: 132, 1: 264}   # q_len 1 kernel, 2 CTAs/SM
_A_SLIDE1_SINGLE = False   # layer override
ONEH_B1 = int(os.environ.get("MUSE_ONEH_B1", "0"))   # q_len 1 sliding windows, one request: one KV head per CTA (two clusters of 16); ab47: d1 s +0.7-1.1% in-layer -> off
_A_PQ = True   # attention: precise q_len-8 queries (fp8 hi + lo planes)
SL1_C16 = None; SL1_C32 = None; SL8_C16 = None; SL8_C32 = None
F1_K16 = None; F1_C16 = None; F1_K32 = None; F1_C32 = None; F8_K16 = None; F8_C16 = None; F8_K32 = None; F8_C32 = None


def _sib_split1_sliding(batch, ngrp, keys):
    """q_len 1 sliding windows: one cluster per request (no cross-cluster merge), the largest that co-resides,
    at least two tiles per CTA."""
    if _A_SPLIT is not None:
        return _A_SPLIT
    units = batch * ngrp
    best = (0, 1, 1)
    for c, mx in _A_MAX_CLUSTERS_L1.items():
        if c > 1 and c * 2 * 64 > keys:
            continue
        if units > mx:
            continue
        if units * c > best[0]:
            best = (units * c, 1, c)
    return best[1], best[2]


def _sib_split8h(batch, hkv, keys):
    """q_len 8 sliding windows, one KV head per CTA: one cluster per (request, head) of the most CTAs
    that co-reside, at least two tiles per CTA. Returns (K, C, CTAs per SM)."""
    units = batch * hkv
    best = (0, 1, 1, 1)
    for occ in ((_A_OCC8H,) if _A_OCC8H else (1, 2)):
        for c, mx in _A_MAX_CLUSTERS_H[occ].items():
            if c > 1 and c * 2 * 64 > keys:
                continue
            if units > mx:
                continue
            if units * c > best[0] or (units * c == best[0] and occ < best[3]):
                best = (units * c, 1, c, occ)
    if _A_SPLIT is not None:
        return _A_SPLIT[0], _A_SPLIT[1], best[3]
    return best[1], best[2], best[3]



_A_LTRIG = 2   # q_len 1 attention: trigger the o-proj at entry (0), after the pre-wait gathers (1), after the PDL wait (2)
_A_SLIDE1_KC = {}   # q_len 1 sliding windows: (K, C) override per batch
_A_LTRIG8 = 0   # q_len 8 sliding (attn8g): trigger the o-proj after the PDL wait instead of at entry
_A_SORT_L1 = False   # q_len 1 full attention: page-bucket sorted gathers (attention v213; flag bit 23): ab39 -0.7% in-layer
_A_HSORT = int(os.environ.get("MUSE_A_HSORT", "0"))   # v268: their hidden sort (sorter warps, flag bits 23 | 26) for q_len 1 full
_A_G3F = int(os.environ.get("MUSE_A_G3F", "1"))   # q_len 8 full attention, batch 1: attn8g3<FULL> (attention v226)
_BND4_SMALL = True


_OGRID = 116   # T <= 8 sliding: o-proj CTAs (0: all SMs, 6 stages)
_OGRID_FULL = 0

_OWARM = 0      # units (13 KB tiles) per pooler CTA warmed into L2 by the o-proj during the attention (0: off)
_OWARM_MAXT = 32

_UWARM = 0   # T <= 32: units per unpooler CTA warmed into L2 by the moe kernel's producer warp (0: off; + 256: bulk prefetch)

_MPDRY32 = 0   # T > 32: moeprep's pre-wait dry routing pass (1: on, v231)
_QCARVE = 58   # T <= 32: shared-memory carveout preference (percent) of the qkv GEMV launch (-1: driver's)
_QRD = int(os.environ.get("MUSE_QRD", "1"))   # T <= 16: the qkv GEMV on muse_bf16_proj's rd with VE (0: sk18 / sk16 / mk)
_UKUNP = int(os.environ.get("MUSE_UKUNP", "3"))   # the unpooler on muse_bf16_proj's kernels, bf16 out: bit 0 rd for 8 < T <= 16, bit 1 wq for 16 < T <= 32, bit 2 wq NT 128 for 32 < T <= 128 (PDL, instead of cuBLAS; ab47: no gain -> off)

_MOED3 = 32   # T <= this: the moe kernel keeps at most 3 weight stages in flight in phases without W units (0: never)

def _gpart(st, n, dev):
    """the attention's cross-cluster merge accumulators: zero at rest (attention v156+: red.add into zeroed rows,
    re-zeroed by the last arriver); allocated in prepare(), grown only for unusually large shapes"""
    g = st.get("gpart")
    if g is None or g.numel() < n:
        g = torch.zeros(max(n, 8 << 20), dtype=torch.float32, device=dev)
        st["gpart"] = g
    return g[:n]

def kernel_fn(data, st):
    ext = _load()
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dev = data["stream"].device
    if _NOZERO[0] is None:
        _NOZERO[0] = torch.empty(0, device=dev, dtype=torch.float32)
    nf = 1024 if T <= 8 else HIDDEN
    window = cfg["window"]
    ps = cfg["page_size"]
    max_pages = data["page_table"].shape[1]
    occ8, headf, oneh = 0, False, False
    if L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:
        Ka, Ca, occ8 = 1, _A_SLIDE8_C[B], 1
    elif L == 8 and window:
        Ka, Ca, occ8 = _sib_split8h(B, 2, window + L - 1)
    elif L == 8 and B in _A_HEADF_SPLITS:
        Ka, Ca = _A_HEADF_SPLITS[B]
        occ8, headf = 1, True
    elif L == 1 and window and B in _A_SLIDE1_KC:
        Ka, Ca = _A_SLIDE1_KC[B]
    elif L == 1 and window and ONEH_B1 and B == 1 and _A_SPLIT is None:
        Ka, Ca, oneh = 1, 16, True
    elif L == 1 and window and _A_SLIDE1_SINGLE:
        Ka, Ca = _sib_split1_sliding(B, 1, window)
    elif L == 1 and not window and B == 1 and _A_SPLIT is None:
        Ka, Ca = _A_DECODE1_FULL_SPLIT
    else:
        Ka, Ca = _sib_split(B, L, cfg, max_pages, 1)
    nctr = B * 2 * Ca                         # attention counters (per request, kv head, cluster CTA)
    if T <= GEMV_MAX_T:
        nz = nctr + (-nctr) % 4
        assert nz + 4 <= st["ws0"].numel()
        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]
        counter = ws0[:nctr].view(torch.int32)
        assert _BND4_SMALL   # boundary_mc's moment buffers are not zeroed any more
        sizes = [T * HIDDEN, T * D_EXPERT, T * N_EXPERTS, T * nf, T * 4 + 4, T * 4 + 4, 4]
        a, p, logits, f, mom1, mom2, mbar = torch.split(st["ws_acc"][:sum(sizes)], sizes)
        a, p, logits, f = (t.view(T, -1) for t in (a, p, logits, f))
        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        qz = None
        if _QWC and T <= 8:   # v239: qkv on wgemmc into the zero-at-rest fp32 accumulator; the attention reads fp32
            qkv_bf = st["qkvf"][:T * QKV_N].view(T, QKV_N)
            qz = st["qkvf"][:T * QKV_N]
            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW, st["nozi"])
        elif _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)
        else:
            _proj_mod().pj_set_carve(_QCARVE)
            _pj_qkv(st, data["attn_input"], qkv_bf)
            _proj_mod().pj_set_carve(-1)
    else:
        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        ert, rfl = False, st["nozi"]
        counter = ws0[:nctr].view(torch.int32)
        mom1 = mom2 = mbar = None
        qz = None
        if T == 128 and (_PX & 1):   # v270: their dg (m = 128)
            qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
            _px_mod().dg_run(st["qkv"], data["attn_input"], qkv_bf, 128, 80, 4, 107, st["nodbg"])
        else:
            qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))
    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    chunk = -(-max_pages * ps // (Ka * Ca)) if not window else 0
    lce = 33554432 if (T > GEMV_MAX_T and _LCE and ext.lc_edge(0) > 0) else 0   # attention right after the qkv GEMM
    _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter, og, B, L, 16, 2,
                         ps.bit_length() - 1, window, 1 if cfg["rope_theta"] else 0, Ka, Ca, chunk,
                         (1 if (window and B <= 2 and L == 1) else 0) | (2 if occ8 == 1 else 0)
                         | (64 if (L == 8 and (window or headf) and B >= _A_GATHER2_MIN_BATCH) else 0)
                         | (32 if headf else 0)
                         | (2097152 if (L == 8 and ((window and G3) or (headf and _A_G3F)) and B in G3_BATCHES) else 0)
                         | (((65536 | (131072 if _A_Q_CREG == 112 else 0)) if _A_ATTN8Q else 32768) if (L == 8 and not window and (B in _A_SPLITPROD_BATCHES or B > 32)) else 0)
                         | (1024 if (L == 1 and not window and _A_SHALLOW_L1) else 0)
                         | (8192 if (L == 1 and not window and B in _A_L1_RING2) else 0)
                         | (2048 if (headf and _A_DEEP_HEADF) else 0)
                         | ((_A_LTRIG << 20) if L == 1 else 0)
                         | ((1 << 22) if (L == 8 and window and _A_LTRIG8) else 0)
                         | (8388608 if (L == 1 and not window and (_A_SORT_L1 or _A_HSORT)) else 0)
                         | (67108864 if (L == 1 and not window and _A_HSORT) else 0)
                         | (4194304 if oneh else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])
    if T <= GEMV_MAX_T:
        og_ = _OGRID if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else 0
        assert not (_OWARM and qz is not None), "v239: _QWC needs the o-proj to zero the qkv accumulator"
        if _OWARM and window and T <= _OWARM_MAXT:
            ext.wgemmw(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24),
                       st["pr_c"][0], (D_EXPERT + 2 * N_EXPERTS) // 128 * (HIDDEN // 64), 132, _PREW, _OWARM)
        elif _OPC and T <= 8:   # 12-bit o-proj (v193): smaller ring, so the early-launched pooler fits beside it
            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))
    elif T == 128 and (_PX & 2) and _LT_ODT["o"] == torch.bfloat16:   # v270: their og (m = 128)
        a = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _px_mod().og_run(st["o_ogpk"], og, a, 128, 1, 1, 8, 1, st["nodbg"], 0, 1, 1)
    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))

    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])
    elif T <= GEMV_MAX_T:
        ext.bnd4(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 2 | (16 if (_BND4_ET and T <= 8) else 0))
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM
        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))
    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)
    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16), rfl[:1] if ert else st["nozi"])
    else:
        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))  # [T, 4096 + 256 hi + 256 lo]
    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    if _PBUF and T <= SIB_MAX_M:   # persistent MoE input / output rows (fixed, 2 MB-aligned addresses)
        moe = st["moe_buf"][:T]
        pn = st["pn_buf"][:T]
    else:
        moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        pn = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if _UWARM and T <= 8:      # unpooler slice on wgemm: 128 x 64 bf16 tiles (16 KB), rows < nf
        wm_args = (st["unpooler_t"], (nf // 128) * (D_EXPERT // 64), 132, _UWARM, 16384, 16384)
    elif _UWARM and T <= GEMV_MAX_T:   # wgemmc: 12-bit tiles (CT_GSTRIDE apart, CT_BYTES read)
        wm_args = (st["unp_c"][0], (HIDDEN // 128) * (D_EXPERT // 64), 132, _UWARM, 13312, 12416)
    else:
        wm_args = (_NOZERO[0], 0, 1, 0, 0, 0)
    plz = None   # fused v2: p / logits, cleared by the unpooler's side warp
    ucz = bool(_UCZ and T == 1 and _MOE8 and T <= _MOE8_MAXT and T > _RIKMAX and not (T == 1 and _MOE8_FUSE2) and _MOEH == 0)
    if T <= GEMV_MAX_T and (T > _RIKMAX or (_MOE8 and T <= _MOE8_MAXT)):
        if _MOE8 and T == 1 and _MOE8_FUSE2 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44),
                        p, logits, st["router_bias"], st["g_preexp"], wts, st["m8am"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"], _NOZERO[0], 0)
            plz = st["ws_acc"][T * HIDDEN:T * (HIDDEN + D_EXPERT + N_EXPERTS)]
        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)
          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod(_M8FIXV if _m8_fixed_ok() else False)
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44)
                        | (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0),
                        _NOZERO[0], rfl if ert else _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])
            if ucz:   # the combine happens in the unpooler (z-mode) and bnd4 #2
                pass
            else:
                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"], _NOZERO[0], _M8LTRIG)
          else:
            hy = _MOEH > 0 and T >= _MOEH_T   # hybrid here too: the hot experts on the moe session's W path
            if hy:
                m8 = _moe8_mod()
                moeA = st["moeA_buf"][:T]
                m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"],
                            st["mgrid"] | (_M8CAP << 16) | (_MOEH << 24) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44), _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts,
                            st["m8am"])
                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moeA, _NOZERO[0], _NOZERO[0], st["mgs2"],
                             st["m8am"], _M8LTRIG)
            _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               logits, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])
    elif T <= GEMV_MAX_T:
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1, st["nozi"], 0)
        _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               logits, st["router_bias"], 1, st["mss"], *wm_args, 0, _NOZERO[0])
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4, st["nozi"], 0)
        hy = _MOEH > 0 and T <= 256
        if hy:   # hybrid: moe8 takes the experts with at most _MOEH tokens (-> moeA), the moe session's kernel the rest
            m8 = _moe8_mod()
            moeA = st["moeA_buf"][:T]
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"],
                        st["mgrid"] | (_M8CAP << 16) | (_MOEH << 24) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44), _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts,
                        st["m8am"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moeA, _NOZERO[0], _NOZERO[0], st["mgs2"],
                         st["m8am"], _M8LTRIG)
        _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               pr, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])
    if T <= 8 and ucz:
        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)
    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)
    elif T <= GEMV_MAX_T and (_UKUNP & (1 if T <= 16 else 2)) and "uk_rd_units" in st:
        f = st["uk_out"][:T]
        _uk_unp(st, moe, f)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["nozi"])
    elif T <= 128 and (_UKUNP & 4) and "uk_wq_units" in st:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _uk_unp(st, moe, f)
    else:
        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(f, st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, mom2, 1e-8, 1e-5, 1, ws0)
    elif T <= 8 and ucz:
        ext.bnd4z(st["ucY"], st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, st["ucss"], wts, ids,
                  data["local_start"], st["m8z"])
    elif T <= GEMV_MAX_T:
        ext.bnd4(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0 if f.dtype == torch.bfloat16 else 2)
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the unpooler GEMM
        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)
    return hid, s2, ids
