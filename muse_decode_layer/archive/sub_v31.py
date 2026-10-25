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
// Every custom kernel is launched with programmatic stream serialization (PDL): it may start while the
// previous kernel drains; it does independent prologue work (weight prefetch), then PDL_WAIT() before
// touching anything the previous kernels produced, then PDL_TRIGGER() so the next kernel can launch.
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    static int nopdl = -1;
    if (nopdl < 0) { const char* v = getenv("MUSE_NOPDL"); nopdl = (v && v[0] == '1') ? 1 : 0; }
    cfg.attrs = attr; cfg.numAttrs = nopdl ? 0 : 1;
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
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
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

// ---------------------------------------------------------------------------------------------
// Skinny GEMM: out += x[T, K] @ W^T, W prepacked [N/16][K/16][32 lanes][16 B] with K permuted
// inside each 16-step (lane%4 -> k 4q..4q+3). Rows < N0 go to out0[T, N0]; rows >= N0 go to
// out1[T, N1] at (row - N0) % N1 (used for the router's hi/lo halves summed into one output).
// ---------------------------------------------------------------------------------------------
template <int NT, int NW, int S, int UPS>
__global__ void __launch_bounds__(NW * 32, 1)
gemv_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
            float* __restrict__ out0, float* __restrict__ out1,
            int T, int N, int K, int KB, int cpb, int N0, int N1, float4* __restrict__ zbuf, int zn4) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int SLOT = UPS * 512;
    const int KS = K / 16, KSB = KB / 16, NS = N / 16;
    const int band = blockIdx.x / cpb, c = blockIdx.x % cpb;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int TR = T < NT * 8 ? T : NT * 8;
    const int rstride = KB * 2 + 32;
    unsigned char* ring = smem;
    uint64_t* bars = (uint64_t*)(smem + NW * S * SLOT);
    unsigned char* xs = smem + NW * S * SLOT + NW * S * 8 + 128;
    xs = (unsigned char*)(((uintptr_t)xs + 127) & ~(uintptr_t)127);

    const int ub = NS * KSB;
    const int cbeg = (int)((long)ub * c / cpb), cend = (int)((long)ub * (c + 1) / cpb);
    const int wlen = cend - cbeg;
    const int wbeg = cbeg + (int)((long)wlen * warp / NW), wend = cbeg + (int)((long)wlen * (warp + 1) / NW);
    const int nst = (wend - wbeg + UPS - 1) / UPS;
    unsigned char* myring = ring + (size_t)warp * S * SLOT;
    uint64_t* mybar = bars + warp * S;
    uint64_t* xbar = bars + NW * S;

    auto issue = [&](int i) {
        int u0 = wbeg + i * UPS, u1 = min(wend, u0 + UPS);
        int slot = i % S;
        uint32_t bar = smem_u32(&mybar[slot]);
        uint32_t dst = smem_u32(myring + slot * SLOT);
        mbar_expect_tx(bar, (uint32_t)(u1 - u0) * 512u);
        int s = u0 / KSB, j = u0 % KSB;
        while (u0 < u1) {
            int n = min(u1 - u0, KSB - j);
            const uint8_t* src = wp + ((size_t)s * KS + (size_t)band * KSB + j) * 512;
            bulk_g2s(dst, src, (uint32_t)n * 512u, bar);
            dst += n * 512; u0 += n; ++s; j = 0;
        }
    };
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        if (warp == 0) mbar_init(smem_u32(xbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nst; i++) issue(i);
    }
    __syncthreads();
    PDL_WAIT(); PDL_TRIGGER();
    // zero accumulators used by later kernels (they wait for this grid to finish)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn4; i += gridDim.x * blockDim.x) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (threadIdx.x == 0) {
        uint32_t xb_ = smem_u32(xbar);
        mbar_expect_tx(xb_, (uint32_t)TR * KB * 2);
        for (int n = 0; n < TR; n++)
            bulk_g2s(smem_u32(xs + (size_t)n * rstride), x + (size_t)n * K + (size_t)band * KB, (uint32_t)KB * 2, xb_);
    }
    mbar_wait(smem_u32(xbar), 0);

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    const int tok = lane >> 2;
    const unsigned char* xb = xs + (size_t)tok * rstride + (lane & 3) * 8;
    int cur = wbeg / KSB, j = wbeg % KSB;
    auto flush = [&](int slab) {
        int r = lane >> 2, cc = (lane & 3) * 2;
        int row = slab * 16 + r;
        float* o; int ld, rr;
        if (row < N0) { o = out0; ld = N0; rr = row; } else { o = out1; ld = N1; rr = (row - N0) % N1; }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            int n = t * 8 + cc;
            if (n < T) { red_add(o + (size_t)n * ld + rr, acc[t][0]); red_add(o + (size_t)n * ld + rr + 8, acc[t][2]); }
            if (n + 1 < T) { red_add(o + (size_t)(n + 1) * ld + rr, acc[t][1]); red_add(o + (size_t)(n + 1) * ld + rr + 8, acc[t][3]); }
            acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
        }
    };
    for (int i = 0; i < nst; i++) {
        int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        const unsigned char* sp = myring + slot * SLOT + lane * 16;
        int nu = min(UPS, wend - (wbeg + i * UPS));
        #pragma unroll 4
        for (int u = 0; u < nu; u++) {
            uint4 a = *(const uint4*)(sp + u * 512);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                uint32_t b0 = 0, b1 = 0;
                if (t * 8 + tok < T) {
                    uint2 bb = *(const uint2*)(xb + (size_t)t * 8 * rstride + j * 32);
                    b0 = bb.x; b1 = bb.y;
                }
                mma16816(acc[t], a, b0, b1);
            }
            if (++j == KSB) { j = 0; flush(cur); ++cur; }
        }
        __syncwarp();
        if (lane == 0 && i + S < nst) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
    }
    if (j != 0) flush(cur);
}

void gemv(torch::Tensor wp, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1,
          torch::Tensor zbuf) {
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    int KB = K;
    while ((long)T * KB * 2 > 131072 && KB > 512) KB /= 2;
    int nb = K / KB;
    int cpb = 132 / nb;
    int NT = (T + 7) / 8; if (NT == 3) NT = 4;
    int TR = T < NT * 8 ? T : NT * 8;
    auto st = at::cuda::getCurrentCUDAStream();
    #define GEMV_LAUNCH(NTV, NW, S, UPS) { auto k = gemv_kernel<NTV, NW, S, UPS>; \
        size_t sm = (size_t)NW * S * UPS * 512 + NW * S * 8 + 8 + 256 + (size_t)TR * (KB * 2 + 32); \
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        launch_pdl(k, dim3(nb * cpb), dim3(NW * 32), sm, st, (const uint8_t*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), \
            out0.data_ptr<float>(), out1.data_ptr<float>(), T, (int)N, K, KB, cpb, (int)N0, (int)N1, zp, zn4); }
    if (NT == 1) GEMV_LAUNCH(1, 16, 3, 4)
    else if (NT == 2) GEMV_LAUNCH(2, 16, 3, 4)
    else GEMV_LAUNCH(4, 16, 2, 6)
}

// ---------------------------------------------------------------------------------------------
// QK-norm, RoPE (interleaved), FP8 queries, cache store. One block per token: 20 warps (16 q
// heads, 2 k heads, 2 v heads); lane l owns dims 2l, 2l+1 (one RoPE pair).
// ---------------------------------------------------------------------------------------------
__global__ void qk_prep_kernel(const float* __restrict__ qkv, const int64_t* __restrict__ positions,
                               const int64_t* __restrict__ cache_loc, const float* __restrict__ inv_freq,
                               const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                               __nv_fp8_e4m3* __restrict__ q_out, __nv_fp8_e4m3* __restrict__ k_cache,
                               __nv_fp8_e4m3* __restrict__ v_cache, int rope) {
    PDL_WAIT(); PDL_TRIGGER();
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* row = qkv + (size_t)t * 2304;
    int off = warp < 16 ? warp * 64 : warp < 18 ? 1024 + (warp - 16) * 64 : 1152 + (warp - 18) * 64;
    float2 v = *(const float2*)(row + off + 2 * lane);
    if (warp < 18) {
        float ss = warp_sum(v.x * v.x + v.y * v.y);
        float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        v.x *= r; v.y *= r;
        if (rope) {
            float ang = (float)positions[t] * inv_freq[lane];
            float sn, cs;
            sincosf(ang, &sn, &cs);
            float e = v.x * cs - v.y * sn, o = v.x * sn + v.y * cs;
            v.x = e; v.y = o;
        }
    }
    if (warp < 16) {
        __nv_fp8x2_e4m3 q2(v);
        *(__nv_fp8x2_e4m3*)(q_out + ((size_t)t * 16 + warp) * 64 + 2 * lane) = q2;
    } else {
        float inv = warp < 18 ? 1.f / k_scale[0] : 1.f / v_scale[0];
        v.x *= inv; v.y *= inv;
        __nv_fp8x2_e4m3 c2(v);
        int h = (warp - 16) & 1;
        __nv_fp8_e4m3* dst = (warp < 18 ? k_cache : v_cache) + ((size_t)cache_loc[t] * 2 + h) * 64 + 2 * lane;
        *(__nv_fp8x2_e4m3*)dst = c2;
    }
}

// rmsnorm(attention out per head) * sigmoid(gate) -> bf16 [T, 1024]. One warp per (token, head).
__global__ void norm_gate_kernel(const __nv_bfloat16* __restrict__ attn, const float* __restrict__ qkv,
                                 __nv_bfloat16* __restrict__ out, int T) {
    PDL_WAIT(); PDL_TRIGGER();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= T * 16) return;
    int t = gw >> 4, h = gw & 15;
    __nv_bfloat162 a2 = *(const __nv_bfloat162*)(attn + (size_t)gw * 64 + 2 * lane);
    float2 a = __bfloat1622float2(a2);
    float ss = warp_sum(a.x * a.x + a.y * a.y);
    float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    float2 g = *(const float2*)(qkv + (size_t)t * 2304 + 1280 + h * 64 + 2 * lane);
    float o0 = a.x * r / (1.f + __expf(-g.x)), o1 = a.y * r / (1.f + __expf(-g.y));
    *(__nv_bfloat162*)(out + (size_t)gw * 64 + 2 * lane) = __floats2bfloat162_rn(o0, o1);
}

// Block-wide sum for 1024 threads.
DEV float block_sum(float v, float* sh) {
    v = warp_sum(v);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    float r = lane < (int)(blockDim.x >> 5) ? sh[lane] : 0.f;
    return warp_sum(r);
}

// Post-attention boundary: stream1 = a1*s + b1*rms(a, 1e-8); h = rms(stream1)*(1+w) -> bf16.
// One block (1024 threads) per token, 8 elements per thread.
__global__ void boundary1_kernel(const float* __restrict__ a, const float* __restrict__ s,
                                 const float* __restrict__ alpha, const float* __restrict__ beta,
                                 const float* __restrict__ gain, float* __restrict__ s_out,
                                 __nv_bfloat16* __restrict__ h_out) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    // constants and the input stream first: only `a` comes from the previous kernel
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

// FFN boundary: f' = f*(1+w_pf) (zeros past nf); stream2 = a2*s1 + b2*rms(f', 1e-8);
// hidden = rms(stream2)*(1+w_next) -> bf16.
__global__ void boundary2_kernel(const float* __restrict__ f, int nf, const float* __restrict__ s,
                                 const float* __restrict__ alpha, const float* __restrict__ beta,
                                 const float* __restrict__ gain_f, const float* __restrict__ gain_n,
                                 float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, float4* __restrict__ zp, int zn4) {
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    // constants and stream1 (written 2+ kernels back) first: only f comes from the previous kernel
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

// rms(p)*(1+w) over 4096 -> bf16. One block (512 threads) per token.
__global__ void prenorm_expert_kernel(const float* __restrict__ p, const float* __restrict__ gain,
                                      __nv_bfloat16* __restrict__ out) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int t = blockIdx.x, i0 = threadIdx.x * 8;
    float v[8];
    const float* pr = p + (size_t)t * 4096 + i0;
    *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += v[k] * v[k];
    float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
    // quad-permuted store: original k = quad*64 + j*16 + qq*4 + ii  ->  p = quad*64 + qq*16 + j*4 + ii
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        int kk = i0 + k;
        int quad = kk >> 6, w = kk & 63, j = w >> 4, qq = (w >> 2) & 3;
        int p = quad * 64 + qq * 16 + j * 4;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(v[k] * r * gain[kk], v[k + 1] * r * gain[kk + 1]);
        hv[1] = __floats2bfloat162_rn(v[k + 2] * r * gain[kk + 2], v[k + 3] * r * gain[kk + 3]);
        *(uint2*)(out + (size_t)t * 4096 + p) = *(uint2*)hv;
    }
}

// prenorm (blocks < T) and zero the first R rows of h13 [*, 8192] and y [*, 4096] (all blocks), R = local routes.
__global__ void prenorm_zero_kernel(const float* __restrict__ p, const float* __restrict__ gain, __nv_bfloat16* __restrict__ out,
                                    const int* __restrict__ ids, const int* __restrict__ local_start_p, int T,
                                    float* __restrict__ h13, float* __restrict__ y) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    __shared__ int nr_s;
    const int t = blockIdx.x;
    if (threadIdx.x < 32) {
        int c = 0;
        for (int i = threadIdx.x; i < T * 8; i += 32) c += (((ids[i] - local_start_p[0]) % 256 + 256) % 256) < 32;
        c = __reduce_add_sync(0xffffffffu, c);
        if (threadIdx.x == 0) nr_s = c;
    }
    if (t < T) {
        const int i0 = threadIdx.x * 8;
        float v[8];
        const float* pr = p + (size_t)t * 4096 + i0;
        *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss += v[k] * v[k];
        float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        #pragma unroll
        for (int k = 0; k < 8; k += 4) {
            int kk = i0 + k;
            int quad = kk >> 6, w = kk & 63, j = w >> 4, qq = (w >> 2) & 3;
            int pp = quad * 64 + qq * 16 + j * 4;
            __align__(8) __nv_bfloat162 hv[2];
            hv[0] = __floats2bfloat162_rn(v[k] * r * gain[kk], v[k + 1] * r * gain[kk + 1]);
            hv[1] = __floats2bfloat162_rn(v[k + 2] * r * gain[kk + 2], v[k + 3] * r * gain[kk + 3]);
            *(uint2*)(out + (size_t)t * 4096 + pp) = *(uint2*)hv;
        }
    }
    __syncthreads();
    const size_t n4 = (size_t)nr_s * (8192 + 4096) / 4;   // float4 count over h13 rows then y rows
    const size_t h4 = (size_t)nr_s * 8192 / 4;
    float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        if (i < h4) ((float4*)h13)[i] = z; else ((float4*)y)[i - h4] = z;
    }
}

// xs[inv[route]] (slot order) = bf16(rms(p[token]) * (1+w)) for local routes. One block (512 threads) per route slot.
__global__ void wg_norm_gather_kernel(const float* __restrict__ p, int ldp, const float* __restrict__ gain, const int* __restrict__ inv,
                                      __nv_bfloat16* __restrict__ xs, int nroutes) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    for (int route = blockIdx.x; route < nroutes; route += gridDim.x) {
        const int row = inv[route];
        if (row < 0) continue;
        const int t = route >> 3, i0 = threadIdx.x * 8;
        float v[8];
        const float* pr = p + (size_t)t * ldp + i0;
        *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss += v[k] * v[k];
        float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        __nv_bfloat16* xr = xs + (size_t)row * 4096;
        // slot order inside each 16-group: k (4q + i) -> i < 2 ? 2q + i : 8 + 2q + i - 2; pairs stay adjacent
        #pragma unroll
        for (int k = 0; k < 8; k += 2) {
            int kk = i0 + k, a = kk & 15, qa = a >> 2, ia = a & 3;
            int pos = (kk & ~15) | ((ia < 2) ? (qa * 2 + ia) : (8 + qa * 2 + (ia - 2)));
            *(__nv_bfloat162*)(xr + pos) = __floats2bfloat162_rn(v[k] * r * gain[kk], v[k + 1] * r * gain[kk + 1]);
        }
        __syncthreads();
    }
}


// ---------------------------------------------------------------------------------------------
// Multi-CTA residual boundary: out_stream = alpha*s + beta*rms(b*gb) ; out_h = rms(out_stream)*g_next (bf16).
// One pass of per-token moments (|b'|^2, |alpha s|^2, <alpha s, beta b'>, |beta b'|^2) with b' = b*gb (gb=1 if null),
// a grid barrier (all CTAs co-resident), then the elementwise outputs. nb = width of b (zero beyond).
// mom: [T][4] floats + counter (zeroed by the per-call workspace memset). eps_b, eps_s: RMS epsilons.
// ---------------------------------------------------------------------------------------------
constexpr int BND_CTAS = 64;
constexpr int BND_ELEMS = 8192 / BND_CTAS;   // 128 per CTA
__global__ void __launch_bounds__(256) boundary_mc_kernel(const float* __restrict__ b, int nb, const float* __restrict__ gb,
        const float* __restrict__ s, const float* __restrict__ alpha, const float* __restrict__ beta,
        const float* __restrict__ gnext, float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out,
        float* __restrict__ mom, unsigned int* __restrict__ counter, int T, float eps_b, float eps_s, float4* __restrict__ zp, int zn4) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = blockIdx.x * BND_ELEMS + lane * 4;   // this lane's 4 elements
    const int t = warp;                                 // T <= 8: warp w owns token w
    // constants and the stream (an input, or stream1 written 2+ kernels back) before the dependency wait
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
    // phase 1: partial moments over this CTA's 128 elements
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
    // grid barrier (64 co-resident CTAs)
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        atomicAdd(counter, 1u);
        while (atomicAdd(counter, 0u) < gridDim.x) __nanosleep(32);
    }
    __syncthreads();
    __threadfence();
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

// Routing (every CTA, all tokens), then: CTA 0 writes ids/wts and initialises the route table's inverse map to -1;
// all CTAs zero h13/y rows [0, R); CTA t < T computes token t's pre-expert norm (quad-permuted, bf16).
constexpr int RP_CTAS = 64;
__global__ void __launch_bounds__(512) route_prenorm_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
        int* __restrict__ ids, float* __restrict__ wts, const int* __restrict__ local_start_p, int T,
        const float* __restrict__ p, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        float* __restrict__ h13, float* __restrict__ y, int* __restrict__ table) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nroute = (T + 15) / 16;   // CTAs [0, nroute) route 16 tokens each
    if (blockIdx.x < nroute) {
        const int t = blockIdx.x * 16 + warp;
        if (t < T) {
            float sc[8], bs[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int e = k * 32 + lane;
                float l = logits[(size_t)t * 256 + e] * 0.1767766952966369f;
                sc[k] = 1.f / (1.f + expf(-l));
                bs[k] = sc[k] + bias[e];
            }
            float tot = 0.f, my_s = 0.f; int my_e = 0;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float best = -1e30f; int be = 1 << 30;
                #pragma unroll
                for (int k = 0; k < 8; k++) { int e = k * 32 + lane; if (bs[k] > best || (bs[k] == best && e < be)) { best = bs[k]; be = e; } }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float ob = __shfl_xor_sync(0xffffffffu, best, o); int oe = __shfl_xor_sync(0xffffffffu, be, o);
                    if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
                }
                float sv = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; k++) if (k * 32 + lane == be) { sv = sc[k]; bs[k] = -1e30f; }
                sv = __shfl_sync(0xffffffffu, sv, be & 31);
                if (lane == r) { my_s = sv; my_e = be; }
                tot += sv;
            }
            if (lane < 8) { ids[t * 8 + lane] = my_e; wts[t * 8 + lane] = my_s / (tot + 1e-15f); }
        }
        if (blockIdx.x == 0) for (int i = tid; i < T * 8; i += 512) table[1 + 256 + i] = -1;
        return;
    }
    for (int t = blockIdx.x - nroute; t < T; t += gridDim.x - nroute) {
        const int i0 = tid * 8;
        float v[8];
        const float* pr = p + (size_t)t * 4096 + i0;
        *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss += v[k] * v[k];
        float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        #pragma unroll
        for (int k = 0; k < 8; k += 4) {
            int kk = i0 + k;
            int quad = kk >> 6, w = kk & 63, j = w >> 4, qq = (w >> 2) & 3;
            int pp = quad * 64 + qq * 16 + j * 4;
            __align__(8) __nv_bfloat162 hv[2];
            hv[0] = __floats2bfloat162_rn(v[k] * r * gain[kk], v[k + 1] * r * gain[kk + 1]);
            hv[1] = __floats2bfloat162_rn(v[k + 2] * r * gain[kk + 2], v[k + 3] * r * gain[kk + 3]);
            *(uint2*)(pn + (size_t)t * 4096 + pp) = *(uint2*)hv;
        }
        __syncthreads();
    }
}

// Routing: sigmoid(logit * m); top-8 of (score + bias); weights = score / sum. One warp per token.
__global__ void routing_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                               int* __restrict__ ids, float* __restrict__ wts, int T, int ld, int lo_off) {
    PDL_WAIT(); PDL_TRIGGER();
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (gw >= T) return;
    float sc[8], bs[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int e = k * 32 + lane;
        const float* lr = logits + (size_t)gw * ld + e;
        float l = (lo_off ? lr[0] + lr[lo_off] : lr[0]) * 0.1767766952966369f;
        sc[k] = 1.f / (1.f + expf(-l));
        bs[k] = sc[k] + bias[e];
    }
    float sel_s[8]; int sel_e[8];
    float tot = 0.f;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        float best = -1e30f; int be = 1 << 30;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int e = k * 32 + lane;
            if (bs[k] > best || (bs[k] == best && e < be)) { best = bs[k]; be = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ob = __shfl_xor_sync(0xffffffffu, best, o);
            int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
        }
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (k * 32 + lane == be) { s = sc[k]; bs[k] = -1e30f; }
        }
        s = __shfl_sync(0xffffffffu, s, be & 31);
        sel_s[r] = s; sel_e[r] = be; tot += s;
    }
    if (lane < 8) {
        float s = 0.f; int e = 0;
        #pragma unroll
        for (int r = 0; r < 8; r++) if (r == lane) { s = sel_s[r]; e = sel_e[r]; }
        ids[gw * 8 + lane] = e;
        wts[gw * 8 + lane] = s / (tot + 1e-15f);
    }
}




DEV void mma16816r(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
DEV uint4 ldg_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

constexpr int NEXP = 32;
constexpr int MAXR = 256;     // max local routes handled (T <= 32)
constexpr int QB = 576;       // bytes per (slab, quad): 512 codes + 64 scales

struct Routes {
    int n_active;
    int active[NEXP];         // active local experts, ascending
    int count[NEXP];
    int start[NEXP];          // offset into rt[] per expert
    int rt[MAXR];             // route index (token*8 + slot), grouped by expert
};

// every CTA builds the same table from ids; route r = t*8+k is local if (ids - local_start) mod 256 < 32
DEV void build_routes(Routes& R, const int* ids, int T, int local_start) {
    // Deterministic: routes grouped by expert, ascending route index within an expert, so every CTA and
    // kernel agrees on compact rows. Warp w ranks entries [32w, 32w+32) with match_any, then adds the
    // same-expert counts of earlier warps. Needs blockDim >= T*8 (T*8 <= 256 <= 512 threads).
    __shared__ int wcnt[8][NEXP];
    const int n = T * 8;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int k = threadIdx.x; k < 8 * NEXP; k += blockDim.x) (&wcnt[0][0])[k] = 0;
    __syncthreads();
    int e = 255, rank = 0;
    const int i = threadIdx.x;
    if (warp < 8) {
        if (i < n) e = ((ids[i] - local_start) % 256 + 256) % 256;
        unsigned m = __match_any_sync(0xffffffffu, e);
        rank = __popc(m & ((1u << lane) - 1));
        if (e < NEXP && rank == 0) wcnt[warp][e] = __popc(m);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int cnt = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) cnt += wcnt[w][lane];
        int inc = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        R.count[lane] = cnt;
        R.start[lane] = inc - cnt;
        unsigned act = __ballot_sync(0xffffffffu, cnt > 0);
        if (cnt > 0) R.active[__popc(act & ((1u << lane) - 1))] = lane;
        if (lane == 0) R.n_active = __popc(act);
    }
    __syncthreads();
    if (warp < 8 && e < NEXP) {
        int pos = R.start[e] + rank;
        for (int w = 0; w < warp; w++) pos += wcnt[w][e];
        R.rt[pos] = i;
    }
    __syncthreads();
}

// Decode one 32-bit word of 8 E2M1 codes (layout from triton_kernels hopper_value) into four
// bf16x2 values scaled by 2^-126 (exact), then multiply by the block scales (sf * 2^119).
DEV uint32_t mulhi(uint32_t a, uint32_t b) { uint32_t d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DEV void decode8(uint32_t w, uint32_t s_lo, uint32_t s_hi, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t M = 0x81C081C0u;
    uint32_t p0 = w & M;
    uint32_t p1 = (w * 8u) & M;
    uint32_t p2 = (w * 64u) & M;
    uint32_t t1 = w * 2u, t2 = mulhi(w, 1u << 29), t3 = mulhi(w, 1u << 25);   // w<<1, w>>3, w>>7
    uint32_t p3 = (t1 & 0x80008000u) | (t2 & 0x01800180u) | (t3 & 0x00400040u);
    r0 = hmul2(p0, s_lo);   // row r,   k 4q, 4q+1
    r1 = hmul2(p1, s_hi);   // row r+8, k 4q, 4q+1
    r2 = hmul2(p2, s_lo);   // row r,   k 4q+2, 4q+3
    r3 = hmul2(p3, s_hi);   // row r+8, k 4q+2, 4q+3
}

// E5M3 scale byte i of word w -> bf16x2 (both halves) of sf * 2^119
DEV uint32_t scale_b(uint32_t w, uint32_t sel) { return imad(__byte_perm(w, 0u, sel), 0x00100010u, 0x76007600u); }

template <bool UP>
struct MoeCtx {
    const Routes* R;
    const __nv_bfloat16* xin;
    float* out;
    const float* gs;
};

constexpr int QPB = 16;   // quads per K band (band = 1024 K)

template <bool UP, int NT>
DEV void flush_acc(const MoeCtx<UP>& C, int e, int slab, float (&acc)[4][4], int lane) {
    constexpr int OUTW = UP ? 8192 : 4096;
    const int r = lane >> 2, q = lane & 3;
    const Routes& R = *C.R;
    const int ne = R.count[e], st = R.start[e];
    const float g = C.gs[e];
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int j = t * 8 + q * 2 + h;
            if (j < ne) {
                float* o = C.out + (size_t)(st + j) * OUTW;
                if (UP) {
                    red_add(o + slab * 8 + r, acc[t][h] * g);
                    red_add(o + 4096 + slab * 8 + r, acc[t][2 + h] * g);
                } else {
                    red_add(o + slab * 16 + r, acc[t][h] * g);
                    red_add(o + slab * 16 + 8 + r, acc[t][2 + h] * g);
                }
            }
        }
        acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    }
}

// n consecutive quads (same expert e, same slab, same band) from shared memory at qp; quad index q0.
template <bool UP, int NT>
DEV void run_quads(const __nv_bfloat16* const (&brow)[4], const unsigned char* qp, int n, int q0,
                   float (&acc)[4][4], int lane) {
    const int r = lane >> 2;
    #pragma unroll 2
    for (int k = 0; k < n; k++) {
        const unsigned char* p = qp + k * QB;
        const int quad = q0 + k;
        uint4 bc[NT][2];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (brow[t]) { bc[t][0] = ldg_nc_v4(brow[t] + quad * 64); bc[t][1] = ldg_nc_v4(brow[t] + quad * 64 + 8); }
            else { bc[t][0] = make_uint4(0, 0, 0, 0); bc[t][1] = make_uint4(0, 0, 0, 0); }
        }
        uint4 wv = *(const uint4*)(p + lane * 16);
        uint2 sv = *(const uint2*)(p + 512 + r * 8);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint32_t sw = j < 2 ? sv.x : sv.y;
            uint32_t b0sel = (j & 1) * 2;
            uint32_t s_lo = scale_b(sw, 0x4440u | b0sel);
            uint32_t s_hi = scale_b(sw, 0x4440u | (b0sel + 1));
            uint32_t a0, a1, a2, a3;
            decode8(words[j], s_lo, s_hi, a0, a1, a2, a3);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                uint32_t b0 = j == 0 ? bc[t][0].x : j == 1 ? bc[t][0].z : j == 2 ? bc[t][1].x : bc[t][1].z;
                uint32_t b1 = j == 0 ? bc[t][0].y : j == 1 ? bc[t][0].w : j == 2 ? bc[t][1].y : bc[t][1].w;
                mma16816r(acc[t], a0, a1, a2, a3, b0, b1);
            }
        }
    }
}

// NVFP4 stream-K GEMV over (active expert, K band, slab, quad-in-band); weights packed in that order.
//  UP = true:  W13 (512 slabs, gate rows in mma rows 0-7, up rows in 8-15), x = xin[token], out = h13[route][8192]
//  UP = false: W2 (256 slabs), x = xin[route], out = y[route][4096]
template <bool UP, int NW, int S, int UPS>
__global__ void __launch_bounds__(NW * 32, 1)
moe_gemv_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
                const int* __restrict__ ids, const int* __restrict__ local_start_p, float* __restrict__ out, int T,
                int* __restrict__ table, float* __restrict__ zero_h13, float* __restrict__ zero_y, unsigned int* __restrict__ bar_ctr) {
    PDL_WAIT(); PDL_TRIGGER();
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int NSLAB = UP ? 512 : 256;
    constexpr int NQ = 64;
    constexpr int SLOT = UPS * QB;
    constexpr int PER_BAND = NSLAB * QPB;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* ring = smem;
    uint64_t* bars = (uint64_t*)(smem + NW * S * SLOT);
    Routes& R = *(Routes*)(smem + NW * S * SLOT + NW * S * 8);
    build_routes(R, ids, T, local_start_p[0]);
    if (UP && blockIdx.x == 0 && table) {
        // route table for the follow-up kernels: [0] = R, [1..] = route id per compact row; inv[slot] = compact row or -1
        int nr = R.start[NEXP - 1] + R.count[NEXP - 1];
        if (threadIdx.x == 0) table[0] = nr;
        for (int i = threadIdx.x; i < nr; i += blockDim.x) { table[1 + i] = R.rt[i]; table[1 + MAXR + R.rt[i]] = i; }
    }
    const int A = R.n_active;
    const int per_e = NSLAB * NQ;
    const int ub = A * per_e;
    const int cbeg = (int)((long)ub * blockIdx.x / gridDim.x), cend = (int)((long)ub * (blockIdx.x + 1) / gridDim.x);
    const int wlen = cend - cbeg;
    const int wbeg = cbeg + (int)((long)wlen * warp / NW), wend = cbeg + (int)((long)wlen * (warp + 1) / NW);
    const int nst = (wend - wbeg + UPS - 1) / UPS;
    unsigned char* myring = ring + (size_t)warp * S * SLOT;
    uint64_t* mybar = bars + warp * S;
    const size_t ebytes = (size_t)per_e * QB;

    auto issue = [&](int i) {
        int u0 = wbeg + i * UPS, u1 = min(wend, u0 + UPS);
        int slot = i % S;
        uint32_t bar = smem_u32(&mybar[slot]);
        uint32_t dst = smem_u32(myring + slot * SLOT);
        mbar_expect_tx(bar, (uint32_t)(u1 - u0) * QB);
        while (u0 < u1) {
            int a = u0 / per_e, off = u0 % per_e;
            int n = min(u1 - u0, per_e - off);
            const uint8_t* src = wp + (size_t)R.active[a] * ebytes + (size_t)off * QB;
            bulk_g2s(dst, src, (uint32_t)n * QB, bar);
            dst += n * QB; u0 += n;
        }
    };
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nst; i++) issue(i);
    }
    __syncwarp();
    if (zero_h13) {
        // zero h13 / y rows [0, R) across the grid, then a grid barrier (1 CTA/SM, all co-resident)
        const int nr = R.start[NEXP - 1] + R.count[NEXP - 1];
        const size_t n4 = (size_t)nr * (8192 + 4096) / 4, h4 = (size_t)nr * 8192 / 4;
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
            if (i < h4) ((float4*)zero_h13)[i] = z; else ((float4*)zero_y)[i - h4] = z;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            atomicAdd(bar_ctr, 1u);
            while (atomicAdd(bar_ctr, 0u) < gridDim.x) __nanosleep(64);
        }
        __syncthreads();
        __threadfence();
    }
    if (wbeg >= wend) return;

    MoeCtx<UP> C{&R, xin, out, gs};
    const int r = lane >> 2, q = lane & 3;
    float acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    // cursor: expert index a, band, slab, quad-in-band ql
    int u = wbeg;
    int a = u / per_e, rem = u % per_e;
    int band = rem / PER_BAND; rem %= PER_BAND;
    int slab = rem / QPB, ql = rem % QPB;
    int e = R.active[a];
    int nt = (R.count[e] + 7) >> 3;
    const __nv_bfloat16* brow[4];
    auto set_rows = [&]() {
        const int ne = R.count[e], st = R.start[e];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            int j = t * 8 + r;
            brow[t] = nullptr;
            if (j < ne) {
                int row = UP ? (R.rt[st + j] >> 3) : (st + j);
                brow[t] = xin + (size_t)row * 4096 + q * 16;
            }
        }
    };
    set_rows();
    for (int i = 0; i < nst; i++) {
        int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        const unsigned char* sp = myring + slot * SLOT;
        const int ubase = wbeg + i * UPS;
        const int u1 = min(wend, ubase + UPS);
        while (u < u1) {
            int n = min(u1 - u, QPB - ql);   // stay inside one (slab, band) segment
            const unsigned char* qp = sp + (u - ubase) * QB;
            const int q0 = band * QPB + ql;
            if (nt <= 1) run_quads<UP, 1>(brow, qp, n, q0, acc, lane);
            else if (nt == 2) run_quads<UP, 2>(brow, qp, n, q0, acc, lane);
            else if (nt == 3) run_quads<UP, 3>(brow, qp, n, q0, acc, lane);
            else run_quads<UP, 4>(brow, qp, n, q0, acc, lane);
            u += n; ql += n;
            if (ql == QPB) {
                if (nt <= 1) flush_acc<UP, 1>(C, e, slab, acc, lane);
                else if (nt == 2) flush_acc<UP, 2>(C, e, slab, acc, lane);
                else flush_acc<UP, 4>(C, e, slab, acc, lane);
                ql = 0;
                if (++slab == NSLAB) {
                    slab = 0;
                    if (++band == NQ / QPB) {
                        band = 0;
                        if (u < wend) { ++a; e = R.active[a]; nt = (R.count[e] + 7) >> 3; set_rows(); }
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0 && i + S < nst) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
    }
    if (ql != 0) flush_acc<UP, 4>(C, e, slab, acc, lane);
}

// inter[row][p] = bf16(silu(h13[row][k]) * h13[row][4096 + k]) for compact rows row < R (table[0]);
// p quad-permuted from k. One block (512 threads) per row slot.
__global__ void silu_mul_kernel(const float* __restrict__ h13, const int* __restrict__ table, __nv_bfloat16* __restrict__ inter) {
    PDL_WAIT(); PDL_TRIGGER();
    const int row = blockIdx.x;
    if (row >= table[0]) return;
    const float* g = h13 + (size_t)row * 8192;
    int p0 = threadIdx.x * 8;
    __align__(16) __nv_bfloat16 o[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int p = p0 + i;
        int quad = p >> 6, w = p & 63, qq = w >> 4, j = (w >> 2) & 3, ii = w & 3;
        int k = quad * 64 + j * 16 + qq * 4 + ii;
        float gt = g[k], up = g[4096 + k];
        o[i] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
    }
    *(uint4*)(inter + (size_t)row * 4096 + p0) = *(uint4*)o;
}

// out[t][k] = bf16( sum over local routes of w * z * rsqrt(mean(z^2) + 1e-8) ), z = y[row] * post_w.
// One block (512 threads) per token, 8 values per thread.
__global__ void moe_finalize_kernel(const float* __restrict__ y, const int* __restrict__ table, const float* __restrict__ wts,
                                    const float* __restrict__ post_w, __nv_bfloat16* __restrict__ out) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[16];
    const int t = blockIdx.x, k0 = threadIdx.x * 8;
    float accv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) accv[i] = 0.f;
    float pw[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) pw[i] = post_w[k0 + i];
    const int* inv = table + 1 + MAXR;
    for (int s = 0; s < 8; s++) {
        int row = inv[t * 8 + s];
        if (row < 0) continue;
        float z[8];
        const float* yr = y + (size_t)row * 4096 + k0;
        float4 v0 = *(const float4*)yr, v1 = *(const float4*)(yr + 4);
        z[0] = v0.x; z[1] = v0.y; z[2] = v0.z; z[3] = v0.w; z[4] = v1.x; z[5] = v1.y; z[6] = v1.z; z[7] = v1.w;
        float ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) { z[i] *= pw[i]; ss += z[i] * z[i]; }
        ss = warp_sum(ss);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = ss;
        __syncthreads();
        float tot = 0.f;
        #pragma unroll
        for (int w = 0; w < 16; w++) tot += sh[w];
        float sc = wts[t * 8 + s] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
        #pragma unroll
        for (int i = 0; i < 8; i++) accv[i] += z[i] * sc;
    }
    __align__(16) __nv_bfloat16 o[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) o[i] = __float2bfloat16(accv[i]);
    *(uint4*)(out + (size_t)t * 4096 + k0) = *(uint4*)o;
}

// x [T, 4096] bf16 -> quad-permuted copy
__global__ void permute_x_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xp) {
    PDL_WAIT(); PDL_TRIGGER();
    const int t = blockIdx.x;
    for (int p = threadIdx.x; p < 4096; p += blockDim.x) {
        int quad = p >> 6, w = p & 63, qq = w >> 4, j = (w >> 2) & 3, ii = w & 3;
        int k = quad * 64 + j * 16 + qq * 4 + ii;
        xp[(size_t)t * 4096 + p] = x[(size_t)t * 4096 + k];
    }
}

#define MOE_CFG 16, 2, 8
void moe_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor xp, torch::Tensor ids, torch::Tensor ls, torch::Tensor h13, torch::Tensor table,
            torch::Tensor y, torch::Tensor bar) {
    int T = ids.size(0);
    auto k = moe_gemv_kernel<true, MOE_CFG>;
    constexpr int NW = 16, S = 2, UPS = 8;
    size_t sm = (size_t)NW * S * UPS * QB + NW * S * 8 + sizeof(Routes);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(NW * 32), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)xp.data_ptr(), ids.data_ptr<int>(), ls.data_ptr<int>(), h13.data_ptr<float>(), T, table.data_ptr<int>(),
        h13.data_ptr<float>(), y.data_ptr<float>(), (unsigned int*)bar.data_ptr<float>());
}
void moe_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor ids, torch::Tensor ls, torch::Tensor y) {
    int T = ids.size(0);
    auto k = moe_gemv_kernel<false, MOE_CFG>;
    constexpr int NW = 16, S = 2, UPS = 8;
    size_t sm = (size_t)NW * S * UPS * QB + NW * S * 8 + sizeof(Routes);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(NW * 32), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)inter.data_ptr(), ids.data_ptr<int>(), ls.data_ptr<int>(), y.data_ptr<float>(), T, (int*)nullptr,
        (float*)nullptr, (float*)nullptr, (unsigned int*)nullptr);
}
void silu_mul(torch::Tensor h13, torch::Tensor table, torch::Tensor inter) {
    launch_pdl(silu_mul_kernel, dim3(inter.size(0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), h13.data_ptr<float>(), table.data_ptr<int>(),
        (__nv_bfloat16*)inter.data_ptr());
}
void moe_finalize(torch::Tensor y, torch::Tensor table, torch::Tensor wts, torch::Tensor post_w, torch::Tensor out) {
    int T = out.size(0);
    launch_pdl(moe_finalize_kernel, dim3(T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), y.data_ptr<float>(), table.data_ptr<int>(),
        wts.data_ptr<float>(), post_w.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
}
void permute_x(torch::Tensor x, torch::Tensor xp) {
    launch_pdl(permute_x_kernel, dim3(x.size(0)), dim3(256), 0, at::cuda::getCurrentCUDAStream(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)xp.data_ptr());
}

// ---------------------------------------------------------------------------------------------
// T <= 32 MoE, v2. route_prep: routing + compact route table + pre-expert norm. Expert kernels take
// whole 16-row slabs over the full K per warp (no split-K, no atomics, no zeroing): w13 applies
// SiLU*up in its epilogue (bf16 inter), w2 writes z = y*gs*post_w and per-slab partial sums of z^2.
// Weights slab-major: [32 experts][NS slabs][64 quads][576 B].
// ---------------------------------------------------------------------------------------------
struct RTab {
    int n_active, n_routes;
    int active[NEXP];      // ascending local expert ids
    int count[NEXP];       // routes per local expert id
    int start[NEXP];       // first compact row per local expert id
    int rt[MAXR];          // compact row -> route id (t*8+k)
    int inv[MAXR];         // route id -> compact row or -1
};
constexpr int RTAB_INTS = sizeof(RTab) / 4;

DEV uint32_t f2ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
// One warp: top-8 of sigmoid(logit * m) + bias for one token; lane r < 8 gets pick r (expert, score / sum).
// Keys: order-preserving score bits (low 8 dropped) | (255 - e): one redux.max per pick, ties -> lower e.
DEV void warp_top8(const float* __restrict__ lg, const float* __restrict__ bias, int lane, int& my_e, float& my_w) {
    float sc[8]; uint32_t key[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int e = k * 32 + lane;
        const float l = __ldcg(lg + e) * 0.1767766952966369f;
        sc[k] = 1.f / (1.f + expf(-l));
        key[k] = (f2ord(sc[k] + bias[e]) & 0xFFFFFF00u) | (uint32_t)(255 - e);
    }
    float tot = 0.f, ms = 0.f; int me = 0;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        const uint32_t lm = max(max(max(key[0], key[1]), max(key[2], key[3])), max(max(key[4], key[5]), max(key[6], key[7])));
        const uint32_t gm = __reduce_max_sync(0xffffffffu, lm);
        const int e = 255 - (int)(gm & 0xFFu);
        const int owner = e & 31, kk = e >> 5;
        float sv = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) if (lane == owner && k == kk) { sv = sc[k]; key[k] = 0u; }
        sv = __shfl_sync(0xffffffffu, sv, owner);
        if (lane == r) { me = e; ms = sv; }
        tot += sv;
    }
    my_e = me; my_w = ms / (tot + 1e-15f);
}
// CTA-wide (>= 256 threads): compact route table from sids[0 .. T*8). Deterministic: grouped by expert,
// ascending route id inside an expert.
DEV void build_rtab(const int* sids, int T, int ls, RTab& R, int (*wcnt)[NEXP]) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int k = tid; k < 8 * NEXP; k += blockDim.x) (&wcnt[0][0])[k] = 0;
    __syncthreads();
    const int n = T * 8;
    int e = 255, rank = 0;
    if (warp < 8) {
        if (tid < n) e = ((sids[tid] - ls) % 256 + 256) % 256;
        const unsigned m = __match_any_sync(0xffffffffu, e);
        rank = __popc(m & ((1u << lane) - 1));
        if (e < NEXP && rank == 0) wcnt[warp][e] = __popc(m);
    }
    __syncthreads();
    if (tid < 32) {
        int cnt = 0;
        #pragma unroll
        for (int w = 0; w < 8; w++) cnt += wcnt[w][lane];
        int inc = cnt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        R.count[lane] = cnt;
        R.start[lane] = inc - cnt;
        const unsigned act = __ballot_sync(0xffffffffu, cnt > 0);
        if (cnt > 0) R.active[__popc(act & ((1u << lane) - 1))] = lane;
        if (lane == 31) { R.n_active = __popc(act); R.n_routes = inc; }
    }
    __syncthreads();
    if (warp < 8 && tid < n) {
        if (e < NEXP) {
            int pos = R.start[e] + rank;
            for (int w = 0; w < warp; w++) pos += wcnt[w][e];
            R.rt[pos] = tid;
            R.inv[tid] = pos;
        } else {
            R.inv[tid] = -1;
        }
    }
    __syncthreads();
}
// routes for T tokens into R (smem), by all warps of the CTA; picks also into ids/wts when given
DEV void cta_route(const float* __restrict__ logits, const float* __restrict__ bias, int T, int ls, RTab& R, int* sids,
                   int (*wcnt)[NEXP], int* __restrict__ ids, float* __restrict__ wts) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int t = warp; t < T; t += nw) {
        int me; float mw;
        warp_top8(logits + (size_t)t * 256, bias, lane, me, mw);
        if (lane < 8) {
            sids[t * 8 + lane] = me;
            if (ids) { ids[t * 8 + lane] = me; wts[t * 8 + lane] = mw; }
        }
    }
    __syncthreads();
    build_rtab(sids, T, ls, R, wcnt);
}

__global__ void __launch_bounds__(512) route_prep_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
        int* __restrict__ ids, float* __restrict__ wts, const int* __restrict__ local_start_p, int T,
        const float* __restrict__ p, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn, int* __restrict__ tabg) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    __shared__ int sids[MAXR];
    __shared__ int wcnt[8][NEXP];
    __shared__ int st_s[NEXP];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    RTab* tab = (RTab*)tabg;
    if (blockIdx.x == 0) {
        for (int t = warp; t < T; t += 16) {
            float sc[8], bs[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int e = k * 32 + lane;
                float l = logits[(size_t)t * 256 + e] * 0.1767766952966369f;
                sc[k] = 1.f / (1.f + expf(-l));
                bs[k] = sc[k] + bias[e];
            }
            float tot = 0.f, my_s = 0.f; int my_e = 0;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                float best = -1e30f; int be = 1 << 30;
                #pragma unroll
                for (int k = 0; k < 8; k++) { int e = k * 32 + lane; if (bs[k] > best || (bs[k] == best && e < be)) { best = bs[k]; be = e; } }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float ob = __shfl_xor_sync(0xffffffffu, best, o); int oe = __shfl_xor_sync(0xffffffffu, be, o);
                    if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
                }
                float sv = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; k++) if (k * 32 + lane == be) { sv = sc[k]; bs[k] = -1e30f; }
                sv = __shfl_sync(0xffffffffu, sv, be & 31);
                if (lane == r) { my_s = sv; my_e = be; }
                tot += sv;
            }
            if (lane < 8) { ids[t * 8 + lane] = my_e; wts[t * 8 + lane] = my_s / (tot + 1e-15f); sids[t * 8 + lane] = my_e; }
        }
        for (int k = tid; k < 8 * NEXP; k += 512) (&wcnt[0][0])[k] = 0;
        __syncthreads();
        // deterministic compact rows: grouped by expert, ascending route id inside an expert
        const int n = T * 8, ls = local_start_p[0];
        int e = 255, rank = 0;
        if (warp < 8) {
            if (tid < n) e = ((sids[tid] - ls) % 256 + 256) % 256;
            unsigned m = __match_any_sync(0xffffffffu, e);
            rank = __popc(m & ((1u << lane) - 1));
            if (e < NEXP && rank == 0) wcnt[warp][e] = __popc(m);
        }
        __syncthreads();
        if (tid < 32) {
            int cnt = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) cnt += wcnt[w][lane];
            int inc = cnt;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
            tab->count[lane] = cnt;
            tab->start[lane] = inc - cnt;
            st_s[lane] = inc - cnt;
            unsigned act = __ballot_sync(0xffffffffu, cnt > 0);
            if (cnt > 0) tab->active[__popc(act & ((1u << lane) - 1))] = lane;
            if (lane == 31) { tab->n_active = __popc(act); tab->n_routes = inc; }
        }
        __syncthreads();
        if (warp < 8 && tid < n) {
            if (e < NEXP) {
                int pos = st_s[e] + rank;
                for (int w = 0; w < warp; w++) pos += wcnt[w][e];
                tab->rt[pos] = tid;
                tab->inv[tid] = pos;
            } else {
                tab->inv[tid] = -1;
            }
        }
        return;
    }
    const int t = blockIdx.x - 1;
    const int i0 = tid * 8;
    float v[8];
    const float* pr = p + (size_t)t * 4096 + i0;
    *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += v[k] * v[k];
    float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        int kk = i0 + k;
        int quad = kk >> 6, w = kk & 63, j = w >> 4, qq = (w >> 2) & 3;
        int pp = quad * 64 + qq * 16 + j * 4;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(v[k] * r * gain[kk], v[k + 1] * r * gain[kk + 1]);
        hv[1] = __floats2bfloat162_rn(v[k + 2] * r * gain[kk + 2], v[k + 3] * r * gain[kk + 3]);
        *(uint2*)(pn + (size_t)t * 4096 + pp) = *(uint2*)hv;
    }
}

constexpr int M_QS = 4;                 // quads per ring stage (2304 B)

template <int NT>
DEV void moe2_epi_up(const RTab& R, int e, int s, float g, float (&acc)[4][4], int lane, __nv_bfloat16* __restrict__ inter) {
    const int r = lane >> 2, q = lane & 3;
    const int ne = R.count[e], st = R.start[e];
    const int k = s * 8 + r, rem = k & 63;
    const int p = (k & ~63) + ((rem >> 2) & 3) * 16 + (rem >> 4) * 4 + (rem & 3);   // quad-permuted position of k
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int j = t * 8 + q * 2 + h;
            if (j < ne) {
                float gt = acc[t][h] * g, up = acc[t][2 + h] * g;
                inter[(size_t)(st + j) * 4096 + p] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
            }
        }
        acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    }
}

template <int NT>
DEV void moe2_epi_down(const RTab& R, int e, int s, float g, const float* __restrict__ pw, float (&acc)[4][4], int lane,
                       float* __restrict__ z, float* __restrict__ ssp) {
    const int r = lane >> 2, q = lane & 3;
    const int ne = R.count[e], st = R.start[e];
    const int row0 = s * 16 + r, row1 = row0 + 8;
    const float w0 = pw[row0] * g, w1 = pw[row1] * g;
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int j = t * 8 + q * 2 + h;
            const float z0 = acc[t][h] * w0, z1 = acc[t][2 + h] * w1;
            float ss = z0 * z0 + z1 * z1;
            ss += __shfl_xor_sync(0xffffffffu, ss, 4);
            ss += __shfl_xor_sync(0xffffffffu, ss, 8);
            ss += __shfl_xor_sync(0xffffffffu, ss, 16);
            if (j < ne) {
                float* zr = z + (size_t)(st + j) * 4096;
                zr[row0] = z0; zr[row1] = z1;
                if (r == 0) ssp[(size_t)(st + j) * 256 + s] = ss;
            }
        }
        acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    }
}

// UP: w13 slabs (8 gate + 8 up rows), x = pn[token], out = inter[compact row] (quad-permuted, bf16).
// !UP: w2 slabs (16 rows), x = inter[compact row], out = z, ssp. Units (active expert, slab) are split
// evenly over CTAs, then over warps; each warp streams its units' quads through its own TMA ring.
template <bool UP, int NW, int S>
__global__ void __launch_bounds__(NW * 32, 2)
moe2_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
            const int* __restrict__ tabg, __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp,
            const float* __restrict__ post_w) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    constexpr int SPU = 64 / M_QS;      // stages per unit
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* myring = smem + (size_t)warp * S * SLOT;
    uint64_t* mybar = (uint64_t*)(smem + NW * S * SLOT) + warp * S;
    RTab& R = *(RTab*)(smem + NW * S * SLOT + NW * S * 8);
    // the route table comes from route_prep: the kernel before (UP) or two before (!UP; complete once
    // this grid launches, since the w13 grid triggers only after its own wait)
    if (UP) PDL_WAIT();
    for (int i = threadIdx.x; i < RTAB_INTS; i += blockDim.x) ((int*)&R)[i] = __ldcg(tabg + i);
    __syncthreads();
    if (UP) PDL_TRIGGER();
    const int A = R.n_active;
    const int U = A * NS;
    const int cbeg = (int)((long)U * blockIdx.x / gridDim.x), cend = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int len = cend - cbeg;
    const int wbeg = cbeg + len * warp / NW, wend = cbeg + len * (warp + 1) / NW;
    const int nst = (wend - wbeg) * SPU;
    auto issue = [&](int i) {
        const int gq = wbeg * 64 + i * M_QS;
        const int u = gq >> 6, quad = gq & 63;
        const int a = u / NS, sl = u - a * NS;
        const int slot = i % S;
        const uint32_t bar = smem_u32(&mybar[slot]);
        mbar_expect_tx(bar, SLOT);
        bulk_g2s(smem_u32(myring + slot * SLOT), wp + (((size_t)R.active[a] * NS + sl) * 64 + quad) * QB, SLOT, bar);
    };
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nst; i++) issue(i);
    }
    __syncwarp();
    if (!UP) { PDL_WAIT(); PDL_TRIGGER(); }
    if (nst == 0) return;
    const int r = lane >> 2, q = lane & 3;
    float acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    int a = wbeg / NS, sl = wbeg - (wbeg / NS) * NS;
    int e = R.active[a], ne = R.count[e], nt = (ne + 7) >> 3;
    float g = gs[e];
    const __nv_bfloat16* brow[4];
    auto set_rows = [&]() {
        const int st = R.start[e];
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            const int j = t * 8 + r;
            brow[t] = nullptr;
            if (j < ne) brow[t] = xin + (size_t)(UP ? (R.rt[st + j] >> 3) : (st + j)) * 4096 + q * 16;
        }
    };
    set_rows();
    int qi = 0;
    for (int i = 0; i < nst; i++) {
        const int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        const unsigned char* sp = myring + slot * SLOT;
        if (nt <= 1) run_quads<UP, 1>(brow, sp, M_QS, qi, acc, lane);
        else if (nt == 2) run_quads<UP, 2>(brow, sp, M_QS, qi, acc, lane);
        else if (nt == 3) run_quads<UP, 3>(brow, sp, M_QS, qi, acc, lane);
        else run_quads<UP, 4>(brow, sp, M_QS, qi, acc, lane);
        __syncwarp();
        if (lane == 0 && i + S < nst) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
        qi += M_QS;
        if (qi == 64) {
            if (UP) {
                if (nt <= 1) moe2_epi_up<1>(R, e, sl, g, acc, lane, inter);
                else if (nt == 2) moe2_epi_up<2>(R, e, sl, g, acc, lane, inter);
                else if (nt == 3) moe2_epi_up<3>(R, e, sl, g, acc, lane, inter);
                else moe2_epi_up<4>(R, e, sl, g, acc, lane, inter);
            } else {
                if (nt <= 1) moe2_epi_down<1>(R, e, sl, g, post_w, acc, lane, z, ssp);
                else if (nt == 2) moe2_epi_down<2>(R, e, sl, g, post_w, acc, lane, z, ssp);
                else if (nt == 3) moe2_epi_down<3>(R, e, sl, g, post_w, acc, lane, z, ssp);
                else moe2_epi_down<4>(R, e, sl, g, post_w, acc, lane, z, ssp);
            }
            qi = 0;
            if (++sl == NS) {
                sl = 0;
                if (++a < A) { e = R.active[a]; ne = R.count[e]; nt = (ne + 7) >> 3; g = gs[e]; set_rows(); }
            }
        }
    }
}

// out[t][k] = bf16( sum over local routes of wts * z[row][k] * rsqrt(sum(ssp[row][:]) / 4096 + 1e-8) )
__global__ void __launch_bounds__(512) moe2_finalize_kernel(const float* __restrict__ z, const float* __restrict__ ssp,
        const int* __restrict__ tabg, const float* __restrict__ wts, __nv_bfloat16* __restrict__ out) {
    __shared__ float shs[8][16];
    __shared__ float coef[8];
    __shared__ int rows[8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const RTab* tab = (const RTab*)tabg;
    if (tid < 8) rows[tid] = __ldcg(&tab->inv[t * 8 + tid]);
    PDL_WAIT(); PDL_TRIGGER();
    __syncthreads();
    // each warp w < 8 sums slot w's 256 partials
    if (warp < 8) {
        const int row = rows[warp];
        float sum = 0.f;
        if (row >= 0) {
            const float* sp = ssp + (size_t)row * 256;
            #pragma unroll
            for (int i = 0; i < 8; i++) sum += sp[i * 32 + lane];
        }
        sum = warp_sum(sum);
        if (lane == 0) coef[warp] = row >= 0 ? wts[t * 8 + warp] * rsqrtf(sum * (1.f / 4096.f) + 1e-8f) : 0.f;
    }
    __syncthreads();
    const int k0 = tid * 8;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    #pragma unroll
    for (int sl = 0; sl < 8; sl++) {
        const int row = rows[sl];
        if (row < 0) continue;
        const float c = coef[sl];
        const float* zr = z + (size_t)row * 4096 + k0;
        float4 v0 = *(const float4*)zr, v1 = *(const float4*)(zr + 4);
        acc[0] += c * v0.x; acc[1] += c * v0.y; acc[2] += c * v0.z; acc[3] += c * v0.w;
        acc[4] += c * v1.x; acc[5] += c * v1.y; acc[6] += c * v1.z; acc[7] += c * v1.w;
    }
    __align__(16) __nv_bfloat16 o[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) o[i] = __float2bfloat16(acc[i]);
    *(uint4*)(out + (size_t)t * 4096 + k0) = *(uint4*)o;
}


__global__ void __launch_bounds__(512) prenorm_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
        int* __restrict__ ids, float* __restrict__ wts, const int* __restrict__ local_start_p, int T,
        const float* __restrict__ p, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn, int* __restrict__ tabg, int route) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    __shared__ int sids[MAXR];
    __shared__ int wcnt[8][NEXP];
    __shared__ RTab R;
    const int tid = threadIdx.x;
    if (route && blockIdx.x == 0) {
        cta_route(logits, bias, T, local_start_p[0], R, sids, wcnt, ids, wts);
        for (int i = tid; i < RTAB_INTS; i += blockDim.x) tabg[i] = ((const int*)&R)[i];
        return;
    }
    const int t = blockIdx.x - (route ? 1 : 0);
    const int i0 = tid * 8;
    float v[8];
    const float* pr = p + (size_t)t * 4096 + i0;
    *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += v[k] * v[k];
    float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
    #pragma unroll
    for (int k = 0; k < 8; k += 4) {
        int kk = i0 + k;
        int quad = kk >> 6, w = kk & 63, j = w >> 4, qq = (w >> 2) & 3;
        int pp = quad * 64 + qq * 16 + j * 4;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(v[k] * r * gain[kk], v[k + 1] * r * gain[kk + 1]);
        hv[1] = __floats2bfloat162_rn(v[k + 2] * r * gain[kk + 2], v[k + 3] * r * gain[kk + 3]);
        *(uint2*)(pn + (size_t)t * 4096 + pp) = *(uint2*)hv;
    }
}
void prenorm_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls,
                   torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor tab, int64_t route) {
    int T = logits.size(0);
    launch_pdl(prenorm_route_kernel, dim3((route ? 1 : 0) + T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), logits.data_ptr<float>(),
        bias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), ls.data_ptr<int>(), T, p.data_ptr<float>(),
        gain.data_ptr<float>(), (__nv_bfloat16*)pn.data_ptr(), tab.data_ptr<int>(), (int)route);
}

void route_prep(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls,
                torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor tab) {
    int T = logits.size(0);
    launch_pdl(route_prep_kernel, dim3(1 + T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), logits.data_ptr<float>(),
        bias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), ls.data_ptr<int>(), T, p.data_ptr<float>(),
        gain.data_ptr<float>(), (__nv_bfloat16*)pn.data_ptr(), tab.data_ptr<int>());
}
template <bool UP, int NW, int S>
static void moe2_launch(torch::Tensor wp, torch::Tensor gs, torch::Tensor x, torch::Tensor tab, torch::Tensor inter,
                        torch::Tensor z, torch::Tensor ssp, torch::Tensor pw) {
    auto k = moe2_kernel<UP, NW, S>;
    size_t sm = (size_t)NW * S * M_QS * QB + NW * S * 8 + sizeof(RTab);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(NW * 32), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)x.data_ptr(), tab.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr(), z.data_ptr<float>(),
        ssp.data_ptr<float>(), pw.data_ptr<float>());
}
void moe2_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter) {
    moe2_launch<true, 8, 4>(wp, gs, pn, tab, inter, gs, gs, gs);
}
void moe2_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw) {
    moe2_launch<false, 8, 6>(wp, gs, inter, tab, inter, z, ssp, pw);
}
void moe2_finalize(torch::Tensor z, torch::Tensor ssp, torch::Tensor tab, torch::Tensor wts, torch::Tensor out) {
    int T = out.size(0);
    launch_pdl(moe2_finalize_kernel, dim3(T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), z.data_ptr<float>(), ssp.data_ptr<float>(),
        tab.data_ptr<int>(), wts.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
}
int64_t rtab_ints() { return RTAB_INTS; }

// moe3: like moe2, but each warp walks a group of up to G units (same expert) band by band (1024 K),
// so a band's activations stay in L1 across the group's slabs; the next band is prefetched into L1.
DEV void pf_l1(const void* p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }
template <bool UP>
struct M3Cur {           // walks (group, band, unit-in-group, stage) in the same order as the consumer
    int u0, gsz, b, gi, s;
};
template <bool UP>
DEV int m3_gsize(const RTab& R, int u, int wend) {
    constexpr int NS = UP ? 512 : 256;
    const int a = u / NS;
    const int G = R.count[R.active[a]] <= 16 ? 4 : 2;
    return min(min(G, wend - u), NS - (u - a * NS));
}
template <bool UP>
DEV void m3_next(M3Cur<UP>& c, const RTab& R, int wend) {
    if (++c.s < 4) return;
    c.s = 0;
    if (++c.gi < c.gsz) return;
    c.gi = 0;
    if (++c.b < 4) return;
    c.b = 0;
    c.u0 += c.gsz;
    if (c.u0 < wend) c.gsz = m3_gsize<UP>(R, c.u0, wend);
}

template <bool UP, int NT, int G>
DEV void m3_group(const RTab& R, int e, int u0, int gsz, int& i, int nst, int S, unsigned char* myring, uint64_t* mybar,
                  M3Cur<UP>& pc, int wend, const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ xin, float g,
                  __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp, const float* __restrict__ post_w,
                  int lane) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    const int r = lane >> 2, q = lane & 3;
    const int ne = R.count[e], st = R.start[e];
    const __nv_bfloat16* brow[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const int j = t * 8 + r;
        brow[t] = nullptr;
        if (t < NT && j < ne) brow[t] = xin + (size_t)(UP ? (R.rt[st + j] >> 3) : (st + j)) * 4096 + q * 16;
    }
    // band 0 lines of this group's activations
    #pragma unroll
    for (int t = 0; t < NT; t++)
        if (brow[t]) {
            #pragma unroll
            for (int k = 0; k < 4; k++) pf_l1(brow[t] - q * 16 + (k * 4 + q) * 64);
        }
    float acc[G][4][4];
    #pragma unroll
    for (int gi = 0; gi < G; gi++)
        #pragma unroll
        for (int t = 0; t < 4; t++) acc[gi][t][0] = acc[gi][t][1] = acc[gi][t][2] = acc[gi][t][3] = 0.f;
    auto issue = [&]() {
        const int u = pc.u0 + pc.gi;
        const int a = u / NS, sl = u - a * NS;
        const int slot = i % S;   // placeholder, replaced below
        (void)slot; (void)sl; (void)a;
    };
    (void)issue;
    for (int b = 0; b < 4; b++) {
        if (b < 3) {
            #pragma unroll
            for (int t = 0; t < NT; t++)
                if (brow[t]) {
                    #pragma unroll
                    for (int k = 0; k < 4; k++) pf_l1(brow[t] - q * 16 + ((b + 1) * 16 + k * 4 + q) * 64);
                }
        }
        #pragma unroll
        for (int gi = 0; gi < G; gi++) {
            if (gi < gsz) {
                #pragma unroll 1
                for (int s4 = 0; s4 < 4; s4++, i++) {
                    const int slot = i % S;
                    mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
                    run_quads<UP, NT>(brow, myring + slot * SLOT, M_QS, b * 16 + s4 * 4, acc[gi], lane);
                    __syncwarp();
                    if (lane == 0 && i + S < nst) {
                        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                        const int u = pc.u0 + pc.gi;
                        const int a = u / NS, sl = u - a * NS;
                        const uint32_t bar = smem_u32(&mybar[slot]);
                        mbar_expect_tx(bar, SLOT);
                        bulk_g2s(smem_u32(myring + slot * SLOT),
                                 wp + (((size_t)R.active[a] * NS + sl) * 64 + pc.b * 16 + pc.s * 4) * QB, SLOT, bar);
                        m3_next<UP>(pc, R, wend);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int gi = 0; gi < G; gi++) {
        if (gi < gsz) {
            const int sl = (u0 + gi) % NS;
            if (UP) moe2_epi_up<NT>(R, e, sl, g, acc[gi], lane, inter);
            else moe2_epi_down<NT>(R, e, sl, g, post_w, acc[gi], lane, z, ssp);
        }
    }
}

template <bool UP, int NW, int S>
__global__ void __launch_bounds__(NW * 32, 1)
moe3_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
            const int* __restrict__ tabg, __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp,
            const float* __restrict__ post_w) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* myring = smem + (size_t)warp * S * SLOT;
    uint64_t* mybar = (uint64_t*)(smem + NW * S * SLOT) + warp * S;
    RTab& R = *(RTab*)(smem + NW * S * SLOT + NW * S * 8);
    if (UP) PDL_WAIT();
    for (int i = threadIdx.x; i < RTAB_INTS; i += blockDim.x) ((int*)&R)[i] = __ldcg(tabg + i);
    __syncthreads();
    if (UP) PDL_TRIGGER();
    const int A = R.n_active;
    const int U = A * NS;
    const int cbeg = (int)((long)U * blockIdx.x / gridDim.x), cend = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int len = cend - cbeg;
    const int wbeg = cbeg + len * warp / NW, wend = cbeg + len * (warp + 1) / NW;
    const int nst = (wend - wbeg) * 16;
    M3Cur<UP> pc;
    pc.u0 = wbeg; pc.b = pc.gi = pc.s = 0; pc.gsz = wbeg < wend ? m3_gsize<UP>(R, wbeg, wend) : 0;
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nst; i++) {
            const int u = pc.u0 + pc.gi;
            const int a = u / NS, sl = u - a * NS;
            const uint32_t bar = smem_u32(&mybar[i]);
            mbar_expect_tx(bar, SLOT);
            bulk_g2s(smem_u32(myring + i * SLOT), wp + (((size_t)R.active[a] * NS + sl) * 64 + pc.b * 16 + pc.s * 4) * QB, SLOT, bar);
            m3_next<UP>(pc, R, wend);
        }
    }
    __syncwarp();
    if (!UP) { PDL_WAIT(); PDL_TRIGGER(); }
    int i = 0;
    for (int u0 = wbeg; u0 < wend;) {
        const int a = u0 / NS, e = R.active[a], ne = R.count[e];
        const int gsz = m3_gsize<UP>(R, u0, wend);
        const float g = gs[e];
        const int nt = (ne + 7) >> 3;
        if (nt <= 1) m3_group<UP, 1, 4>(R, e, u0, gsz, i, nst, S, myring, mybar, pc, wend, wp, xin, g, inter, z, ssp, post_w, lane);
        else if (nt == 2) m3_group<UP, 2, 4>(R, e, u0, gsz, i, nst, S, myring, mybar, pc, wend, wp, xin, g, inter, z, ssp, post_w, lane);
        else if (nt == 3) m3_group<UP, 3, 2>(R, e, u0, gsz, i, nst, S, myring, mybar, pc, wend, wp, xin, g, inter, z, ssp, post_w, lane);
        else m3_group<UP, 4, 2>(R, e, u0, gsz, i, nst, S, myring, mybar, pc, wend, wp, xin, g, inter, z, ssp, post_w, lane);
        u0 += gsz;
    }
}

// moe4: CTA-cooperative. 16 warps = NG groups of GS warps; a group takes the CTA's units round-robin and
// each member covers a fixed K slice (64/GS quads) of every unit, so its activations stay in L1. Member
// partials are reduced through shared memory (double-buffered per group), then member 0 runs the epilogue.
DEV void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <bool UP, int NT, int GS, int S>
DEV void m4_unit(const RTab& R, int e, int u, int k, int& i, int nst, unsigned char* myring, uint64_t* mybar,
                 const __nv_bfloat16* const (&brow)[4], float* __restrict__ redg, int grp, int mem, float g,
                 const uint8_t* __restrict__ wp, int ucta0, int NG,
                 __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp, const float* __restrict__ post_w,
                 int lane) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    constexpr int QPW = 64 / GS, SPW = QPW / M_QS;
    float acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    #pragma unroll 1
    for (int sx = 0; sx < SPW; sx++, i++) {
        const int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        run_quads<UP, NT>(brow, myring + slot * SLOT, M_QS, mem * QPW + sx * M_QS, acc, lane);
        __syncwarp();
        const int ni = i + S;
        if (lane == 0 && ni < nst) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            const int nk = ni / SPW, nsx = ni - nk * SPW;
            const int nu = ucta0 + grp + nk * NG;
            const int a = nu / NS, sl = nu - a * NS;
            const uint32_t bar = smem_u32(&mybar[slot]);
            mbar_expect_tx(bar, SLOT);
            bulk_g2s(smem_u32(myring + slot * SLOT), wp + (((size_t)R.active[a] * NS + sl) * 64 + mem * QPW + nsx * M_QS) * QB, SLOT, bar);
        }
    }
    // reduce the GS members' partials: red[grp][k & 1][mem][16 floats per lane]
    float* rb = redg + (size_t)(k & 1) * GS * 32 * 16;
    if (mem != 0) {
        float* dst = rb + ((size_t)mem * 32 + lane) * 16;
        #pragma unroll
        for (int t = 0; t < NT; t++) *(float4*)(dst + t * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
    bar_sync_n(1 + grp, GS * 32);
    if (mem == 0) {
        #pragma unroll
        for (int m = 1; m < GS; m++) {
            const float* src = rb + ((size_t)m * 32 + lane) * 16;
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                float4 v = *(const float4*)(src + t * 4);
                acc[t][0] += v.x; acc[t][1] += v.y; acc[t][2] += v.z; acc[t][3] += v.w;
            }
        }
        const int sl = u % NS;
        if (UP) moe2_epi_up<NT>(R, e, sl, g, acc, lane, inter);
        else moe2_epi_down<NT>(R, e, sl, g, post_w, acc, lane, z, ssp);
    }
}

template <bool UP, int GS, int S>
__global__ void __launch_bounds__(512, 1)
moe4_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
            const int* __restrict__ tabg, __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp,
            const float* __restrict__ post_w, const float* __restrict__ logits, const float* __restrict__ rbias,
            const int* __restrict__ local_start_p, int T) {
    constexpr int NW = 16, NG = NW / GS;
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    constexpr int QPW = 64 / GS, SPW = QPW / M_QS;
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int grp = warp / GS, mem = warp % GS;
    unsigned char* myring = smem + (size_t)warp * S * SLOT;
    uint64_t* mybar = (uint64_t*)(smem + NW * S * SLOT) + warp * S;
    RTab& R = *(RTab*)(smem + NW * S * SLOT + NW * S * 8);
    float* red = (float*)(smem + NW * S * SLOT + NW * S * 8 + ((sizeof(RTab) + 15) & ~15));
    float* redg = red + (size_t)grp * 2 * GS * 32 * 16;
    if (UP && logits) {
        // route here (redundantly per CTA) from the logits two kernels back, so the weight stream starts
        // before the pre-expert norm (the kernel before) has finished
        __shared__ int sids[MAXR];
        __shared__ int wcnt[8][NEXP];
        cta_route(logits, rbias, T, __ldcg(local_start_p), R, sids, wcnt, nullptr, nullptr);
    } else {
        if (UP) PDL_WAIT();
        for (int i = threadIdx.x; i < RTAB_INTS; i += blockDim.x) ((int*)&R)[i] = __ldcg(tabg + i);
        __syncthreads();
        if (UP) PDL_TRIGGER();
    }
    const int A = R.n_active;
    const int U = A * NS;
    const int cbeg = (int)((long)U * blockIdx.x / gridDim.x), cend = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nk = cend - cbeg > grp ? (cend - cbeg - grp + NG - 1) / NG : 0;    // this group's units
    const int nst = nk * SPW;
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nst; i++) {
            const int kk = i / SPW, sx = i - kk * SPW;
            const int u = cbeg + grp + kk * NG;
            const int a = u / NS, sl = u - a * NS;
            const uint32_t bar = smem_u32(&mybar[i]);
            mbar_expect_tx(bar, SLOT);
            bulk_g2s(smem_u32(myring + i * SLOT), wp + (((size_t)R.active[a] * NS + sl) * 64 + mem * QPW + sx * M_QS) * QB, SLOT, bar);
        }
    }
    __syncwarp();
    if (!UP || logits) { PDL_WAIT(); PDL_TRIGGER(); }
    const int r = lane >> 2, q = lane & 3;
    int i = 0, ecur = -1, nt = 0;
    float g = 0.f;
    const __nv_bfloat16* brow[4] = {nullptr, nullptr, nullptr, nullptr};
    for (int k = 0; k < nk; k++) {
        const int u = cbeg + grp + k * NG;
        const int e = R.active[u / NS];
        if (e != ecur) {
            ecur = e;
            const int ne = R.count[e], st = R.start[e];
            nt = (ne + 7) >> 3; g = gs[e];
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                const int j = t * 8 + r;
                brow[t] = nullptr;
                if (j < ne) brow[t] = xin + (size_t)(UP ? (R.rt[st + j] >> 3) : (st + j)) * 4096 + q * 16;
            }
            // this member's K slice of the activations into L1
            #pragma unroll
            for (int t = 0; t < 4; t++)
                if (brow[t])
                    for (int qq = q; qq < QPW; qq += 4) pf_l1(brow[t] - q * 16 + (mem * QPW + qq) * 64);
        }
        if (nt <= 1) m4_unit<UP, 1, GS, S>(R, e, u, k, i, nst, myring, mybar, brow, redg, grp, mem, g, wp, cbeg, NG, inter, z, ssp, post_w, lane);
        else if (nt == 2) m4_unit<UP, 2, GS, S>(R, e, u, k, i, nst, myring, mybar, brow, redg, grp, mem, g, wp, cbeg, NG, inter, z, ssp, post_w, lane);
        else if (nt == 3) m4_unit<UP, 3, GS, S>(R, e, u, k, i, nst, myring, mybar, brow, redg, grp, mem, g, wp, cbeg, NG, inter, z, ssp, post_w, lane);
        else m4_unit<UP, 4, GS, S>(R, e, u, k, i, nst, myring, mybar, brow, redg, grp, mem, g, wp, cbeg, NG, inter, z, ssp, post_w, lane);
    }
}
template <bool UP, int GS, int S>
static void moe4_launch(torch::Tensor wp, torch::Tensor gs, torch::Tensor x, torch::Tensor tab, torch::Tensor inter,
                        torch::Tensor z, torch::Tensor ssp, torch::Tensor pw, const float* logits, const float* rbias,
                        const int* ls, int T) {
    auto k = moe4_kernel<UP, GS, S>;
    size_t sm = (size_t)16 * S * M_QS * QB + 16 * S * 8 + ((sizeof(RTab) + 15) & ~15) + (size_t)16 * 2 * 32 * 16 * 4;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(512), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)x.data_ptr(), tab.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr(), z.data_ptr<float>(),
        ssp.data_ptr<float>(), pw.data_ptr<float>(), logits, rbias, ls, T);
}
void moe4_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter, int64_t gsz,
             torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls) {
    const float* lg = logits.numel() ? logits.data_ptr<float>() : nullptr;
    int T = logits.numel() ? logits.size(0) : 0;
    if (gsz == 8) moe4_launch<true, 8, 2>(wp, gs, pn, tab, inter, gs, gs, gs, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T);
    else moe4_launch<true, 4, 2>(wp, gs, pn, tab, inter, gs, gs, gs, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T);
}
void moe4_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw,
               int64_t gsz) {
    if (gsz == 4) moe4_launch<false, 4, 2>(wp, gs, inter, tab, inter, z, ssp, pw, nullptr, nullptr, nullptr, 0);
    else moe4_launch<false, 8, 2>(wp, gs, inter, tab, inter, z, ssp, pw, nullptr, nullptr, nullptr, 0);
}


// ---------------------------------------------------------------------------------------------
// moe5: each CTA owns a contiguous slab range of ONE expert (CTAs per expert weighted by units x cost);
// warp w owns quads [4w, 4w+4) (K slice of 256) of every unit, so its activation fragments are loaded
// once into registers (NT <= 2; NT > 2 reads them per quad). Weight slices stream through per-warp TMA
// rings; the 16 warps' partials are reduced through shared memory per unit (double-buffered), then
// reducer threads run the SiLU (w13) or z / sum-of-squares (w2) epilogue.
// ---------------------------------------------------------------------------------------------
template <bool UP, int NT>
DEV void m5_quads_reg(const uint4 (&bq)[2][4][2], const unsigned char* qp, float (&acc)[4][4], int lane) {
    const int r = lane >> 2;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        const unsigned char* p = qp + k * QB;
        uint4 wv = *(const uint4*)(p + lane * 16);
        uint2 sv = *(const uint2*)(p + 512 + r * 8);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint32_t sw = j < 2 ? sv.x : sv.y;
            uint32_t b0sel = (j & 1) * 2;
            uint32_t a0, a1, a2, a3;
            decode8(words[j], scale_b(sw, 0x4440u | b0sel), scale_b(sw, 0x4440u | (b0sel + 1)), a0, a1, a2, a3);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                const uint4& c0 = bq[t][k][0];
                const uint4& c1 = bq[t][k][1];
                uint32_t b0 = j == 0 ? c0.x : j == 1 ? c0.z : j == 2 ? c1.x : c1.z;
                uint32_t b1 = j == 0 ? c0.y : j == 1 ? c0.w : j == 2 ? c1.y : c1.w;
                mma16816r(acc[t], a0, a1, a2, a3, b0, b1);
            }
        }
    }
}

template <bool UP, int NT, int S>
DEV void m5_chunk(const RTab& R, int e, int st, int ne, int sl0, int nu, int& kg, int& ru, int total, unsigned char* myring, uint64_t* mybar,
                  float* red, const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ xin, float g,
                  __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp, const float* __restrict__ post_w,
                  int warp, int lane) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    constexpr int RF = 8;                            // floats per lane per partial (NT <= 2)
    const int tid = threadIdx.x;
    const int r = lane >> 2, q = lane & 3;
    uint4 bq[2][4][2];
    #pragma unroll
    for (int t = 0; t < 2; t++) {
        const int j = t * 8 + r;
        const __nv_bfloat16* brow = nullptr;
        if (t < NT && j < ne) brow = xin + (size_t)(UP ? (R.rt[st + j] >> 3) : (st + j)) * 4096 + q * 16;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            if (brow) { bq[t][k][0] = ldg_nc_v4(brow + (warp * 4 + k) * 64); bq[t][k][1] = ldg_nc_v4(brow + (warp * 4 + k) * 64 + 8); }
            else { bq[t][k][0] = make_uint4(0, 0, 0, 0); bq[t][k][1] = make_uint4(0, 0, 0, 0); }
        }
    }
    for (int k = 0; k < nu; k++, kg++) {
        const int slot = kg % S;
        mbar_wait(smem_u32(&mybar[slot]), (kg / S) & 1);
        float acc[4][4];
        #pragma unroll
        for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
        m5_quads_reg<UP, NT>(bq, myring + slot * SLOT, acc, lane);
        __syncwarp();
        // refill this slot with stage kg+S (unit ru of the chunk sequence; ru tracked incrementally). The slot's
        // data is already in registers (consumed by the decode above), so no proxy fence is needed.
        if (kg + S < total) {
            if (lane == 0) {
                const uint32_t bar = smem_u32(&mybar[slot]);
                mbar_expect_tx(bar, SLOT);
                bulk_g2s(smem_u32(myring + slot * SLOT), wp + (((size_t)e * NS + sl0 + ru) * 64 + warp * 4) * QB, SLOT, bar);
            }
        }
        if (++ru == nu) ru = 0;
        // partials -> red[buf][warp][lane][RF]
        float* rb = red + (size_t)(kg & 1) * 16 * 32 * RF;
        #pragma unroll
        for (int t = 0; t < NT; t++) *(float4*)(rb + ((size_t)warp * 32 + lane) * RF + t * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        bar_sync_n(1, 512);
        // reducer thread: (t, h) = idx >> 5, lane l = idx & 31
        if (tid < 64 * NT) {
            const int th = tid >> 5, t = th >> 1, h = th & 1, l = tid & 31;
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int w = 0; w < 16; w++) {
                const float* src = rb + ((size_t)w * 32 + l) * RF + t * 4;
                s0 += src[h]; s1 += src[2 + h];
            }
            const int lr = l >> 2, lq = l & 3;
            const int j = t * 8 + lq * 2 + h;
            const int sl = sl0 + k;
            if (UP) {
                if (j < ne) {
                    const int kk = sl * 8 + lr, rem = kk & 63;
                    const int p = (kk & ~63) + ((rem >> 2) & 3) * 16 + (rem >> 4) * 4 + (rem & 3);
                    const float gt = s0 * g, up = s1 * g;
                    inter[(size_t)(st + j) * 4096 + p] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up);
                }
            } else {
                const int row0 = sl * 16 + lr, row1 = row0 + 8;
                const float z0 = s0 * g * post_w[row0], z1 = s1 * g * post_w[row1];
                float ss = z0 * z0 + z1 * z1;
                ss += __shfl_xor_sync(0xffffffffu, ss, 4);
                ss += __shfl_xor_sync(0xffffffffu, ss, 8);
                ss += __shfl_xor_sync(0xffffffffu, ss, 16);
                if (j < ne) {
                    float* zr = z + (size_t)(st + j) * 4096;
                    zr[row0] = z0; zr[row1] = z1;
                    if (lr == 0) ssp[(size_t)(st + j) * 256 + sl] = ss;
                }
            }
        }
    }
}

template <bool UP, int S>
__global__ void __launch_bounds__(512, 1)
moe5_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
            int* __restrict__ tabg, __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp,
            const float* __restrict__ post_w, const float* __restrict__ logits, const float* __restrict__ rbias,
            const int* __restrict__ local_start_p, int T, int* __restrict__ ids_out, float* __restrict__ wts_out) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* myring = smem + (size_t)warp * S * SLOT;
    uint64_t* mybar = (uint64_t*)(smem + 16 * S * SLOT) + warp * S;
    RTab& R = *(RTab*)(smem + 16 * S * SLOT + 16 * S * 8);
    float* red = (float*)(smem + 16 * S * SLOT + 16 * S * 8 + ((sizeof(RTab) + 15) & ~15));
    __shared__ int asg[3];   // expert id, first slab, slab count
    if (logits) {
        // route here (redundantly per CTA) from the logits several kernels back, so the weight stream starts before
        // the kernel before has finished; the w13 grid's CTA 0 publishes the table and the picks
        __shared__ int sids[MAXR];
        __shared__ int wcnt[8][NEXP];
        const bool pub = UP && blockIdx.x == 0;
        cta_route(logits, rbias, T, __ldcg(local_start_p), R, sids, wcnt, pub ? ids_out : nullptr, pub ? wts_out : nullptr);
        if (pub) for (int i = threadIdx.x; i < RTAB_INTS; i += blockDim.x) tabg[i] = ((const int*)&R)[i];
    } else {
        if (UP) PDL_WAIT();
        for (int i = threadIdx.x; i < RTAB_INTS; i += blockDim.x) ((int*)&R)[i] = __ldcg(tabg + i);
        __syncthreads();
        if (UP) PDL_TRIGGER();
    }
    // CTAs per active expert: proportional to NS * (16 + nt), at least 1, largest remainders get the rest
    if (warp == 0) {
        if (lane == 0) asg[2] = 0;
        __syncwarp();
        const int A = R.n_active;
        int wgt = 0;
        if (lane < A) {
            // experts with > 16 routes run as several chunks of <= 16 (NT <= 2: activations stay in registers)
            const int ne = R.count[R.active[lane]];
            for (int c0 = 0; c0 < ne; c0 += 16) wgt += 16 + ((min(16, ne - c0) + 7) >> 3);
        }
        int W = wgt;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) W += __shfl_xor_sync(0xffffffffu, W, o);
        int c = 0, rem = 0;
        const int G = gridDim.x;
        if (lane < A) { c = max(1, (G * wgt) / W); rem = (G * wgt) % W; if (c == 1 && (G * wgt) / W == 0) rem = 0; }
        int tot = c;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        // hand out leftover CTAs by remainder (ties -> lower lane), or take back from the largest counts
        int left = G - tot;
        while (left > 0) {
            int key = lane < A ? rem * 64 + (63 - lane) : -1;
            int best = key;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (key == best) { c++; rem = -1; }
            left--;
        }
        while (left < 0) {
            int key = (lane < A && c > 1) ? c * 64 + (63 - lane) : -1;
            int best = key;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) best = max(best, __shfl_xor_sync(0xffffffffu, best, o));
            if (best < 0) break;
            if (key == best) c--;
            left++;
        }
        int inc = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        const int beg = inc - c;
        const int b = blockIdx.x;
        if (lane < A && b >= beg && b < inc) {
            const int i = b - beg;
            asg[0] = R.active[lane];
            asg[1] = (int)((long)NS * i / c);
            asg[2] = (int)((long)NS * (i + 1) / c) - asg[1];
        }
    }
    __syncthreads();
    const int e = asg[0], sl0 = asg[1], nu = asg[2];
    const int ne_all = nu > 0 ? R.count[e] : 0;
    const int nch = (ne_all + 15) >> 4, total = nch * nu;
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < total; i++) {
            const uint32_t bar = smem_u32(&mybar[i]);
            mbar_expect_tx(bar, SLOT);
            bulk_g2s(smem_u32(myring + i * SLOT), wp + (((size_t)e * NS + sl0 + i % nu) * 64 + warp * 4) * QB, SLOT, bar);
        }
    }
    __syncwarp();
    if (!UP || logits) { PDL_WAIT(); PDL_TRIGGER(); }
    if (nu <= 0) return;
    const float g = gs[e];
    const int st_e = R.start[e];
    int kg = 0, ru = S % nu;
    for (int c = 0; c < nch; c++) {
        const int ne = min(16, ne_all - c * 16);
        if (ne <= 8) m5_chunk<UP, 1, S>(R, e, st_e + c * 16, ne, sl0, nu, kg, ru, total, myring, mybar, red, wp, xin, g, inter, z, ssp, post_w, warp, lane);
        else m5_chunk<UP, 2, S>(R, e, st_e + c * 16, ne, sl0, nu, kg, ru, total, myring, mybar, red, wp, xin, g, inter, z, ssp, post_w, warp, lane);
    }
}
template <bool UP, int S>
static void moe5_launch(torch::Tensor wp, torch::Tensor gs, torch::Tensor x, torch::Tensor tab, torch::Tensor inter,
                        torch::Tensor z, torch::Tensor ssp, torch::Tensor pw, const float* logits, const float* rbias,
                        const int* ls, int T, int* ids_out = nullptr, float* wts_out = nullptr) {
    auto k = moe5_kernel<UP, S>;
    size_t sm = (size_t)16 * S * M_QS * QB + 16 * S * 8 + ((sizeof(RTab) + 15) & ~15) + (size_t)16 * 32 * 8 * 4 * 2;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(512), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)x.data_ptr(), tab.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr(), z.data_ptr<float>(),
        ssp.data_ptr<float>(), pw.data_ptr<float>(), logits, rbias, ls, T, ids_out, wts_out);
}
void moe5_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter,
             torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls, int64_t stages, torch::Tensor ids, torch::Tensor wts) {
    const float* lg = logits.numel() ? logits.data_ptr<float>() : nullptr;
    int T = logits.numel() ? logits.size(0) : 0;
    int* ip = ids.numel() ? ids.data_ptr<int>() : nullptr;
    float* wq = wts.numel() ? wts.data_ptr<float>() : nullptr;
    if (stages == 2) moe5_launch<true, 2>(wp, gs, pn, tab, inter, gs, gs, gs, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T, ip, wq);
    else moe5_launch<true, 3>(wp, gs, pn, tab, inter, gs, gs, gs, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T, ip, wq);
}
void moe5_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw,
               int64_t stages, torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls) {
    const float* lg = logits.numel() ? logits.data_ptr<float>() : nullptr;
    int T = logits.numel() ? logits.size(0) : 0;
    if (stages == 2) moe5_launch<false, 2>(wp, gs, inter, tab, inter, z, ssp, pw, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T);
    else moe5_launch<false, 3>(wp, gs, inter, tab, inter, z, ssp, pw, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T);
}

template <bool UP, int NW, int S>
static void moe3_launch(torch::Tensor wp, torch::Tensor gs, torch::Tensor x, torch::Tensor tab, torch::Tensor inter,
                        torch::Tensor z, torch::Tensor ssp, torch::Tensor pw) {
    auto k = moe3_kernel<UP, NW, S>;
    size_t sm = (size_t)NW * S * M_QS * QB + NW * S * 8 + sizeof(RTab);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(NW * 32), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)x.data_ptr(), tab.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr(), z.data_ptr<float>(),
        ssp.data_ptr<float>(), pw.data_ptr<float>());
}
void moe3_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter, int64_t nw) {
    if (nw == 16) moe3_launch<true, 16, 3>(wp, gs, pn, tab, inter, gs, gs, gs);
    else moe3_launch<true, 8, 4>(wp, gs, pn, tab, inter, gs, gs, gs);
}
void moe3_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw,
               int64_t nw) {
    if (nw == 16) moe3_launch<false, 16, 3>(wp, gs, inter, tab, inter, z, ssp, pw);
    else moe3_launch<false, 8, 6>(wp, gs, inter, tab, inter, z, ssp, pw);
}





DEV void cp_async16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void ldsm_x4_trans(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEV uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t*)&h;
}
DEV uint32_t cvt_e4m3x2_f16x2(uint16_t v) {
    uint32_t d;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(v));
    return d;
}

constexpr int BK = 32;        // keys per block
constexpr int KROW = 144;     // padded smem row (128 B of fp8 K or V for 2 heads)
constexpr int VROW = 272;     // padded smem row of f16 V: 2 heads x 64 x 2 B + 16
constexpr int NWARP1 = 4;
constexpr int STAGES = 2;
constexpr int WARP_SMEM = STAGES * 2 * BK * KROW + BK * VROW;   // per warp

struct AttnParams {
    const uint8_t* q;          // e4m3 [T, 16, 64]
    const uint8_t* kc;         // e4m3 rows [rows][2][64]
    const uint8_t* vc;
    const int* page_table;     // [B, maxp]
    const int* seq_lens;       // [B]
    const float* k_scale;
    const float* v_scale;
    float* part_o;             // [B*nchunk][L][16][64]
    float* part_ml;            // [B*nchunk][L][16][2]
    int B, L, maxp, ps, lgps, window, chunk, nchunk;
    float scale_log2;          // softmax scale * log2(e)
};

// L = 1. Persistent stream-K: CTA c takes blocks [c*N/G, (c+1)*N/G) of the concatenated per-batch
// block lists (BK keys each); each batch segment is split over the 4 warps (blocks w, w+4, ...),
// merged in shared memory, and written as partial slot b*G + c.
__device__ __forceinline__ void kv_range(const AttnParams& p, int b, int& kv0, int& kv_end) {
    int seq = p.seq_lens[b];
    kv_end = seq + p.L;
    kv0 = p.window ? max(0, seq - p.window + 1) : 0;
}

__global__ void __launch_bounds__(NWARP1 * 32)
attn_decode_kernel(AttnParams p) {
    PDL_WAIT(); PDL_TRIGGER();
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int boff[129];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int G = gridDim.x, c = blockIdx.x;
    // per-batch block counts and prefix offsets (B <= 128)
    if (threadIdx.x < 32) {
        int carry = 0;
        for (int b0 = 0; b0 < p.B; b0 += 32) {
            int b = b0 + lane, nb = 0;
            if (b < p.B) { int a, e; kv_range(p, b, a, e); nb = (e - a + BK - 1) / BK; }
            int inc = nb;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
            if (b < p.B) boff[b] = carry + inc - nb;
            carry += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) boff[p.B] = carry;
    }
    __syncthreads();
    const int N = boff[p.B];
    const int cbeg = (int)((long)N * c / G), cend = (int)((long)N * (c + 1) / G);
    unsigned char* ws = smem + (size_t)warp * WARP_SMEM;
    unsigned char* kst = ws;
    unsigned char* vst = ws + STAGES * BK * KROW;
    unsigned char* vh = ws + 2 * STAGES * BK * KROW;
    const int g = lane >> 2, q4 = lane & 3;
    const float kscale = p.k_scale[0], vscale = p.v_scale[0];
    const float sl2 = p.scale_log2 * kscale;
    int b = 0;
    while (b < p.B && boff[b + 1] <= cbeg) ++b;
    for (int pos = cbeg; pos < cend; ++b) {
        const int seg_end = min(cend, boff[b + 1]);
        int kv0, kv_end;
        kv_range(p, b, kv0, kv_end);
        const int blk0 = pos - boff[b];              // first block of this segment within batch b
        const int nseg = seg_end - pos;
        uint32_t qa[2][2][2];
        {
            const uint8_t* qrow = p.q + ((size_t)b * 16) * 64;
            #pragma unroll
            for (int h = 0; h < 2; h++)
                #pragma unroll
                for (int ks = 0; ks < 2; ks++) {
                    const uint8_t* r = qrow + (size_t)(8 * h + g) * 64 + ks * 32 + q4 * 4;
                    qa[h][ks][0] = *(const uint32_t*)r;
                    qa[h][ks][1] = *(const uint32_t*)(r + 16);
                }
        }
        float m_run[2] = {-INFINITY, -INFINITY}, l_run[2] = {0.f, 0.f};
        float o[2][8][4];
        #pragma unroll
        for (int h = 0; h < 2; h++)
            #pragma unroll
            for (int n = 0; n < 8; n++) o[h][n][0] = o[h][n][1] = o[h][n][2] = o[h][n][3] = 0.f;
        const int nblk = nseg > warp ? (nseg - warp + NWARP1 - 1) / NWARP1 : 0;
        const int* ptab = p.page_table + (size_t)b * p.maxp;
        // raw page-table entries for a block, loaded two blocks ahead of the K/V copies (consumed later)
        auto pt_load = [&](int blk) {
            int kp = kv0 + (blk0 + blk * NWARP1 + warp) * BK + lane;
            int pg = 0;
            if (blk < nblk && kp < kv_end) pg = __ldg(ptab + (kp >> p.lgps));
            return pg;
        };
        auto load_block = [&](int blk, int stage, int pg) {
            int kb0 = kv0 + (blk0 + blk * NWARP1 + warp) * BK;
            int row = (pg << p.lgps) + ((kb0 + lane) & (p.ps - 1));
            #pragma unroll
            for (int i = 0; i < BK / 4; i++) {
                int key = 4 * i + (lane >> 3);
                int r = __shfl_sync(0xffffffffu, row, key);
                int ch = lane & 7;
                if (kb0 + key < kv_end) {
                    cp_async16(smem_u32(kst + (stage * BK + key) * KROW + ch * 16), p.kc + (size_t)r * 128 + ch * 16);
                    cp_async16(smem_u32(vst + (stage * BK + key) * KROW + ch * 16), p.vc + (size_t)r * 128 + ch * 16);
                }
            }
        };
        // page-table ring: entry for block j lives in pgr[j % 3]; loaded 2-3 blocks before use
        int pgr0 = pt_load(0), pgr1 = pt_load(1), pgr2 = pt_load(2);
        if (0 < nblk) load_block(0, 0, pgr0);
        cp_commit();
        pgr0 = pt_load(3);
        auto block_body = [&](int blk, int pg_use, int& pg_slot) {
            int stage = blk % STAGES;
            if (blk + 1 < nblk) load_block(blk + 1, (blk + 1) % STAGES, pg_use);
            cp_commit();
            pg_slot = pt_load(blk + 4);
            cp_wait<STAGES - 1>();
            __syncwarp();
            const unsigned char* ks_ = kst + stage * BK * KROW;
            const unsigned char* vs_ = vst + stage * BK * KROW;
            const int nvalid = min(BK, kv_end - (kv0 + (blk0 + blk * NWARP1 + warp) * BK));
            {
                uint4 wv[BK / 4];
                #pragma unroll
                for (int it = 0; it < BK / 4; it++) {
                    int i = it * 4 + (lane >> 3), ch = lane & 7;
                    wv[it] = i < nvalid ? *(const uint4*)(vs_ + i * KROW + ch * 16) : make_uint4(0, 0, 0, 0);
                }
                #pragma unroll
                for (int it = 0; it < BK / 4; it++) {
                    int i = it * 4 + (lane >> 3), ch = lane & 7;
                    const uint4 w = wv[it];
                    uint4 h0, h1;
                    h0.x = cvt_e4m3x2_f16x2((uint16_t)(w.x & 0xFFFF)); h0.y = cvt_e4m3x2_f16x2((uint16_t)(w.x >> 16));
                    h0.z = cvt_e4m3x2_f16x2((uint16_t)(w.y & 0xFFFF)); h0.w = cvt_e4m3x2_f16x2((uint16_t)(w.y >> 16));
                    h1.x = cvt_e4m3x2_f16x2((uint16_t)(w.z & 0xFFFF)); h1.y = cvt_e4m3x2_f16x2((uint16_t)(w.z >> 16));
                    h1.z = cvt_e4m3x2_f16x2((uint16_t)(w.w & 0xFFFF)); h1.w = cvt_e4m3x2_f16x2((uint16_t)(w.w >> 16));
                    *(uint4*)(vh + i * VROW + ch * 32) = h0;
                    *(uint4*)(vh + i * VROW + ch * 32 + 16) = h1;
                }
            }
            float s[2][4][4];
            #pragma unroll
            for (int h = 0; h < 2; h++)
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    s[h][n][0] = s[h][n][1] = s[h][n][2] = s[h][n][3] = 0.f;
                    const unsigned char* kr = ks_ + (n * 8 + g) * KROW + h * 64 + q4 * 4;
                    #pragma unroll
                    for (int kk = 0; kk < 2; kk++) {
                        uint32_t b0 = *(const uint32_t*)(kr + kk * 32), b1 = *(const uint32_t*)(kr + kk * 32 + 16);
                        mma_fp8(s[h][n], qa[h][kk][0], 0u, qa[h][kk][1], 0u, b0, b1);
                    }
                }
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                float mx = -INFINITY;
                #pragma unroll
                for (int n = 0; n < 4; n++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        int key = n * 8 + q4 * 2 + e;
                        float v = key < nvalid ? s[h][n][e] * sl2 : -INFINITY;
                        s[h][n][e] = v;
                        mx = fmaxf(mx, v);
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                float m_new = fmaxf(m_run[h], mx);
                float alpha = exp2f(m_run[h] - m_new);
                float rs = 0.f;
                #pragma unroll
                for (int n = 0; n < 4; n++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) { float pv = exp2f(s[h][n][e] - m_new); s[h][n][e] = pv; rs += pv; }
                l_run[h] = l_run[h] * alpha + rs;
                m_run[h] = m_new;
                #pragma unroll
                for (int n = 0; n < 8; n++) { o[h][n][0] *= alpha; o[h][n][1] *= alpha; }
            }
            __syncwarp();
            #pragma unroll
            for (int h = 0; h < 2; h++)
                #pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    uint32_t a0 = pack_h2(s[h][2 * kk][0], s[h][2 * kk][1]);
                    uint32_t a2 = pack_h2(s[h][2 * kk + 1][0], s[h][2 * kk + 1][1]);
                    #pragma unroll
                    for (int n = 0; n < 8; n += 2) {
                        int mi = lane >> 3, rr = lane & 7;
                        int key = kk * 16 + (mi & 1) * 8 + rr;
                        int dim = h * 64 + (n + (mi >> 1)) * 8;
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4_trans(smem_u32(vh + key * VROW + dim * 2), b0, b1, b2, b3);
                        mma_f16(o[h][n], a0, 0u, a2, 0u, b0, b1);
                        mma_f16(o[h][n + 1], a0, 0u, a2, 0u, b2, b3);
                    }
                }
            __syncwarp();
        };
        for (int blk = 0; blk < nblk; blk += 3) {
            block_body(blk, pgr1, pgr1);                       // uses block blk+1 (pgr1), reloads pgr1 <- blk+4
            if (blk + 1 < nblk) block_body(blk + 1, pgr2, pgr2);   // uses blk+2, reloads blk+5
            if (blk + 2 < nblk) block_body(blk + 2, pgr0, pgr0);   // uses blk+3, reloads blk+6
        }
        cp_wait<0>();
        __syncthreads();   // all warps done with their staging before reuse as merge buffer
        float* mo = (float*)smem;
        float* mml = (float*)(smem + NWARP1 * 16 * 64 * 4);
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float lsum = l_run[h];
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
            lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
            int head = 8 * h + g;
            #pragma unroll
            for (int n = 0; n < 8; n++)
                *(float2*)(mo + (warp * 16 + head) * 64 + n * 8 + q4 * 2) = make_float2(o[h][n][0], o[h][n][1]);
            if (q4 == 0) *(float2*)(mml + (warp * 16 + head) * 2) = make_float2(m_run[h], lsum);
        }
        __syncthreads();
        {
            int head = threadIdx.x >> 3, d0 = (threadIdx.x & 7) * 8;
            float M = -INFINITY;
            #pragma unroll
            for (int w = 0; w < NWARP1; w++) M = fmaxf(M, mml[(w * 16 + head) * 2]);
            float l = 0.f, acc[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) acc[k] = 0.f;
            #pragma unroll
            for (int w = 0; w < NWARP1; w++) {
                float m = mml[(w * 16 + head) * 2];
                float sc = m == -INFINITY ? 0.f : exp2f(m - M);
                l += mml[(w * 16 + head) * 2 + 1] * sc;
                #pragma unroll
                for (int k = 0; k < 8; k++) acc[k] += mo[(w * 16 + head) * 64 + d0 + k] * sc;
            }
            size_t slot = (size_t)b * G + c;
            float* po = p.part_o + (slot * 16 + head) * 64 + d0;
            #pragma unroll
            for (int k = 0; k < 8; k += 4) *(float4*)(po + k) = make_float4(acc[k] * vscale, acc[k + 1] * vscale, acc[k + 2] * vscale, acc[k + 3] * vscale);
            if ((threadIdx.x & 7) == 0) *(float2*)(p.part_ml + (slot * 16 + head) * 2) = make_float2(M, l);
        }
        __syncthreads();   // merge buffer free before the next segment's staging
        pos = seg_end;
    }
}


// L = 8 (verify). Persistent stream-K over key blocks like the decode kernel, but the CTA's 4 warps
// share each staged block: warp w = (kv head h = w & 1, query half qh = w >> 1). Query rows for kv head h:
// rho = token*8 + head_in_group (0..63); m-tile mt covers rho 16mt..16mt+15; warp holds m-tiles 2qh, 2qh+1.
constexpr int VSTAGES = 3;
constexpr int VERIFY_SMEM = VSTAGES * 2 * BK * KROW + BK * VROW;

__global__ void __launch_bounds__(128)
attn_verify_kernel(AttnParams p) {
    PDL_WAIT(); PDL_TRIGGER();
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int boff[129];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int G = gridDim.x, c = blockIdx.x;
    const int L = p.L;
    if (threadIdx.x < 32) {
        int carry = 0;
        for (int b0 = 0; b0 < p.B; b0 += 32) {
            int b = b0 + lane, nb = 0;
            if (b < p.B) { int a, e; kv_range(p, b, a, e); nb = (e - a + BK - 1) / BK; }
            int inc = nb;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
            if (b < p.B) boff[b] = carry + inc - nb;
            carry += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) boff[p.B] = carry;
    }
    __syncthreads();
    const int N = boff[p.B];
    const int cbeg = (int)((long)N * c / G), cend = (int)((long)N * (c + 1) / G);
    unsigned char* kst = smem;
    unsigned char* vst = smem + VSTAGES * BK * KROW;
    unsigned char* vh = smem + 2 * VSTAGES * BK * KROW;
    const int g = lane >> 2, q4 = lane & 3;
    const int h = warp & 1, qh = warp >> 1;
    const float kscale = p.k_scale[0], vscale = p.v_scale[0];
    const float sl2 = p.scale_log2 * kscale;
    int b = 0;
    while (b < p.B && boff[b + 1] <= cbeg) ++b;
    for (int pos = cbeg; pos < cend; ++b) {
        const int seg_end = min(cend, boff[b + 1]);
        int kv0, kv_end;
        kv_range(p, b, kv0, kv_end);
        const int seq = p.seq_lens[b];
        const int blk0 = pos - boff[b];
        const int nblk = seg_end - pos;
        // Q fragments: m-tile mi (0,1) -> rows rho_lo = 16*(2qh+mi) + g, rho_hi = rho_lo + 8
        uint32_t qa[2][2][4];
        int tok[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
            #pragma unroll
            for (int hl = 0; hl < 2; hl++) {
                int rho = 16 * (2 * qh + mi) + 8 * hl + g;
                int ti = rho >> 3, hj = rho & 7;
                tok[mi][hl] = ti;
                const uint8_t* qr = p.q + (((size_t)b * L + ti) * 16 + 8 * h + hj) * 64 + q4 * 4;
                #pragma unroll
                for (int ks = 0; ks < 2; ks++) {
                    qa[mi][ks][hl] = *(const uint32_t*)(qr + ks * 32);
                    qa[mi][ks][2 + hl] = *(const uint32_t*)(qr + ks * 32 + 16);
                }
            }
        float m_run[2][2], l_run[2][2];
        float o[2][8][4];
        #pragma unroll
        for (int mi = 0; mi < 2; mi++) {
            m_run[mi][0] = m_run[mi][1] = -INFINITY; l_run[mi][0] = l_run[mi][1] = 0.f;
            #pragma unroll
            for (int n = 0; n < 8; n++) o[mi][n][0] = o[mi][n][1] = o[mi][n][2] = o[mi][n][3] = 0.f;
        }
        const int* ptab = p.page_table + (size_t)b * p.maxp;
        // CTA-cooperative block load: thread handles key (tid >> 2) quarter (tid & 3) of K and V rows
        auto load_block = [&](int blk, int stage) {
            int kb0 = kv0 + (blk0 + blk) * BK;
            int key = threadIdx.x >> 2, qq = threadIdx.x & 3;
            int kp = kb0 + key;
            if (kp < kv_end) {
                int pg = __ldg(ptab + (kp >> p.lgps));
                int r = (pg << p.lgps) + (kp & (p.ps - 1));
                #pragma unroll
                for (int ch = 0; ch < 2; ch++) {
                    cp_async16(smem_u32(kst + (stage * BK + key) * KROW + (qq * 2 + ch) * 16), p.kc + (size_t)r * 128 + (qq * 2 + ch) * 16);
                    cp_async16(smem_u32(vst + (stage * BK + key) * KROW + (qq * 2 + ch) * 16), p.vc + (size_t)r * 128 + (qq * 2 + ch) * 16);
                }
            }
        };
        #pragma unroll
        for (int s = 0; s < VSTAGES - 1; s++) { if (s < nblk) load_block(s, s); cp_commit(); }
        for (int blk = 0; blk < nblk; blk++) {
            int stage = blk % VSTAGES;
            if (blk + VSTAGES - 1 < nblk) load_block(blk + VSTAGES - 1, (blk + VSTAGES - 1) % VSTAGES);
            cp_commit();
            cp_wait<VSTAGES - 1>();
            __syncthreads();
            const unsigned char* ks_ = kst + stage * BK * KROW;
            const unsigned char* vs_ = vst + stage * BK * KROW;
            const int kb0 = kv0 + (blk0 + blk) * BK;
            const int nvalid = min(BK, kv_end - kb0);
            {   // convert V block to f16: 32 rows x 8 chunks = 256 chunk-tasks over 128 threads
                uint4 wv[2];
                #pragma unroll
                for (int it = 0; it < 2; it++) {
                    int task = threadIdx.x + it * 128, i = task >> 3, ch = task & 7;
                    wv[it] = i < nvalid ? *(const uint4*)(vs_ + i * KROW + ch * 16) : make_uint4(0, 0, 0, 0);
                }
                #pragma unroll
                for (int it = 0; it < 2; it++) {
                    int task = threadIdx.x + it * 128, i = task >> 3, ch = task & 7;
                    const uint4 w = wv[it];
                    uint4 h0, h1;
                    h0.x = cvt_e4m3x2_f16x2((uint16_t)(w.x & 0xFFFF)); h0.y = cvt_e4m3x2_f16x2((uint16_t)(w.x >> 16));
                    h0.z = cvt_e4m3x2_f16x2((uint16_t)(w.y & 0xFFFF)); h0.w = cvt_e4m3x2_f16x2((uint16_t)(w.y >> 16));
                    h1.x = cvt_e4m3x2_f16x2((uint16_t)(w.z & 0xFFFF)); h1.y = cvt_e4m3x2_f16x2((uint16_t)(w.z >> 16));
                    h1.z = cvt_e4m3x2_f16x2((uint16_t)(w.w & 0xFFFF)); h1.w = cvt_e4m3x2_f16x2((uint16_t)(w.w >> 16));
                    *(uint4*)(vh + i * VROW + ch * 32) = h0;
                    *(uint4*)(vh + i * VROW + ch * 32 + 16) = h1;
                }
            }
            __syncthreads();
            float s[2][4][4];
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int n = 0; n < 4; n++) {
                    s[mi][n][0] = s[mi][n][1] = s[mi][n][2] = s[mi][n][3] = 0.f;
                    const unsigned char* kr = ks_ + (n * 8 + g) * KROW + h * 64 + q4 * 4;
                    #pragma unroll
                    for (int kk = 0; kk < 2; kk++) {
                        uint32_t b0 = *(const uint32_t*)(kr + kk * 32), b1 = *(const uint32_t*)(kr + kk * 32 + 16);
                        mma_fp8(s[mi][n], qa[mi][kk][0], qa[mi][kk][1], qa[mi][kk][2], qa[mi][kk][3], b0, b1);
                    }
                }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++) {
                #pragma unroll
                for (int hl = 0; hl < 2; hl++) {
                    const int qpos = seq + tok[mi][hl];
                    float mx = -INFINITY;
                    #pragma unroll
                    for (int n = 0; n < 4; n++)
                        #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            int kp = kb0 + n * 8 + q4 * 2 + e;
                            bool vis = (kp - kb0) < nvalid && kp <= qpos && (p.window == 0 || kp > qpos - p.window);
                            float v = vis ? s[mi][n][2 * hl + e] * sl2 : -INFINITY;
                            s[mi][n][2 * hl + e] = v;
                            mx = fmaxf(mx, v);
                        }
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                    float m_new = fmaxf(m_run[mi][hl], mx);
                    float alpha = m_new == -INFINITY ? 1.f : exp2f(m_run[mi][hl] - m_new);
                    float rs = 0.f;
                    #pragma unroll
                    for (int n = 0; n < 4; n++)
                        #pragma unroll
                        for (int e = 0; e < 2; e++) {
                            float pv = m_new == -INFINITY ? 0.f : exp2f(s[mi][n][2 * hl + e] - m_new);
                            s[mi][n][2 * hl + e] = pv; rs += pv;
                        }
                    l_run[mi][hl] = l_run[mi][hl] * alpha + rs;
                    m_run[mi][hl] = m_new;
                    #pragma unroll
                    for (int n = 0; n < 8; n++) { o[mi][n][2 * hl] *= alpha; o[mi][n][2 * hl + 1] *= alpha; }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; mi++)
                #pragma unroll
                for (int kk = 0; kk < 2; kk++) {
                    uint32_t a0 = pack_h2(s[mi][2 * kk][0], s[mi][2 * kk][1]);
                    uint32_t a1 = pack_h2(s[mi][2 * kk][2], s[mi][2 * kk][3]);
                    uint32_t a2 = pack_h2(s[mi][2 * kk + 1][0], s[mi][2 * kk + 1][1]);
                    uint32_t a3 = pack_h2(s[mi][2 * kk + 1][2], s[mi][2 * kk + 1][3]);
                    #pragma unroll
                    for (int n = 0; n < 8; n += 2) {
                        int mm = lane >> 3, rr = lane & 7;
                        int key = kk * 16 + (mm & 1) * 8 + rr;
                        int dim = h * 64 + (n + (mm >> 1)) * 8;
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4_trans(smem_u32(vh + key * VROW + dim * 2), b0, b1, b2, b3);
                        mma_f16(o[mi][n], a0, a1, a2, a3, b0, b1);
                        mma_f16(o[mi][n + 1], a0, a1, a2, a3, b2, b3);
                    }
                }
            __syncthreads();   // stage and vh reused
        }
        cp_wait<0>();
        // write this segment's partial directly (no cross-warp merge: warps own disjoint rows)
        size_t slot = (size_t)b * G + c;
        #pragma unroll
        for (int mi = 0; mi < 2; mi++)
            #pragma unroll
            for (int hl = 0; hl < 2; hl++) {
                float lsum = l_run[mi][hl];
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
                int rho = 16 * (2 * qh + mi) + 8 * hl + g;
                int ti = rho >> 3, head = 8 * h + (rho & 7);
                size_t idx = (slot * L + ti) * 16 + head;
                #pragma unroll
                for (int n = 0; n < 8; n++)
                    *(float2*)(p.part_o + idx * 64 + n * 8 + q4 * 2) = make_float2(o[mi][n][2 * hl] * vscale, o[mi][n][2 * hl + 1] * vscale);
                if (q4 == 0) *(float2*)(p.part_ml + idx * 2) = make_float2(m_run[mi][hl], lsum);
            }
        pos = seg_end;
    }
}

// Combine for (token t, head h): merge partial slots b*G + c over the CTAs c that cover batch b's
// blocks, normalize, RMSNorm over 64 dims, times sigmoid(gate) -> bf16. One block (8 warps) per (t, h).
__global__ void __launch_bounds__(256) attn_combine_kernel(const float* __restrict__ part_o, const float* __restrict__ part_ml,
                                    const float* __restrict__ qkv, const int* __restrict__ seq_lens,
                                    __nv_bfloat16* __restrict__ out, int T, int L, int B, int G, int window) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_o[8][64];
    __shared__ int range[3];
    const int t = blockIdx.x >> 4, h = blockIdx.x & 15;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = t / L;
    if (threadIdx.x < 32) {
        // prefix of block counts up to batch b and b+1
        int before = 0, mine = 0;
        for (int b0 = 0; b0 <= b; b0 += 32) {
            int bb = b0 + lane, nb = 0;
            if (bb <= b) {
                int seq = seq_lens[bb], e = seq + L, a = window ? max(0, seq - window + 1) : 0;
                nb = (e - a + BK - 1) / BK;
            }
            if (bb < b) before += nb;
            if (bb == b) mine = nb;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) { before += __shfl_xor_sync(0xffffffffu, before, o); mine += __shfl_xor_sync(0xffffffffu, mine, o); }
        // total N needed for the partition: sum over all batches
        int tot = 0;
        for (int b0 = 0; b0 < B; b0 += 32) {
            int bb = b0 + lane;
            if (bb < B) {
                int seq = seq_lens[bb], e = seq + L, a = window ? max(0, seq - window + 1) : 0;
                tot += (e - a + BK - 1) / BK;
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) {
            // CTA c covers [floor(N c / G), floor(N (c+1) / G)). First c with end > before:
            // c >= ceil(G (before+1) / N) - 1. Last c with beg < before + mine: c <= ceil(G (before+mine) / N) - 1.
            long N = tot, Gl = G;
            int cf = (int)((Gl * (before + 1) + N - 1) / N) - 1;
            int cl = (int)((Gl * (before + mine) + N - 1) / N) - 1;
            range[0] = max(cf, 0); range[1] = min(cl, G - 1); range[2] = tot;
        }
    }
    __syncthreads();
    const int cf = range[0], cl = range[1];
    float M = -INFINITY;
    const long Nn = range[2];
    auto nonempty = [&](int c) { return (Nn * c) / G < (Nn * (c + 1)) / G; };
    const int ti = t % L;
    for (int c = cf + threadIdx.x; c <= cl; c += 256) if (nonempty(c)) M = fmaxf(M, part_ml[((((size_t)b * G + c) * L + ti) * 16 + h) * 2]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    if (lane == 0) sm_m[warp] = M;
    __syncthreads();
    M = sm_m[0];
    #pragma unroll
    for (int w = 1; w < 8; w++) M = fmaxf(M, sm_m[w]);
    float l = 0.f, o0 = 0.f, o1 = 0.f;
    #pragma unroll 4
    for (int c = cf + warp; c <= cl; c += 8) {
        if (!nonempty(c)) continue;
        size_t idx = (((size_t)b * G + c) * L + ti) * 16 + h;
        float2 ml = *(const float2*)(part_ml + idx * 2);
        float2 v = *(const float2*)(part_o + idx * 64 + 2 * lane);
        float w = ml.x == -INFINITY ? 0.f : exp2f(ml.x - M);
        l += ml.y * w; o0 += v.x * w; o1 += v.y * w;
    }
    sm_o[warp][2 * lane] = o0; sm_o[warp][2 * lane + 1] = o1;
    if (lane == 0) sm_l[warp] = l;
    __syncthreads();
    if (warp == 0) {
        float L_ = 0.f, a0 = 0.f, a1 = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; w++) { L_ += sm_l[w]; a0 += sm_o[w][2 * lane]; a1 += sm_o[w][2 * lane + 1]; }
        a0 /= L_; a1 /= L_;
        float ss = a0 * a0 + a1 * a1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        float2 gt = *(const float2*)(qkv + (size_t)t * 2304 + 1280 + h * 64 + 2 * lane);
        float y0 = a0 * r / (1.f + __expf(-gt.x)), y1 = a1 * r / (1.f + __expf(-gt.y));
        *(__nv_bfloat162*)(out + (size_t)t * 1024 + h * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
    }
}

void attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
                 torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml,
                 int64_t ps, int64_t window, int64_t G, double scale_log2) {
    AttnParams p;
    p.q = (const uint8_t*)q.data_ptr(); p.kc = (const uint8_t*)kc.data_ptr(); p.vc = (const uint8_t*)vc.data_ptr();
    p.page_table = page_table.data_ptr<int>(); p.seq_lens = seq_lens.data_ptr<int>();
    p.k_scale = k_scale.data_ptr<float>(); p.v_scale = v_scale.data_ptr<float>();
    p.part_o = part_o.data_ptr<float>(); p.part_ml = part_ml.data_ptr<float>();
    p.B = page_table.size(0); p.L = q.size(0) / page_table.size(0); p.maxp = page_table.size(1); p.ps = ps; p.window = window;
    p.lgps = 0; while ((1 << p.lgps) < ps) p.lgps++;
    p.chunk = 0; p.nchunk = 0; p.scale_log2 = (float)scale_log2;
    if (p.L == 1) {
        size_t sm = (size_t)NWARP1 * WARP_SMEM;
        cudaFuncSetAttribute(attn_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        launch_pdl(attn_decode_kernel, dim3((int)G), dim3(NWARP1 * 32), sm, at::cuda::getCurrentCUDAStream(), p);
    } else {
        size_t sm = (size_t)VERIFY_SMEM;
        cudaFuncSetAttribute(attn_verify_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        launch_pdl(attn_verify_kernel, dim3((int)G), dim3(128), sm, at::cuda::getCurrentCUDAStream(), p);
    }
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "attn_decode launch: ", cudaGetErrorString(e), " L=", p.L, " G=", G);
}
void attn_combine(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor out,
                  int64_t L, int64_t G, int64_t window) {
    int T = qkv.size(0), B = seq_lens.size(0);
    launch_pdl(attn_combine_kernel, dim3(T * 16), dim3(256), 0, at::cuda::getCurrentCUDAStream(), 
        part_o.data_ptr<float>(), part_ml.data_ptr<float>(), qkv.data_ptr<float>(), seq_lens.data_ptr<int>(),
        (__nv_bfloat16*)out.data_ptr(), T, (int)L, B, (int)G, (int)window);
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "attn_combine launch: ", cudaGetErrorString(e));
}

DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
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
template <int N> DEV void wgmma_dispatch(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
template <> DEV void wgmma_dispatch<8>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n8(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_dispatch<16>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n16(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_dispatch<32>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n32(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_dispatch<64>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n64(d, a0, a1, a2, a3, desc); }
template <> DEV void wgmma_dispatch<96>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { wgmma_n96(d, a0, a1, a2, a3, desc); }


constexpr int WG_MAXR = 2048;
constexpr int WG_MAXITEM = 96;
constexpr int NMAX = 96;
constexpr int WG_SQ = 2;                          // quads per stage
constexpr int WG_NSTG = 3;                        // stages

struct WgItems {
    int n_items, total_routes;
    int item_e[WG_MAXITEM], item_st[WG_MAXITEM], item_n[WG_MAXITEM], item_unit0[WG_MAXITEM + 1];
};

struct TMaps { CUtensorMap m[5]; };   // box heights 8, 16, 32, 64, 96

DEV int wg_slot_of(int k) { int q = k >> 2, i = k & 3; return (i < 2) ? (q * 2 + i) : (8 + q * 2 + (i - 2)); }
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 wg_lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint2 wg_lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }

DEV void wg_decode_quad(uint32_t qaddr, int lane, uint32_t (&A)[4][4]) {
    uint4 wv = wg_lds128(qaddr + lane * 16);
    uint2 sv = wg_lds64(qaddr + 512 + (lane >> 2) * 8);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t sw = j < 2 ? sv.x : sv.y;
        uint32_t b0sel = (j & 1) * 2;
        decode8(words[j], scale_b(sw, 0x4440u | b0sel), scale_b(sw, 0x4440u | (b0sel + 1)), A[j][0], A[j][1], A[j][2], A[j][3]);
    }
}

// NB = box rows reserved per activation tile (max N of this instantiation); 4 slabs (64 rows) per unit, warp w = slab w.
template <int NB> struct Geo {
    static constexpr int WBYTES = 4 * WG_SQ * QB;                 // 4608
    static constexpr int ABYTES = ((WG_SQ * NB * 128 + 1023) / 1024) * 1024;
    static constexpr int STG = ((ABYTES + WBYTES + 1023) / 1024) * 1024;
};

template <bool UP, int N, int NB>
DEV void run_unit(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const CUtensorMap* map,
                  void* __restrict__ out, const WgItems& I, int item, int rb, unsigned char* smem, uint64_t* full, int& ctr) {
    using GG = Geo<NB>;
    constexpr int NSLAB = UP ? 512 : 256;
    constexpr int NSTAGE_U = 64 / WG_SQ;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = I.item_e[item], st = I.item_st[item], n = I.item_n[item];
    const size_t ebytes = (size_t)NSLAB * 64 * QB;
    const uint8_t* wexp = wp + (size_t)e * ebytes;
    const uint32_t sbase = smem_u32(smem);
    auto issue = [&](int s) {
        const int slot = (ctr + s) % WG_NSTG;
        const uint32_t sb = sbase + slot * GG::STG;
        const uint32_t bar = smem_u32(&full[slot]);
        mbar_expect_tx(bar, GG::WBYTES + WG_SQ * N * 128);
        const int q0 = s * WG_SQ, band = q0 >> 4, ql = q0 & 15;
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            const uint8_t* src = wexp + (((size_t)band * NSLAB + (4 * rb + sl)) * 16 + ql) * QB;
            bulk_g2s(sb + GG::ABYTES + sl * WG_SQ * QB, src, WG_SQ * QB, bar);
        }
        #pragma unroll
        for (int qq = 0; qq < WG_SQ; qq++) tma_2d(sb + qq * NB * 128, map, (q0 + qq) * 64, st, bar);
    };
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < WG_NSTG; s++) issue(s);
    }
    float acc[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
    uint32_t A[2][4][4];
    #pragma unroll 1
    for (int s = 0; s < NSTAGE_U; s++) {
        const int sg = ctr + s, slot = sg % WG_NSTG;
        mbar_wait(smem_u32(&full[slot]), (sg / WG_NSTG) & 1);
        const uint32_t sb = sbase + slot * GG::STG;
        #pragma unroll
        for (int qq = 0; qq < WG_SQ; qq++) {
            wg_decode_quad(sb + GG::ABYTES + warp * WG_SQ * QB + qq * QB, lane, A[qq]);
            const uint64_t d0 = make_desc(sb + qq * NB * 128);
            wg_fence();
            #pragma unroll
            for (int j = 0; j < 4; j++) wgmma_dispatch<N>(acc, A[qq][j][0], A[qq][j][1], A[qq][j][2], A[qq][j][3], d0 + 2 * j);
            wg_commit();
            wg_wait<1>();
            if (qq == 0 && s >= 1 && s - 1 + WG_NSTG < NSTAGE_U && tid == 0) issue(s - 1 + WG_NSTG);
        }
    }
    wg_wait<0>();
    ctr += NSTAGE_U;
    __syncthreads();
    const float g = gs[e];
    const int q4 = lane & 3, r = lane >> 2;
    const int slab = 4 * rb + warp;
    if (UP) {
        __nv_bfloat16* tile = (__nv_bfloat16*)smem;   // [N][32 features]
        #pragma unroll
        for (int i = 0; i < N / 8; i++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int col = 8 * i + 2 * q4 + c;
                float lo = acc[4 * i + c] * g, hi = acc[4 * i + 2 + c] * g;
                int lf = warp * 8 + r;
                int pos = (lf & ~15) | wg_slot_of(lf & 15);
                tile[col * 32 + pos] = __float2bfloat16(__fdividef(lo, 1.f + __expf(-lo)) * hi);
            }
        __syncthreads();
        for (int c = threadIdx.x; c < n * 4; c += 128) {
            int col = c >> 2, ch = c & 3;
            *(uint4*)((__nv_bfloat16*)out + (size_t)(st + col) * 4096 + rb * 32 + ch * 8) = *(const uint4*)(tile + col * 32 + ch * 8);
        }
    } else {
        float* tile = (float*)smem;   // [N][64 rows]
        #pragma unroll
        for (int i = 0; i < N / 8; i++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int col = 8 * i + 2 * q4 + c;
                tile[col * 64 + warp * 16 + r] = acc[4 * i + c] * g;
                tile[col * 64 + warp * 16 + 8 + r] = acc[4 * i + 2 + c] * g;
            }
        __syncthreads();
        for (int c = threadIdx.x; c < n * 16; c += 128) {
            int col = c >> 4, ch = c & 15;
            *(float4*)((float*)out + (size_t)(st + col) * 4096 + rb * 64 + ch * 4) = *(const float4*)(tile + col * 64 + ch * 4);
        }
    }
    (void)slab;
    __syncthreads();
}

// SMALL: items with n <= 32 (64-row units, up to 4 CTAs/SM); LARGE: n > 32 (N in {64, 96}, 2 CTAs/SM).
template <bool UP, bool LARGE>
__global__ void __launch_bounds__(128, LARGE ? 2 : 4)
moe_wg_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __grid_constant__ TMaps maps,
              void* __restrict__ out, const int* __restrict__ items_dev, int* __restrict__ counter) {
    PDL_WAIT(); PDL_TRIGGER();
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t full[WG_NSTG];
    __shared__ WgItems I;
    __shared__ int next_unit;
    for (int k = threadIdx.x; k < (int)(sizeof(WgItems) / 4); k += blockDim.x) ((int*)&I)[k] = items_dev[k];
    if (threadIdx.x == 0) {
        for (int s = 0; s < WG_NSTG; s++) mbar_init(smem_u32(&full[s]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int k = 0; k < 5; k++) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&maps.m[k]) : "memory");
    }
    __syncthreads();
    constexpr int RB = UP ? 128 : 64;   // 64-row blocks per item
    // items are sorted by n descending: large items first. This kernel handles its class only.
    int i0 = 0, i1 = I.n_items;
    if (LARGE) { i1 = 0; while (i1 < I.n_items && I.item_n[i1] > 32) ++i1; }
    else { while (i0 < I.n_items && I.item_n[i0] > 32) ++i0; }
    const int total = (i1 - i0) * RB;
    int ctr = 0;
    if (threadIdx.x == 0) next_unit = atomicAdd(counter, 1);
    __syncthreads();
    while (true) {
        int u = next_unit;
        if (u >= total) break;
        __syncthreads();
        if (threadIdx.x == 0) next_unit = atomicAdd(counter, 1);
        int item = i0 + u / RB, rb = u % RB;
        int n = I.item_n[item];
        if (LARGE) {
            if (n <= 64) run_unit<UP, 64, 96>(wp, gs, &maps.m[3], out, I, item, rb, smem, full, ctr);
            else run_unit<UP, 96, 96>(wp, gs, &maps.m[4], out, I, item, rb, smem, full, ctr);
        } else {
            if (n <= 8) run_unit<UP, 8, 32>(wp, gs, &maps.m[0], out, I, item, rb, smem, full, ctr);
            else if (n <= 16) run_unit<UP, 16, 32>(wp, gs, &maps.m[1], out, I, item, rb, smem, full, ctr);
            else run_unit<UP, 32, 32>(wp, gs, &maps.m[2], out, I, item, rb, smem, full, ctr);
        }
    }
}

// Prep: items from ids (one CTA), compact route rows; Xs[row][slot-ordered k] = x[token(row)] for w13.
__global__ void moe_wg_prep_kernel(const int* __restrict__ ids, const int* __restrict__ local_start_p, int T,
                                   int* __restrict__ items_dev, int* __restrict__ inv, int* __restrict__ counters, int min_n, int nmax) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ int wcnt[WG_MAXR / 32][NEXP];
    __shared__ int cnt_e[NEXP], start_e[NEXP];
    const int n = T * 8, nch = (n + 31) / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int ls = local_start_p[0];
    for (int k = threadIdx.x; k < nch * NEXP; k += blockDim.x) (&wcnt[0][0])[k] = 0;
    __syncthreads();
    for (int c = warp; c < nch; c += nw) {
        int i = c * 32 + lane;
        int e = i < n ? ((ids[i] - ls) % 256 + 256) % 256 : 255;
        unsigned m = __match_any_sync(0xffffffffu, e);
        if (e < NEXP && __popc(m & ((1u << lane) - 1)) == 0) wcnt[c][e] = __popc(m);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int run = 0;
        for (int c = 0; c < nch; c++) { int v = wcnt[c][lane]; wcnt[c][lane] = run; run += v; }
        int inc = run;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        cnt_e[lane] = run; start_e[lane] = inc - run;
        __syncwarp();
        // items: experts with > min_n routes, in chunks of NMAX; then sorted by size (descending) via ranks
        WgItems* I = (WgItems*)items_dev;
        const int e = lane;
        const int my = cnt_e[e] > min_n ? (cnt_e[e] + nmax - 1) / nmax : 0;
        int incl = my;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
        const int total = min(__shfl_sync(0xffffffffu, incl, 31), WG_MAXITEM);
        __shared__ int ue[WG_MAXITEM], us[WG_MAXITEM], un[WG_MAXITEM];
        for (int c = 0, idx = incl - my; c < my; c++, idx++)
            if (idx < WG_MAXITEM) { ue[idx] = e; us[idx] = start_e[e] + c * nmax; un[idx] = min(nmax, cnt_e[e] - c * nmax); }
        __syncwarp();
        for (int a = lane; a < total; a += 32) {
            int rank = 0;
            for (int b = 0; b < total; b++) rank += (un[b] > un[a]) || (un[b] == un[a] && b < a);
            I->item_e[rank] = ue[a]; I->item_st[rank] = us[a]; I->item_n[rank] = un[a];
        }
        if (lane == 0) {
            I->n_items = total;
            I->total_routes = start_e[NEXP - 1] + cnt_e[NEXP - 1];
            counters[0] = 0; counters[1] = 0; counters[2] = 0; counters[3] = 0;
        }
    }
    __syncthreads();
    for (int c = warp; c < nch; c += nw) {
        int i = c * 32 + lane;
        int e = i < n ? ((ids[i] - ls) % 256 + 256) % 256 : 255;
        unsigned m = __match_any_sync(0xffffffffu, e);
        if (e < NEXP) inv[i] = start_e[e] + wcnt[c][e] + __popc(m & ((1u << lane) - 1));
        else if (i < n) inv[i] = -1;
    }
}

// Xs[inv[route]][slot order] = x[route / 8][k]  (x in natural K order, bf16 [T, 4096])
__global__ void moe_wg_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ inv, __nv_bfloat16* __restrict__ xs) {
    PDL_WAIT(); PDL_TRIGGER();
    const int route = blockIdx.x;
    const int row = inv[route];
    if (row < 0) return;
    const __nv_bfloat16* src = x + (size_t)(route >> 3) * 4096;
    for (int p = threadIdx.x; p < 4096; p += blockDim.x) {
        int g = p & ~15, s = p & 15;
        // slot s holds actual k = map(s)
        int k = s < 8 ? ((s >> 1) * 4 + (s & 1)) : (((s - 8) >> 1) * 4 + 2 + (s & 1));
        xs[(size_t)row * 4096 + p] = src[g + k];
    }
}

void moe_wg_prep(torch::Tensor ids, torch::Tensor ls, torch::Tensor items, torch::Tensor inv, torch::Tensor counters, int64_t min_n) {
    int T = ids.size(0);
    int nmax = (int)(min_n >> 16); if (nmax == 0) nmax = NMAX;
    launch_pdl(moe_wg_prep_kernel, dim3(1), dim3(512), 0, at::cuda::getCurrentCUDAStream(), ids.data_ptr<int>(), ls.data_ptr<int>(), T,
        items.data_ptr<int>(), inv.data_ptr<int>(), counters.data_ptr<int>(), (int)(min_n & 0xFFFF), nmax);
}
void moe_wg_gather(torch::Tensor x, torch::Tensor inv, torch::Tensor xs) {
    launch_pdl(moe_wg_gather_kernel, dim3(inv.size(0)), dim3(256), 0, at::cuda::getCurrentCUDAStream(), (const __nv_bfloat16*)x.data_ptr(),
        inv.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr());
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
static void make_maps(TMaps& M, const void* base, int rows) {
    const int boxes[5] = {8, 16, 32, 64, 96};
    for (int k = 0; k < 5; k++) {
        cuuint64_t dims[2] = {4096, (cuuint64_t)rows};
        cuuint64_t strides[1] = {4096 * 2};
        cuuint32_t box[2] = {64, (cuuint32_t)boxes[k]};
        cuuint32_t estr[2] = {1, 1};
        CUresult r = get_encode()(&M.m[k], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    }
}
template <bool UP, bool LARGE>
static void launch_wg(torch::Tensor& wp, torch::Tensor& gs, const TMaps& M, torch::Tensor& out, torch::Tensor& items, int* counter) {
    constexpr int NB = LARGE ? 96 : 32;
    size_t sm = (size_t)WG_NSTG * Geo<NB>::STG + 1024;
    int grid = 132 * (LARGE ? 2 : 4);
    auto k = moe_wg_kernel<UP, LARGE>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(grid), dim3(128), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(), M,
        out.data_ptr(), items.data_ptr<int>(), counter);
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "moe_wg launch: ", cudaGetErrorString(e));
}
void moe_wg(torch::Tensor wp, torch::Tensor gs, torch::Tensor xin, torch::Tensor out, torch::Tensor items, torch::Tensor counter, int64_t up) {
    TMaps M;
    make_maps(M, xin.data_ptr(), xin.size(0));
    int* c = counter.data_ptr<int>();   // [2]: large, small
    if (up) { launch_wg<true, true>(wp, gs, M, out, items, c); launch_wg<true, false>(wp, gs, M, out, items, c + 1); }
    else { launch_wg<false, true>(wp, gs, M, out, items, c); launch_wg<false, false>(wp, gs, M, out, items, c + 1); }
}


// ---------------------------------------------------------------------------------------------
// Stream-K WGMMA skinny GEMM (T <= 32): out += x[T, K] @ W[N, K]^T. W prepacked tile-major ([N/128][K/64]
// tiles of 128 rows x 64 k, 128B-swizzled smem images, 16 KB each) and streamed by 1-D bulk copies; x by
// 2-D TMA (128B swizzle, OOB rows zero). wgmma m64nTNk16 SS: 2 consumer warpgroups (64 rows each) + 1 producer
// warp. Units (row block, k chunk) rb-major; CTA c takes [U c/G, U (c+1)/G) and flushes with red.add at
// row-block changes. Rows >= N0 go to out1 at (row - N0) % N1 (router hi/lo summed).
// ---------------------------------------------------------------------------------------------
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

template <int TN, int S>
__global__ void __launch_bounds__(288, 1)
wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int ABYTES = 128 * 128;
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = ABYTES + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            // weight tiles issued before the dependency wait: at most prew (a glue kernel before this one is
            // latency-bound; a big prefetch burst delays its memory traffic)
            const int nw0 = npre < prew ? npre : prew;
            for (int i = 0; i < nw0; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();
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
    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    int i = 0;
    for (int u = u0; u < u1;) {
        // one row block at a time: the drain + flush sit outside the k loop (no wgmma wait in a divergent branch)
        const int rb = u / KC;
        const int seg_end = min(u1, (rb + 1) * KC);
        const int i0 = i;
        for (; u < seg_end; ++u, ++i) {
            const int slot = i % S;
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
template <int TN, int S>
static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                         float4* zp, int zn4, int prew) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;
    auto k = wgemm_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);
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
    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}


// ---------------------------------------------------------------------------------------------
// Compressed-weight wgemm (wgemmc): the wgemm schedule with 12-bit lossless weight tiles (see _ct_compress): per
// value the low byte (exponent LSB + mantissa) verbatim and a 4-bit code (sign | exp[7:1] - base, per-tile base),
// laid out as each consumer lane's wgmma A fragments; up to 16 exact high-byte patches per tile for values outside
// the window. Consumers decode a tile into registers (12 ALU ops per 8 values) and issue wgmma RS.
// ---------------------------------------------------------------------------------------------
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
__global__ void __launch_bounds__(288, 1)
wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
              float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            const int nw0 = npre < prew ? npre : prew;
            for (int i = 0; i < nw0; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = nw0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;
                tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
            }
            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = u0 + i, kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);
            }
        }
        return;
    }
    const int e0 = esc_off[u0], e1 = esc_off[u1];
    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    // escapes of this CTA's tiles: out[t][row] += (w - v) x[t][k] (v = the decoded stand-in), exact products
    for (int e = e0 + tid; e < e1; e += 256) {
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
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    uint32_t A0[4][4], A1[4][4];
    auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {
        const int slot = ii % S;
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
    for (int u = u0; u < u1;) {
        const int rb = u / KC;
        const int seg_end = min(u1, (rb + 1) * KC);
        const int i0 = i;
        for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
        if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
        wg_wait<0>();
        if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
        flush(rb);
    }
}
template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;
    auto k = wgemmc_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    const __nv_bfloat16* xr = (const __nv_bfloat16*)x.data_ptr();
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemmc_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<32, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
}


// ---------------------------------------------------------------------------------------------
// moeL (T > 32): 256-row units (16 slabs) x one token chunk (n <= 96). 4 consumer warpgroups (64 rows each,
// one slab per warp, decoded into wgmma A registers) share each stage's activation tile; a producer warp
// streams stages (one 9 KB block-major weight copy + an N x 64 activation box by TMA) through a 6-slot
// ring and grabs units dynamically (largest token chunks first). Weights: [E][NS/16][64 quads][16][576].
// ---------------------------------------------------------------------------------------------
constexpr int LS = 8;                         // ring slots (power of 2)
constexpr int L_WB = 16 * QB;                 // 9216 B of weights per stage
constexpr int L_STG = L_WB + 64 * 128;        // + up to 64 activation rows (64 k each)

template <int N> DEV void wgmma_d(float* d, const uint32_t (&a)[4], uint32_t dlo, uint32_t dhi) {
    wgmma_dispatch<N>(d, a[0], a[1], a[2], a[3], ((uint64_t)dhi << 32) | dlo);
}
template <bool UP, int N>
DEV void mL_unit(const WgItems& I, int item, int block, int& s_tot, unsigned char* smem, uint64_t* full, uint64_t* empty,
                 const float* __restrict__ gs, void* __restrict__ out, int wgi, int w, int lane) {
    const int e = I.item_e[item], st = I.item_st[item], n = I.item_n[item];
    float acc[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
    uint32_t A[2][4][4];
    const uint32_t sbase = smem_u32(smem);
    const uint32_t full0 = smem_u32(&full[0]), empty0 = smem_u32(&empty[0]);
    const uint32_t aoff = (wgi * 4 + w) * QB;
    // wgmma smem descriptor: low word = (addr >> 4) | LBO 1 << 16; high word = SBO 1024 >> 4 | 128B swizzle
    const uint32_t dlo0 = (((sbase + L_WB) >> 4) & 0x3FFF) | (1u << 16);
    const uint32_t dhi = (1024u >> 4) | (1u << 30);
    #pragma unroll 1
    for (int q = 0; q < 64; q += 2) {
        #pragma unroll
        for (int qq = 0; qq < 2; qq++) {
            const uint32_t slot = (uint32_t)s_tot & (LS - 1);
            mbar_wait(full0 + slot * 8, ((uint32_t)s_tot / LS) & 1);
            const uint32_t sb = sbase + slot * L_STG;
            wg_decode_quad(sb + aoff, lane, A[qq]);
            const uint32_t dlo = dlo0 + slot * (L_STG >> 4);
            wg_fence();
            #pragma unroll
            for (int j = 0; j < 4; j++) wgmma_d<N>(acc, A[qq][j], dlo + 2 * j, dhi);
            wg_commit();
            wg_wait<0>();
            // this stage's wgmmas are complete: release it (uniform branch: only warp 0 of the warpgroup)
            if (w == 0) {
                if (lane == 0) mbar_arrive_cta(empty0 + slot * 8);
                __syncwarp();
            }
            ++s_tot;
        }
    }
    const float g = gs[e];
    const int q4 = lane & 3, r = lane >> 2;
    const int slab = block * 16 + wgi * 4 + w;
    if (UP) {
        __nv_bfloat16* o = (__nv_bfloat16*)out;
        const int f = slab * 8 + r;
        const int pos = (f & ~15) | wg_slot_of(f & 15);
        #pragma unroll
        for (int i = 0; i < N / 8; i++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const int col = 8 * i + 2 * q4 + c;
                if (col < n) {
                    const float lo = acc[4 * i + c] * g, hi = acc[4 * i + 2 + c] * g;
                    o[(size_t)(st + col) * 4096 + pos] = __float2bfloat16(__fdividef(lo, 1.f + __expf(-lo)) * hi);
                }
            }
    } else {
        float* o = (float*)out;
        const int row = slab * 16 + r;
        #pragma unroll
        for (int i = 0; i < N / 8; i++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                const int col = 8 * i + 2 * q4 + c;
                if (col < n) {
                    o[(size_t)(st + col) * 4096 + row] = acc[4 * i + c] * g;
                    o[(size_t)(st + col) * 4096 + row + 8] = acc[4 * i + 2 + c] * g;
                }
            }
    }
}

template <bool UP>
__global__ void __launch_bounds__(544, 1)
moeL_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __grid_constant__ TMaps maps,
            void* __restrict__ out, const int* __restrict__ items_dev, int* __restrict__ counter) {
    constexpr int NB = UP ? 32 : 16;            // 256-row blocks per expert
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    __shared__ __align__(8) uint64_t full[LS], empty[LS];
    __shared__ int2 meta[LS];
    __shared__ WgItems I;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        for (int s = 0; s < LS; s++) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 4); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int k = 0; k < 5; k++) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&maps.m[k]) : "memory");
    }
    PDL_WAIT(); PDL_TRIGGER();
    for (int k = tid; k < (int)(sizeof(WgItems) / 4); k += blockDim.x) ((int*)&I)[k] = items_dev[k];
    __syncthreads();
    const int total = I.n_items * NB;
    if (warp == 16) {
        if (lane == 0) {
            const size_t ebytes = (size_t)NB * 64 * L_WB;
            int s_tot = 0;
            for (int u = atomicAdd(counter, 1); u < total; u = atomicAdd(counter, 1)) {
                const int item = u / NB, block = u - item * NB;
                const int e = I.item_e[item], st = I.item_st[item], n = I.item_n[item];
                const int mi = n <= 8 ? 0 : n <= 16 ? 1 : n <= 32 ? 2 : 3;
                const int nbox = mi == 0 ? 8 : mi == 1 ? 16 : mi == 2 ? 32 : 64;
                const uint8_t* wb = wp + (size_t)e * ebytes + (size_t)block * 64 * L_WB;
                for (int q = 0; q < 64; q++, s_tot++) {
                    const int slot = s_tot % LS;
                    if (s_tot >= LS) mbar_wait(smem_u32(&empty[slot]), ((s_tot / LS) - 1) & 1);
                    meta[slot] = make_int2(u, q);
                    const uint32_t sb = smem_u32(smem + slot * L_STG);
                    const uint32_t fb = smem_u32(&full[slot]);
                    mbar_expect_tx(fb, L_WB + nbox * 128);
                    bulk_g2s(sb, wb + (size_t)q * L_WB, L_WB, fb);
                    tma_2d(sb + L_WB, &maps.m[mi], q * 64, st, fb);
                }
            }
            // end marker
            const int slot = s_tot % LS;
            if (s_tot >= LS) mbar_wait(smem_u32(&empty[slot]), ((s_tot / LS) - 1) & 1);
            meta[slot] = make_int2(-1, 0);
            mbar_arrive_cta(smem_u32(&full[slot]));
        }
        return;
    }
    const int wgi = warp >> 2, w = warp & 3;
    int s_tot = 0;
    while (true) {
        const int slot = s_tot % LS;
        mbar_wait(smem_u32(&full[slot]), (s_tot / LS) & 1);
        const int u = meta[slot].x;
        if (u < 0) break;
        const int item = u / NB, block = u - item * NB;
        const int n = I.item_n[item];
        if (n <= 8) mL_unit<UP, 8>(I, item, block, s_tot, smem, full, empty, gs, out, wgi, w, lane);
        else if (n <= 16) mL_unit<UP, 16>(I, item, block, s_tot, smem, full, empty, gs, out, wgi, w, lane);
        else if (n <= 32) mL_unit<UP, 32>(I, item, block, s_tot, smem, full, empty, gs, out, wgi, w, lane);
        else mL_unit<UP, 64>(I, item, block, s_tot, smem, full, empty, gs, out, wgi, w, lane);
    }
}
void moeL(torch::Tensor wp, torch::Tensor gs, torch::Tensor xin, torch::Tensor out, torch::Tensor items, torch::Tensor counter, int64_t up) {
    TMaps M;
    make_maps(M, xin.data_ptr(), xin.size(0));
    size_t sm = (size_t)LS * L_STG + 1024;
    auto st = at::cuda::getCurrentCUDAStream();
    if (up) {
        cudaFuncSetAttribute(moeL_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        launch_pdl(moeL_kernel<true>, dim3(132), dim3(544), sm, st, (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(), M,
            out.data_ptr(), items.data_ptr<int>(), counter.data_ptr<int>());
    } else {
        cudaFuncSetAttribute(moeL_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        launch_pdl(moeL_kernel<false>, dim3(132), dim3(544), sm, st, (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(), M,
            out.data_ptr(), items.data_ptr<int>(), counter.data_ptr<int>());
    }
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "moeL launch: ", cudaGetErrorString(e));
}

void qk_prep(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor inv_freq,
             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q_out, torch::Tensor k_cache,
             torch::Tensor v_cache, int64_t rope) {
    int T = qkv.size(0);
    launch_pdl(qk_prep_kernel, dim3(T), dim3(640), 0, at::cuda::getCurrentCUDAStream(), 
        qkv.data_ptr<float>(), positions.data_ptr<int64_t>(), cache_loc.data_ptr<int64_t>(), inv_freq.data_ptr<float>(),
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (__nv_fp8_e4m3*)q_out.data_ptr(),
        (__nv_fp8_e4m3*)k_cache.data_ptr(), (__nv_fp8_e4m3*)v_cache.data_ptr(), (int)rope);
}
void norm_gate(torch::Tensor attn, torch::Tensor qkv, torch::Tensor out) {
    int T = qkv.size(0);
    int warps = T * 16;
    launch_pdl(norm_gate_kernel, dim3((warps + 7) / 8), dim3(256), 0, at::cuda::getCurrentCUDAStream(), 
        (const __nv_bfloat16*)attn.data_ptr(), qkv.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), T);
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
void prenorm_expert(torch::Tensor p, torch::Tensor gain, torch::Tensor out) {
    int T = p.size(0);
    launch_pdl(prenorm_expert_kernel, dim3(T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), 
        p.data_ptr<float>(), gain.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
}
void prenorm_zero(torch::Tensor p, torch::Tensor gain, torch::Tensor out, torch::Tensor ids, torch::Tensor ls, torch::Tensor h13, torch::Tensor y) {
    int T = p.size(0);
    launch_pdl(prenorm_zero_kernel, dim3(T > 64 ? T : 64), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(), gain.data_ptr<float>(),
        (__nv_bfloat16*)out.data_ptr(), ids.data_ptr<int>(), ls.data_ptr<int>(), T, h13.data_ptr<float>(), y.data_ptr<float>());
}
void wg_norm_gather(torch::Tensor p, int64_t ldp, torch::Tensor gain, torch::Tensor inv, torch::Tensor xs) {
    int nr = inv.size(0);
    launch_pdl(wg_norm_gather_kernel, dim3(nr < 264 ? nr : 264), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(), (int)ldp,
        gain.data_ptr<float>(), inv.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr(), nr);
}

void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb) {
    int T = s.size(0);
    launch_pdl(boundary_mc_kernel, dim3(BND_CTAS), dim3(256), 0, at::cuda::getCurrentCUDAStream(), b.data_ptr<float>(), (int)b.size(1),
        use_gb ? gb.data_ptr<float>() : (const float*)nullptr, s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
        gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), mom.data_ptr<float>(),
        (unsigned int*)(mom.data_ptr<float>() + T * 4), T, (float)eps_b, (float)eps_s, (float4*)zb.data_ptr(), (int)(zb.numel() / 4));
}
void route_prenorm(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls,
                   torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor h13, torch::Tensor y, torch::Tensor table) {
    int T = logits.size(0);
    launch_pdl(route_prenorm_kernel, dim3((T + 15) / 16 + T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), logits.data_ptr<float>(),
        bias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), ls.data_ptr<int>(), T, p.data_ptr<float>(),
        gain.data_ptr<float>(), (__nv_bfloat16*)pn.data_ptr(), h13.data_ptr<float>(), y.data_ptr<float>(), table.data_ptr<int>());
}

void routing(torch::Tensor logits, int64_t ld, int64_t lo_off, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts) {
    int T = ids.size(0);
    launch_pdl(routing_kernel, dim3((T + 7) / 8), dim3(256), 0, at::cuda::getCurrentCUDAStream(),
        logits.data_ptr<float>(), bias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), T, (int)ld, (int)lo_off);
}

// MoE input prep. CTAs [0, T): pn[t] = bf16(rms(p[t]) * gain), row-major. CTAs [T, T + ceil(T/16)): one warp per
// token: top-8 of sigmoid(logit * m) + bias (keys: order-preserving score bits, low 8 dropped, | 255 - e; ties ->
// lower e), weights = score / sum. Weight-side loads go before the PDL wait; the routing runs once on stale data
// before the wait so its code is warm (cold L2 = cold instruction fetch).
#define MP_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }
__global__ void __launch_bounds__(512) moeprep_kernel(const float* __restrict__ p, int ldp, const float* __restrict__ logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T) {
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    if ((int)blockIdx.x < T) {
        const int t = blockIdx.x, i0 = tid * 8;
        const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
        PDL_WAIT(); PDL_TRIGGER();
        float v[8];
        const float* pr = p + (size_t)t * ldp + i0;
        *(float4*)&v[0] = __ldcg((const float4*)pr); *(float4*)&v[4] = __ldcg((const float4*)(pr + 4));
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss += v[k] * v[k];
        const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        __align__(16) __nv_bfloat162 hv[4];
        hv[0] = __floats2bfloat162_rn(v[0] * r * g0.x, v[1] * r * g0.y);
        hv[1] = __floats2bfloat162_rn(v[2] * r * g0.z, v[3] * r * g0.w);
        hv[2] = __floats2bfloat162_rn(v[4] * r * g1.x, v[5] * r * g1.y);
        hv[3] = __floats2bfloat162_rn(v[6] * r * g1.z, v[7] * r * g1.w);
        *(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
        return;
    }
    const int lane = tid & 31, gw = ((int)blockIdx.x - T) * 16 + (tid >> 5);
    if (gw >= T) { PDL_WAIT(); PDL_TRIGGER(); return; }
    float bi[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) bi[k] = __ldg(bias + k * 32 + lane);
    #pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) { PDL_WAIT(); PDL_TRIGGER(); }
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
        // sort the lane's 8 keys descending (Batcher odd-even merge sort, 19 compare-exchanges)
        MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
        MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
        MP_CAS(k1, k2) MP_CAS(k5, k6)
        MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
        MP_CAS(k2, k4) MP_CAS(k3, k5)
        MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
        // butterfly: keep the top 8 of (mine, partner's) = bitonic max-half, then bitonic-sort it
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
        // lane r < 8: pick r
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
        if (pass == 1 && lane < 8) {
            ids[gw * 8 + lane] = e;
            wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
        }
    }
}
void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T) {
    launch_pdl(moeprep_kernel, dim3(T + (T + 15) / 16), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),
        (int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T);
}

// fp32 -> bf16 (8 per thread), PDL-launched so its launch hides behind the producer.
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
"""

CPP_SRC = """
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void cvt_bf16(torch::Tensor in, torch::Tensor out);
void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T);
void route_prep(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls,
                torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor tab);
void moe2_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter);
void moe2_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw);
void moe2_finalize(torch::Tensor z, torch::Tensor ssp, torch::Tensor tab, torch::Tensor wts, torch::Tensor out);
int64_t rtab_ints();
void moe3_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter, int64_t nw);
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);
void moeL(torch::Tensor wp, torch::Tensor gs, torch::Tensor xin, torch::Tensor out, torch::Tensor items, torch::Tensor counter, int64_t up);
void moe5_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter, torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls, int64_t stages, torch::Tensor ids, torch::Tensor wts);
void moe5_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw, int64_t stages, torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls);
void moe4_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter, int64_t gsz, torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls);
void prenorm_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor tab, int64_t route);
void moe4_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw, int64_t gsz);
void moe3_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw, int64_t nw);


void gemv(torch::Tensor wp, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf);
void qk_prep(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor inv_freq,
             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q_out, torch::Tensor k_cache,
             torch::Tensor v_cache, int64_t rope);
void norm_gate(torch::Tensor attn, torch::Tensor qkv, torch::Tensor out);
void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,
               torch::Tensor s_out, torch::Tensor h_out);
void boundary2(torch::Tensor f, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain_f,
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out, torch::Tensor zb);
void prenorm_expert(torch::Tensor p, torch::Tensor gain, torch::Tensor out);
void routing(torch::Tensor logits, int64_t ld, int64_t lo_off, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts);
void moe_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor xp, torch::Tensor ids, torch::Tensor ls, torch::Tensor h13, torch::Tensor table,
            torch::Tensor y, torch::Tensor bar);
void moe_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor ids, torch::Tensor ls, torch::Tensor y);
void silu_mul(torch::Tensor h13, torch::Tensor table, torch::Tensor inter);
void moe_finalize(torch::Tensor y, torch::Tensor table, torch::Tensor wts, torch::Tensor post_w, torch::Tensor out);
void prenorm_zero(torch::Tensor p, torch::Tensor gain, torch::Tensor out, torch::Tensor ids, torch::Tensor ls, torch::Tensor h13, torch::Tensor y);
void moe_wg_prep(torch::Tensor ids, torch::Tensor ls, torch::Tensor items, torch::Tensor inv, torch::Tensor counters, int64_t min_n);
void moe_wg(torch::Tensor wp, torch::Tensor gs, torch::Tensor xin, torch::Tensor out, torch::Tensor items, torch::Tensor counter, int64_t up);
void wg_norm_gather(torch::Tensor p, int64_t ldp, torch::Tensor gain, torch::Tensor inv, torch::Tensor xs);
void boundary_mc(torch::Tensor b, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb, torch::Tensor zb);
void route_prenorm(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls,
                   torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor h13, torch::Tensor y, torch::Tensor table);
void attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
                 torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml,
                 int64_t ps, int64_t window, int64_t G, double scale_log2);
void attn_combine(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor out,
                  int64_t L, int64_t G, int64_t window);
"""

_ext = None


def _load():
    global _ext
    if _ext is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _ext = load_inline("muse_layer_v31", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["gemv", "qk_prep", "norm_gate", "boundary1", "boundary2", "prenorm_expert", "routing",
                                      "moe_up", "moe_down", "silu_mul", "moe_finalize", "attn_decode", "attn_combine", "prenorm_zero",
                                      "moe_wg_prep", "moe_wg", "wg_norm_gather", "boundary_mc", "route_prenorm",
                                      "route_prep", "moe2_up", "moe2_down", "moe2_finalize", "rtab_ints", "moe3_up", "moe3_down", "moe4_up", "moe4_down", "prenorm_route", "wgemm", "moe5_up", "moe5_down", "moeL", "moeprep", "cvt_bf16", "wgemmc"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _ext


ATTN_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEVI __device__ __forceinline__

namespace {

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
};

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
DEVI void cp_async8(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(dst), "l"(src) : "memory");
}
DEVI void cp_async4(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

DEVI void hmma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 E4M3 bytes -> two f16x2 (bytes 0,1 -> lo; bytes 2,3 -> hi). Exact.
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
// 16 / 8 bytes into a cluster CTA's shared memory, counted on that CTA's transaction barrier.
DEVI void st_async_v4(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
// 4 f32 -> 4 e4m3 bytes (byte 0 = x0), saturating
DEVI uint32_t pack4_e4m3(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  uint32_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(x1), "f"(x0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(x3), "f"(x2));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(r) : "h"(lo), "h"(hi));
  return r;
}
DEVI void st_async_v2(uint32_t raddr, float a, float b, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n"
               :: "r"(raddr), "f"(a), "f"(b), "r"(rbar) : "memory");
}

// 16-byte chunk swizzle inside each 128-byte half row (conflict-free fragment loads).
DEVI int swz(int tok) { return (tok & 6) ^ ((tok & 1) << 2); }
DEVI const uint8_t* krow(const uint8_t* tile, int key, int chunk) { return tile + key * 256 + ((chunk ^ swz(key)) << 4); }
DEVI const uint8_t* vrow(const uint8_t* tile, int key, int chunk) { return tile + key * 256 + 128 + ((chunk ^ swz(key)) << 4); }

// ---------------------------------------------------------------- q_len 1: S^T = K.Q^T
struct Acc1 {
  float o[4][4];   // O^T: [dm][0,1] = dim 8g+2dm, heads 2t, 2t+1; [dm][2,3] = dim 8g+2dm+1
  float m[2], l[2];
};

// One warp: kv head h, keys [key_off, key_off + 32) of the tile.
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],
                  Acc1& A, float cs, int h, int key_off, int g, int t) {
  float s[2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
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
    for (int mi = 0; mi < 2; mi++)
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
  for (int mi = 0; mi < 2; mi++) {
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

// ---------------------------------------------------------------- q_len 8: S = Q.K^T
struct Acc8 {
  float o[2][8][4];  // [m-tile][n-tile i][e]: e0 row g dim 16t+i, e1 row g dim 16t+8+i, e2/e3 row g+8
  float m[2][2], l[2][2];
};

// One warp: kv head h, m-tiles mt0, mt0+1 (m-tile mt: tokens 2mt (row g), 2mt+1 (row g+8)); 32 keys.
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


// ---------------------------------------------------------------- wgmma (FP8, A in registers)
// B descriptor: K-major, 64-byte rows, 64B swizzle (chunk ^= (row >> 1) & 3), 8-row groups 512 B apart.
DEVI uint64_t desc_sw64(uint32_t saddr) {
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
// Pin wgmma register operands: the tensor core reads A fragments and accumulators asynchronously, so
// the compiler must neither reuse nor touch those registers between issue and wgmma.wait_group.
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
// A from shared memory too: register-A wgmma inside a loop gets its A registers reallocated by ptxas.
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
// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).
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
DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// ---------------------------------------------------------------- merge helpers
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
// rms norm over the row's 64 dims (16 consecutive lanes) x sigmoid(gate) -> bf16. All lanes call.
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

// ---------------------------------------------------------------- kernel
// Merge of n partial rows (m, l, O) held at `rows` (stride PSTR floats) for dims 4*d4..4*d4+3:
// max first, then the weighted sums.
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

// Merge of n normalized partial rows (64 f16 dims, then f32 m, l at float offset 32; stride in floats):
// weights l_k 2^(m_k - M), all loads in flight.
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
// Merge of the K (<= 16) cluster partials of one row from global memory (L2), every load in flight.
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
// Arrival on a request's counter (acq_rel: publishes this CTA's partial, acquires the others').
DEVI int arrive_last(int* ctr, int K) {
  int old;
  asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ctr) : "memory");
  const int last = old == K - 1;
  if (last) *ctr = 0;
  return last;
}

// merge_rows over contributions k = k0, k0 + kstep, ... < n.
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

// Shared-memory map (bytes): tile ring | page-table ring | Qs (f16 queries) | RoPE table | new K/V
// (FP8) | flags + transaction barrier | gates of this CTA's output rows | staged new key/value rows
// (bf16) | RX (partials pushed by the cluster's warps for this CTA's rows). The query rows are
// staged (bf16) in the last tile-ring slot, which the gathers first use after the prologue.
template <int L>
__global__ void __launch_bounds__(NTHR, 2) attn_kernel(Params p, int chunk) {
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
  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);            // [C*WPR][nmine_max][PSTR]
  uint8_t* qstg = tiles + (STAGES - 1) * TILE * 256;                  // [NQ][128] bf16

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rank = cluster_rank();
  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;
  const int h = warp & 1;
  const int nparts = p.K * C, q = kc * C + rank;
  const int nmine = (ROWS - rank + C - 1) / C;   // output rows this CTA merges: rank, rank + C, ...
  const int NC = C * WPR;                        // contributions per row
  const size_t tok0 = (size_t)b * L;

  // ---- 1. independent loads: sequence length, cache scales, page-table prefetch, then the query/
  // key/value rows and gates (cp.async); nothing below waits on them until the page-table entries
  // are requested.
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  if (p.pt_prefetch) {   // page-table row into L2 while the length is in flight (small batches)
    const int nl = (p.max_pages * 4 + 127) / 128;
    for (int k = q * NTHR + tid; k < nl; k += nparts * NTHR)
      asm volatile("prefetch.global.L2 [%0];\n" :: "l"(reinterpret_cast<const char*>(ptab) + k * 128));
  }
  for (int k = tid; k < (NQ + NKV) * 8; k += NTHR) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8, 16);
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += NTHR) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
  }
  cp_commit();
  if (tid == 0) {
    mbar_init(smem_u32(rxbar), 1);
    mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));
  }
  cluster_arrive();   // waited on before the first remote push (barrier init visible cluster-wide)
  const int page_mask = (1 << p.page_shift) - 1;
  // Keys [p0, p1) (cached keys, then the block's new keys from position s). Full attention: fixed
  // chunks of positions, so the page-table entries are requested before the length arrives;
  // sliding window: equal shares of the window.
  int p0, p1 = 0, ntiles;
  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {
    const int lo = max(0, s - p.window + 1);
    const int N = s + L - lo;
    p0 = lo + (int)((long long)q * N / nparts);
    p1 = lo + (int)((long long)(q + 1) * N / nparts);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);

  auto issue_idx = [&](int tl) {
    if (tl < ntiles && tid < TILE) {
      const int pos = p0 + tl * TILE + tid;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * STAGES)) * TILE + 4 * (tid & 15) + (tid >> 4)), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  // Thread (warp w, lane l) handles chunk l & 7 of the K and V rows of tokens 4w + (l >> 3) + 16k,
  // k = 0..3 (each warp instruction covers 4 full 128 B rows): cached rows by cp.async, the block's
  // new rows copied from newkv, anything else zero-filled.
  const int fc = lane & 7, ftk = 4 * warp + (lane >> 3);
  uint32_t so1[4];   // swizzled offset of this thread's K chunk of token ftk + 16k inside a tile (V: + 128)
  #pragma unroll
  for (int k = 0; k < 4; k++) { const int tk = ftk + 16 * k; so1[k] = tk * 256 + ((fc ^ swz(tk)) << 4); }
  const uint8_t* kb_t = kbase + fc * 16;
  const uint8_t* vb_t = vbase + fc * 16;
  const uint32_t tiles_u = smem_u32(tiles);
  auto issue_gather = [&](int tl, bool with_new) {
    if (tl >= ntiles) return;
    const int pos0 = p0 + tl * TILE;
    const int4 r4 = *reinterpret_cast<const int4*>(idxr + (tl % (2 * STAGES)) * TILE + 4 * ftk);
    const int pg[4] = {r4.x, r4.y, r4.z, r4.w};
    if (p.page_shift == 0 && pos0 + TILE <= min(s, maxpos)) {   // a whole tile of cached keys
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
        const long long row = ((long long)pg[k] << p.page_shift) + (pos & page_mask);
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
  // the new rows of the first STAGES - 1 tiles, gathered before the prologue produced them
  auto patch_new = [&]() {
    #pragma unroll 1
    for (int tl = 0; tl < min(ntiles, STAGES - 1); tl++) {
      uint8_t* dst = tiles + (tl % STAGES) * TILE * 256;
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

  // ---- 2. page-table entries; RoPE table and the query/key/value rows while they arrive
  for (int tl = 0; tl < 2 * STAGES - 1; tl++) issue_idx(tl);
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;
  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
  cp_wait<1>();
  __syncthreads();
  if (p.rope) {
    for (int k = tid; k < L * 32; k += NTHR) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
  cp_wait<0>();
  __syncthreads();
  // the first tiles' gathers fly while the query/key/value rows are prepared
  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }
  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += NTHR / 4) {
    const int r = r0 + (tid >> 2), u = tid & 3;   // 4 threads per row, dims 16u..16u+15
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);
    int j = 0, kind = 0, hh = 0, i = 0;
    if (isq) { j = r >> 4; const int qq = r & 15; hh = qq >> 3; i = qq & 7; }
    else { const int rr = r - NQ; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hh = rr & 1; }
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
  __syncthreads();
  if (has_new) patch_new();

  Acc1 a1;
  Acc8 a8;
  uint32_t qb[4][2];
  uint32_t qa[2][4][4];
  if (L == 1) {
    // B = Q^T: head g of kv head h, dims [16t, 16t+16): k-step r -> words 2r, 2r+1
    const uint4 w0 = *reinterpret_cast<const uint4*>(Qs + (h * QR + g) * QSTR + t * 32);
    const uint4 w1 = *reinterpret_cast<const uint4*>(Qs + (h * QR + g) * QSTR + t * 32 + 16);
    qb[0][0] = w0.x; qb[0][1] = w0.y; qb[1][0] = w0.z; qb[1][1] = w0.w;
    qb[2][0] = w1.x; qb[2][1] = w1.y; qb[3][0] = w1.z; qb[3][1] = w1.w;
    a1.m[0] = a1.m[1] = -INFINITY; a1.l[0] = a1.l[1] = 0.f;
    #pragma unroll
    for (int dm = 0; dm < 4; dm++) a1.o[dm][0] = a1.o[dm][1] = a1.o[dm][2] = a1.o[dm][3] = 0.f;
  } else {
    // A = Q: m-tiles 2*(warp>>1) + {0,1}; m-tile mt rows 16mt+g, 16mt+8+g of kv head h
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

  // ---- 3. main loop over the keys [p0, p1)
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    __syncthreads();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    issue_gather(it + STAGES - 1, true);
    issue_idx(it + 2 * STAGES - 1);
    cp_commit();
    const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
    const int pos0 = p0 + it * TILE;
    const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
    if (L == 1) {
      tile_l1(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp >> 1), g, t);
    } else {
      #pragma unroll 1
      for (int c32 = 0; c32 < TILE / 32; c32++)
        chunk_l8(tile, 32 * c32, pos0, p0, p1, need_mask, s, p.window, qa, a8, cs, h, 2 * (warp >> 1), g, t);
    }
  }

  // ---- 4. push this warp's partial rows to the CTAs that merge them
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
    // normalized partial rows in f16 (one 16-byte store per row and thread: dims 8g..8g+7), merged with
    // weights l 2^(m - M)
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      float l = a1.l[c];
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      l += __shfl_xor_sync(0xffffffffu, l, 16);
      const float inv = l > 0.f ? rcp_approx(l) : 0.f;
      const int row = h * 8 + 2 * t + c, d = row % C, ri = row / C;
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

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters. R rows per pass, GP
  // groups of 16 threads per row: every thread takes the row's max over all contributions, each group
  // sums every GP-th contribution's weighted (l, O), groups add up through a shuffle and smem.
  mbar_wait(smem_u32(rxbar), 0);
  const int d4 = tid & 15, g16 = tid >> 4;
  const int R = nmine >= 8 ? 8 : (nmine >= 4 ? 4 : (nmine >= 2 ? 2 : 1)), GP = 8 / R;
  float* scr = reinterpret_cast<float*>(tiles);   // [8][16][8]
  // R rows per pass, GP groups of 16 threads per row (4 dims each); group gsub merges contributions
  // gsub, gsub + GP, ... (at most 4, all loads in flight) under its own max, then the groups combine
  // (rescaled): pairs through a shuffle, warps through shared memory.
  #pragma unroll 1
  for (int r0 = 0; r0 < nmine; r0 += R) {
    const int ri = r0 + g16 / GP, gsub = g16 % GP;
    const bool act = ri < nmine;
    const int row = rank + C * (act ? ri : 0);
    const float* rows = RX + (act ? ri : 0) * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float2 ml[4];
    uint2 hv[4];
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const int k = gsub + u * GP;
      if (k < NC) {
        ml[u] = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
        hv[u] = reinterpret_cast<const uint2*>(rows + k * rstr)[d4];
      } else {
        ml[u] = make_float2(-INFINITY, 0.f);
        hv[u] = make_uint2(0, 0);
      }
    }
    Part4 a;
    a.m = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
    a.l = 0.f;
    a.o = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int u = 0; u < 4; u++) {
      const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - a.m);
      const float2 o01 = __half22float2(*reinterpret_cast<const __half2*>(&hv[u].x));
      const float2 o23 = __half22float2(*reinterpret_cast<const __half2*>(&hv[u].y));
      a.l += w;
      a.o.x = fmaf(w, o01.x, a.o.x); a.o.y = fmaf(w, o01.y, a.o.y);
      a.o.z = fmaf(w, o23.x, a.o.z); a.o.w = fmaf(w, o23.y, a.o.w);
    }
    auto combine = [&](float m2, float l2, float4 o2) {
      const float mm = fmaxf(a.m, m2);
      const float wa = (a.m == -INFINITY) ? 0.f : ex2(a.m - mm), wb = (m2 == -INFINITY) ? 0.f : ex2(m2 - mm);
      a.l = a.l * wa + l2 * wb;
      a.o.x = a.o.x * wa + o2.x * wb; a.o.y = a.o.y * wa + o2.y * wb;
      a.o.z = a.o.z * wa + o2.z * wb; a.o.w = a.o.w * wa + o2.w * wb;
      a.m = mm;
    };
    if (GP >= 2) {   // groups 2w, 2w+1 (same row) are the two halves of warp w
      const float m2 = __shfl_xor_sync(0xffffffffu, a.m, 16), l2 = __shfl_xor_sync(0xffffffffu, a.l, 16);
      float4 o2;
      o2.x = __shfl_xor_sync(0xffffffffu, a.o.x, 16); o2.y = __shfl_xor_sync(0xffffffffu, a.o.y, 16);
      o2.z = __shfl_xor_sync(0xffffffffu, a.o.z, 16); o2.w = __shfl_xor_sync(0xffffffffu, a.o.w, 16);
      combine(m2, l2, o2);
    }
    if (GP >= 4) {   // warps of the same row through smem
      float* sc = scr + ((g16 >> 1) * 16 + d4) * 8;
      if ((g16 & 1) == 0) { sc[0] = a.m; sc[1] = a.l; *reinterpret_cast<float4*>(sc + 4) = a.o; }
      __syncthreads();
      if (gsub == 0)
        for (int k = 1; k < GP / 2; k++) {
          const float* o = sc + k * 16 * 8;
          combine(o[0], o[1], *reinterpret_cast<const float4*>(o + 4));
        }
      __syncthreads();
    }
    const bool fin = act && gsub == 0;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    if (p.K == 1) {
      const uint2 gv = fin ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
      finalize_row(p, a, vs, gv, tok0 + j, qh, d4, fin);
    } else if (fin) {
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
  for (int r0 = 0; r0 < nmine; r0 += NTHR / 16) {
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


// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel
// Warpgroup 0 gathers (cp.async) K rows into per-head 64B-swizzled K-major tiles and V rows into a
// landing buffer, then writes V^T per head (keys permuted within each 32-key step to match the P
// fragments taken from the S accumulators), plus 8 rows of ones that turn the row sums into a 9th
// n-block of O. Warpgroups 1, 2 (kv heads 0, 1): S = Q.K^T (m64n64k32, Q in registers), online
// softmax, O += P.V (m64n72k32).
constexpr int NT8 = 384;
constexpr int NVT = 4;                         // V^T (FP8) ring slots
constexpr int PD8 = 4;                         // gather prefetch distance (tiles)
constexpr int NVL = PD8 + 1;                   // V landing slots (tile it + PD8 lands in the slot transposed last round)
constexpr int ST8 = PD8 + NVT;                 // K tile ring: a K slot is regathered once its V^T slot is free
constexpr int KT_BYTES = 64 * 64;              // one head's K (or landed V) tile: 64 rows x 64 B, 64B-swizzled
constexpr int KSTAGE = 2 * KT_BYTES;           // both heads
constexpr int VT_BYTES = 72 * 64;              // one head's V^T tile: 64 dim rows + 8 rows of ones (row sums)
constexpr int VTS = 2 * VT_BYTES;

template <bool PIPE>
__global__ void __launch_bounds__(NT8, 1) attn8_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* kring = smem;                                                 // [ST8][2][64][64] e4m3, 64B-swizzled
  uint8_t* vland = kring + ST8 * KSTAGE;                                 // [NVL][2][64][64] e4m3, 64B-swizzled
  uint8_t* vt = vland + NVL * KSTAGE;                                    // [NVT][2][72][64] e4m3 V^T + ones rows
  int* idxr = reinterpret_cast<int*>(vt + NVT * VTS);                    // [2*ST8][TILE]
  uint8_t* Q8 = reinterpret_cast<uint8_t*>(idxr + 2 * ST8 * TILE);       // [2][64][64] e4m3
  float* sct = reinterpret_cast<float*>(Q8 + 2 * 64 * 64);               // [8][32][2]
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

  // ---- 1. independent loads, barriers
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) { mbar_init(full0 + 8 * i, 128); mbar_init(empty0 + 8 * i, 2); }
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8, 16);
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += NT8) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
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
    // cached keys [lo, s) in whole tiles per CTA; the last CTA also takes the block's new keys
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  // Sliding window: a last tile holding only the block's new keys (K/V made by the prologue, no gather)
  // goes first, while the gathered tiles are still in flight.
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  // producer-side helpers (warpgroup 0 only, wtid in 0..127). Thread (warp w, lane l) owns 16-byte
  // chunk fc = l & 7 of the K and V rows of tokens ftk + 16k, k = 0..3 (ftk = 4w + (l >> 3)): it gathers
  // them and converts its own V chunks, and lane 8 * (l >> 3) + k of the same warp loads their page-table
  // entries, so the producer needs no barrier beyond __syncwarp.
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

  // ---- 2. page-table entries; RoPE table and the query/key/value rows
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
    // producer: the first tiles' gathers fly while the consumers prepare the query/key/value rows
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
    // ---- 3p. producer: gathers PD8 tiles ahead; transposes V into FP8 V^T tiles; full/empty barriers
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
    // V tile (64 keys x 64 dims per head) -> V^T (64 dim rows x 64 keys, K-major, 64B swizzle) with
    // ldmatrix.trans + prmt + stmatrix. Keys inside each 16-key group go in the order the S accumulator
    // holds them ([0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15]), so P needs no shuffles; V^T row n holds dim
    // 16(n>>4) + 2(n&7) + ((n>>3)&1) (un-permuted when the partials are pushed). Warp w: units 2w, 2w+1.
    const uint32_t vland_u = smem_u32(vland), vt_u = smem_u32(vt);
    int vls = 0;   // it % NVL
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<PD8 - 1>();   // this thread's chunks of tile it landed, and its page-table entries of tile it + PD8
      named_bar(1, 128);    // ... everyone's (the transpose reads chunks other threads copied)
      // V^T slot of tile it - NVT (and with it the K slot that tile it + PD8 reuses) released by both consumers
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
    // ---- 3c. consumers: warpgroup wg-1 = kv head h, rows 16*warp + g (+8): token 2*warp (+1), head g.
    // Software-pipelined: while the softmax of tile t+1 runs, the tensor cores do P.V of tile t and Q.K^T
    // of tile t+2, committed as one wgmma group (two S buffers, two P buffers; the loop is unrolled by 2
    // so the buffers are static). Every wgmma and wait is unconditional (ptxas serializes wgmma pipelines
    // with divergent waits): Q.K^T past the last tile is a dummy whose result is ignored, and an odd tile
    // count gets a P = 0 P.V. P' = 2^(S*cs - m + OFFSET) in e4m3; O^T rows 64..71 (V^T ones rows) give
    // the row sums in o[32..35].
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
    // softmax of tile it from sacc into pp; alpha = factor for the accumulated rows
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
      for (int i = 0; i < 32; i++) e[i] = ex2(fmaf(sacc[i], cs, (i & 2) ? nm1 : nm0));
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = e + 16 * kk;
        pp[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);      // row g
        pp[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);      // row g+8
        pp[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);    // row g
        pp[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);  // row g+8
      }
    };
    // one pipeline step: P.V(it) with pcur and Q.K^T(it+2) into sfree as one wgmma group; meanwhile the
    // softmax of tile it+1 (its S completed in the previous step) from snext into pnext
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
      // few tiles per CTA: plain loop, Q.K^T -> softmax -> P.V per tile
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
    // ---- 4c. push partial rows: row (token 2*warp + hf, head h*8 + g). Thread t holds dims 16mm + 4t..+3
    // of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      // normalized by the row sum and sent as f16 (half the cluster traffic); merged with weights l 2^(m - M)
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

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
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


// q_len 8. Warpgroup 0 gathers K and V rows PD8 tiles ahead and transposes V into FP8 V^T tiles;
// warpgroups 1 and 2 take alternate 64-key tiles and do both KV heads of each (two independent
// softmax chains per thread), so the two consumers stay out of lockstep. Barriers per tile: kfull
// (K and V landed), vtfull (V^T written), empty (the consumer's P.V finished: K, V^T slots free).
__global__ void __launch_bounds__(NT8, 1) attn8w_kernel(Params p, int chunk) {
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

  // ---- 1. independent loads, barriers
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < ST8; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * 2 * C * 136));
  }
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += NT8) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {
      const int j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);
    } else {
      const int rr = r - NQ, j = rr >> 2, kind = (rr >> 1) & 1, hh = rr & 1;
      const int off = p.Hq * 64 + kind * p.Hkv * 64 + (grp * HG + hh) * 64;
      cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + off + c * 8, 16);
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += NT8) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + c * 8, 16);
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
    // cached keys [lo, s) in whole tiles per CTA; the last CTA also takes the block's new keys
    const int lo = max(0, s - p.window + 1);
    const int per = ((s - lo + nparts - 1) / nparts + TILE - 1) / TILE * TILE;
    p0 = min(lo + q * per, s);
    p1 = (q == nparts - 1) ? s + L : min(lo + (q + 1) * per, s);
    ntiles = (max(0, p1 - p0) + TILE - 1) / TILE;
  }
  // Sliding window: a last tile holding only the block's new keys (K/V made by the prologue, no gather)
  // goes first, while the gathered tiles are still in flight.
  const bool reord = p.window != 0 && ntiles > 1 && p0 + TILE * (ntiles - 1) >= s;
  auto ptile = [&](int tl) { return reord ? (tl == 0 ? ntiles - 1 : tl - 1) : tl; };
  const int maxpos = p.max_pages << p.page_shift;
  const uint8_t* kbase = p.k_cache + grp * (HG * 64);
  const uint8_t* vbase = p.v_cache + grp * (HG * 64);
  const uint32_t kring_u = smem_u32(kring), vland_u = smem_u32(vland), vt_u = smem_u32(vt);
  // producer-side helpers (warpgroup 0 only, wtid in 0..127). Thread (warp w, lane l) owns 16-byte
  // chunk fc = l & 7 of the K and V rows of tokens ftk + 16k, k = 0..3 (ftk = 4w + (l >> 3)): it gathers
  // them and converts its own V chunks; lane 8 * (l >> 3) + k of the same warp loads their page-table
  // entries (4 consecutive ints per ftk, so one broadcast 16-byte load fetches all four).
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

  // ---- 2. page-table entries; RoPE table and the query/key/value rows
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
    // producer: the first tiles' gathers fly while the consumers prepare the query/key/value rows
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
    // ---- 3p. producer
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
    // V tile (64 keys x 64 dims per head) -> V^T (64 dim rows x 64 keys, K-major, 64B swizzle) with
    // ldmatrix.trans + prmt + stmatrix. Keys inside each 16-key group go in the order the S accumulator
    // holds them ([0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15]), so P needs no shuffles; V^T row n holds dim
    // 16(n>>4) + 2(n&7) + ((n>>3)&1) (un-permuted when the partials are pushed). Warp w: units 2w, 2w+1.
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
      // V^T slot of tile it - NVT (and with it the K slot that tile it + PD8 reuses) released by its consumer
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
    asm volatile("setmaxnreg.inc.sync.aligned.u32 168;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    // ---- 3c. consumers: warpgroup cw takes tiles cw, cw + 2, ...; both kv heads (A: head 0, B: head 1).
    // Rows 16*warp + g (+8): token 2*warp (+1), head g of the KV head's group. Per tile: softmax of S
    // (P' = 2^(S*cs - m + OFFSET) in e4m3; lazy rescale), then P.V of this tile and Q.K^T of the next
    // one as one wgmma group (Q.K^T past the last tile is a dummy whose result is ignored: every wgmma
    // and wait stays unconditional). O^T rows 64..71 (V^T ones rows) give the row sums in o[32..35].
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
        ea[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
        eb[i] = ex2(fmaf(sb[i], cs, (i & 2) ? nm[3] : nm[2]));
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = ea + 16 * kk;
        pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);      // row g
        pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);      // row g+8
        pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);    // row g
        pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);  // row g+8
        const float* f = eb + 16 * kk;
        pb[kk][0] = pack4_e4m3(f[0], f[1], f[4], f[5]);
        pb[kk][1] = pack4_e4m3(f[2], f[3], f[6], f[7]);
        pb[kk][2] = pack4_e4m3(f[8], f[9], f[12], f[13]);
        pb[kk][3] = pack4_e4m3(f[10], f[11], f[14], f[15]);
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
    // ---- 4c. push partial rows: row (token 2*warp + hf, head 8*hh + g); 2 partials per row per CTA
    // (one per consumer). Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1],
    // o[8mm+5] (row g+8: +2).
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hh = 0; hh < 2; hh++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float* o = hh ? ob : oa;
        // normalized by the row sum and sent as f16 (half the cluster traffic); merged with weights l 2^(m - M)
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

  // ---- 5. merge this CTA's rows; K > 1: then across the request's clusters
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

// ---------------------------------------------------------------- q_len 8, one KV head per CTA
// For sliding windows (and other short key ranges): each CTA takes one KV head (64 query rows: 8 tokens
// x 8 heads) of a key range, so a request's two heads run on separate CTAs and every CTA pushes only 64
// partial rows. Warpgroup 0 gathers the head's 64-byte K and V half rows and writes FP8 V^T tiles;
// warpgroups 1 and 2 take alternate 64-key tiles. The two consumers' partials are merged in shared
// memory, pushed (f16, 16-byte stores) to the cluster CTAs that own the rows, merged in one pass (one
// warp per row), normalized and gated.
constexpr int H_PD = 4;                        // gather prefetch distance (tiles): 64 KB of a head's K/V in flight
constexpr int H_NVT = 4;                       // V^T slots
constexpr int H_NVL = H_PD + 1;                // V landing slots
constexpr int H_ST = H_PD + H_NVT;             // K slots
constexpr int H_KT = 64 * 64;                  // one head's K (or landed V) tile, 64B-swizzled
constexpr int H_VT = 72 * 64;                  // V^T tile + 8 rows of ones
constexpr int H_NT = 384;

DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(raddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(rbar) : "memory");
}
DEVI uint32_t h2u(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

template <int OCC>   // CTAs per SM: 2 (80 registers at launch: producer 32, consumers 104) or 1 (168: 40, 232)
__global__ void __launch_bounds__(H_NT, OCC) attn8h_kernel(Params p, int chunk) {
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

  // ---- 1. independent loads, barriers
  const int s = __ldg(p.seq_lens + b);
  const float ks = __ldg(p.k_scale), vs = __ldg(p.v_scale);
  if (tid == 0) {
    for (int i = 0; i < H_ST; i++) { mbar_init(kfull0 + 8 * i, 1); mbar_init(empty0 + 8 * i, 1); }
    for (int i = 0; i < H_NVT; i++) mbar_init(vtfull0 + 8 * i, 4);
    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  cluster_arrive();
  for (int k = tid; k < (NQ + NKV) * 8; k += H_NT) {
    const int r = k >> 3, c = k & 7;
    if (r < NQ) {   // row r = 8j + i: token j, head i of this KV head
      const int j = r >> 3, i = r & 7;
      cp_async16(smem_u32(qstg + r * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (hkv * 8 + i) * 64 + c * 8, 16);
    } else {        // rr = 2j + kind
      const int rr = r - NQ, j = rr >> 1, kind = rr & 1;
      cp_async16(smem_u32(kvstg + rr * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + p.Hq * 64 + kind * p.Hkv * 64 + hkv * 64 + c * 8, 16);
    }
  }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
  if (p.rope && tid >= 32 && tid < 40) cp_async16(smem_u32(sinv + 4 * (tid - 32)), p.inv_freq + 4 * (tid - 32), 16);
  for (int k = tid; k < nmine * 8; k += H_NT) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;
    const int j = row >> 3, i = row & 7;
    cp_async16(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8, 16);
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
    // cached keys [lo, s) in whole tiles per CTA; the last CTA also takes the block's new keys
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
  // producer: thread wtid owns 16-byte chunk fc = wtid & 3 of the head's 64-byte K and V half rows of
  // tokens ftk, ftk + 32 (ftk = wtid >> 2); its two page-table entries are adjacent (one 8-byte load).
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

  // ---- 2. page-table entries; RoPE table and the query/key/value rows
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
    // 4 threads per row (16 dims each): rows 0..63 queries, 64..79 new keys/values (2j + kind)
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
    // ---- 3p. producer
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
    // ---- 3c. consumers: warpgroup cw takes tiles cw, cw + 2, ...; rows 16*warp + g (+8): token 2*warp
    // (+1), head g. Same per-tile schedule as the both-heads kernel, for one head.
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
      for (int i = 0; i < 32; i++) sa[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = sa + 16 * kk;
        pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
        pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
        pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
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
    // ---- 4c. consumer 1 hands its partial to consumer 0 through the (now idle) V landing ring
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
      // push: row (token 2*warp + hf, head g) -> CTA row % C. Thread pairs (t, t^1) trade halves so each
      // holds 8 consecutive dims per 16-dim block it keeps (even t: blocks 0, 2; odd t: 1, 3).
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
          // 8 dims 16*keep + 8*(t>>1) .. +7 (keep = 2k + odd): the even thread's 4 first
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
  // ---- 5. merge this CTA's rows: one warp per row, 4 groups of 8 lanes (8 dims each); group gsub merges
  // contributions gsub, gsub + 4, ... (at most 4 for C <= 16) under its own max; groups combine through
  // shuffles. K > 1: the cluster result goes to global memory and the request's last cluster merges.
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
      // rms norm over the row's 64 dims (8 lanes x 8) x sigmoid(gate) -> bf16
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
  // ---- 5. merge this CTA's rows: G groups of 8 lanes per row (G = 1, 2, 4 for C <= 4, 8, 16), 8 dims per
  // lane; group gsub merges contributions gsub, gsub + G, ... (at most 4) under its own max, then the groups
  // combine through shuffles. K > 1: the cluster result goes to global memory, the last cluster merges.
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
        // rms norm over the row's 64 dims (8 lanes x 8) x sigmoid(gate) -> bf16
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

}  // namespace

void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor gpart, torch::Tensor counter, torch::Tensor out,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_shift, int64_t window, int64_t rope,
         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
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
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const int qr = (L == 1) ? 8 : 64;
  const int rows = L * 16, nmine = (rows + C - 1) / C;
  const int wpr = (L == 1) ? 2 : 1;
  const size_t smem = STAGES * TILE * 256 + 2 * STAGES * TILE * 4 + HG * qr * QSTR + L * 64 * 4 + L * 256 + 208 + nmine * 128 + L * 4 * 128 + (size_t)C * wpr * nmine * PSTR * 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(C, K * p.ngrp * B, 1);
  cfg.blockDim = dim3(NTHR, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = C; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  if (L == 8 && window != 0) {
    // one KV head per CTA: grid (C, K * Hkv * B)
    const int nm = (64 + C - 1) / C;
    const size_t smemh = H_ST * H_KT + H_NVL * H_KT + H_NVT * H_VT + 2 * H_ST * TILE * 4 + 64 * 64 + 8 * 64 * 4 + 8 * 128 + (2 * H_ST + H_NVT + 2) * 8 + 64 + 128
                         + nm * 128 + 16 * 128 + (size_t)C * nm * PSTR_H1 * 4;
    cfg.gridDim = dim3(C, K * Hkv * B, 1);
    cfg.blockDim = dim3(H_NT, 1, 1);
    cfg.dynamicSmemBytes = smemh;
    auto kh = (pt_prefetch & 2) ? attn8h_kernel<1> : attn8h_kernel<2>;
    p.pt_prefetch = pt_prefetch & 1;
    cudaFuncSetAttribute(kh, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemh);
    cudaFuncSetAttribute(kh, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, kh, p, (int)chunk);
    return;
  }
  if (L == 8) {
    // long full-attention ranges: alternating consumers (both heads each); otherwise one head per consumer
    const bool wide = window == 0 && chunk >= 32 * TILE;
    const size_t smem8 = ST8 * KSTAGE + NVL * KSTAGE + NVT * VTS + 2 * ST8 * TILE * 4 + 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * ST8 + NVT + 2) * 8 + 64 + 128
                         + nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;
    cfg.blockDim = dim3(NT8, 1, 1);
    cfg.dynamicSmemBytes = smem8;
    auto kern = wide ? attn8w_kernel : attn8_kernel<false>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem8);
    cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, kern, p, (int)chunk);
    return;
  }
  auto kern = attn_kernel<1>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, kern, p, (int)chunk);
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


def _attn_mod():
    global _attn
    if _attn is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _attn = load_inline("muse_layer_v31_attn", cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _attn


MOE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int NEXP = 32;
constexpr int TOPK = 8;
constexpr int HD = 4096;
constexpr int NCW = 8;                       // consumer warps (two warpgroups)
constexpr int W_PROD = NCW, W_RED = NCW + 1, W_LOAD = NCW + 2, W_HELP = NCW + 3;
constexpr int NTHREADS = (NCW + 4) * 32;     // + producer, reducer, loader and helper warps
constexpr int NPART = 4;                     // partial-sum buffers (consumers -> reducer)
constexpr int GRAN = 1152;                   // 16 rows x 128 K: 1024 B codes + 128 B scales
constexpr int STAGE = 32 * GRAN;             // A unit: one m-tile x full K (36 KB)
constexpr int WMT = 8;                       // m-tiles per W unit (one per consumer warp)
// setmaxnreg split of the launch allocation (384 threads x 168): support warpgroup 56, consumer warpgroups 224
constexpr int REG_LAUNCH = 168, REG_SUPPORT = 56, REG_CONSUMER = 224;
static_assert(NCW * 32 * REG_CONSUMER + 4 * 32 * REG_SUPPORT <= ((NCW + 4) * 32) * REG_LAUNCH, "register pool");
// W stage: 8 m-tiles x KG granules (128 KG of K) of weights, then the token tile (NV x 128 KG bf16). Deeper stages
// for N <= 32 keep twice the weight bytes in flight.
__host__ __device__ constexpr int wkg(int nv) { return nv <= 32 ? 2 : 1; }
__host__ __device__ constexpr int wstages(int nv) { return 32 / wkg(nv); }
__host__ __device__ constexpr int wst(int nv) { return WMT * wkg(nv) * GRAN; }
constexpr int WMAXN = 64;                    // tokens per W pass
#ifdef DBG_NOW
constexpr int WMIN = 100000;
#else
constexpr int WMIN = 9;                      // experts with at least this many tokens take the W path
#endif
constexpr int NSLOT = 4;
constexpr int MAXM = 1024;
constexpr int MAXPAIRS = MAXM * TOPK;
constexpr int NMT1 = 512, NMT2 = 256;        // m-tiles per expert: W13 (8 gate + 8 up rows each), W2
constexpr int CA = 8;                        // schedule cost of an A unit
constexpr int DQ_PER_CTA = 2;                // dynamic pool: A units per CTA (at most a quarter of the phase's)
constexpr int DQ_GRAB = 2;                   // pool units claimed per atomic
constexpr unsigned FULL = 0xffffffffu;

// control words in global memory (zero between calls)
constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;  // C_DQ + ph: pool claims  // cnt1/cnt2: finished m-tiles per expert

__device__ __forceinline__ int wcost(int nv) {  // schedule cost of a W unit (8 m-tiles x full K) by token variant
  return nv <= 16 ? 88 : nv <= 32 ? 95 : nv <= 48 ? 105 : 115;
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
  int nche[NEXP];            // passes per expert (by expert id): completion targets are NMT * nche
  int n_active, nwe;         // active experts; the W experts are order[0, nwe)
  int wp[NEXP], wnv[NEXP], wc[NEXP];  // per W expert (order index): passes, token variant, unit cost
  int wb[2][NEXP + 1];       // W unit prefix per phase
  int wqoff[NEXP];           // per W expert: byte offset of its first pass in xp / ip
  int xpre[NEXP + 1];        // per W expert: prefix of (token, 64-K chunk) packing items
  int nW[2], nA[2];          // W / A units per phase
  int dp[2];                 // per phase: the last dp A units are a dynamic pool (claimed at the phase's end)
  int nwb[2], a0[2], a1[2];  // this CTA: W items per phase, A unit range per phase
  int w13_ack;               // W13 completion markers processed by the reducer
  int rready[2];             // the A range of phase ph is set (cta_range by the reducer warp)
  int rr;                    // Params::rr
  int wtr;                   // trace: first W unit traced
  int cdiff[136];            // cta_range scratch: W cost difference array over CTAs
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
};

constexpr int RING_OFF = 0;
constexpr int PART_OFF = RING_OFF + NSLOT * STAGE;             // partial sums [NPART][NCW][32 lanes] float4
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 32 * 16;
constexpr int NBARS = 4 * NSLOT + 2 * NPART;                   // full, empty, desc, bfull per slot; part full/empty
constexpr int DESC_OFF = BAR_OFF + NBARS * 8;
constexpr int SCHED_OFF = (DESC_OFF + NSLOT * (int)sizeof(Desc) + 15) / 16 * 16;
constexpr int SMEM_BYTES = SCHED_OFF + (int)sizeof(Sched);
static_assert(SMEM_BYTES <= 232448, "shared memory");
static_assert(wst(32) + 32 * 256 * wkg(32) <= STAGE && wst(64) + 64 * 256 * wkg(64) <= STAGE, "W stage");

struct Params {
  const __nv_bfloat16* x;
  uint8_t* xp;               // packed token tiles of the W passes (W13 B operand), written at kernel start
  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  const int* ids;
  const float* topw;
  int M, local_start;
  const int* ls_ptr;          // device local_start (layer input)
  int rr;                    // round-robin A units when a phase has no W units
  const uint8_t* w1;
  const uint8_t* w2;
  const float* gs1;
  const float* gs2;
  const float* postw;
  __nv_bfloat16* inter;
  __nv_bfloat16* zbuf;
  __nv_bfloat16* out;
  int* ctrl;
};

#ifdef MOE_TRACE
__device__ unsigned long long g_trace[132 * 128];
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)
#define TRACEV(slot, v) do { g_trace[blockIdx.x * 128 + (slot)] = (unsigned long long)(v); } while (0)
#else
#define TRACE(slot) do {} while (0)
#define TRACEV(slot, v) do {} while (0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}
// relaxed arrive without a fence: every handoff through these barriers is shared-memory data (or a release of
// shared-memory reads); global-memory handoffs use their own release/acquire or sentinel checks
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}
// arrive from lane 0 only, as a predicated instruction (no divergent branch inside wgmma pipelines)
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
      "r"(lane)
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
// wait until a completion counter (a hint: data is verified separately) reaches target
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
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}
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
// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread, rows 16 * (warp % 4) + ...) x bf16 (B: shared memory)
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
// B tile descriptor: K-major, no swizzle, core matrices of 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups) 256 B
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}

// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias,
// code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// inter / zbuf rows hold 0xFFFF (a bf16 NaN no computation here produces) until written; readers poll.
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

// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2(((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u) | ((q << 1) & 0x80008000u), Sh);
}

// largest o < n with wb[o] <= i
__device__ __forceinline__ int wfind(const int* wb, int n, int i) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (wb[mid] <= i) lo = mid; else hi = mid - 1;
  }
  return lo;
}

// This CTA's work in phase ph: W units i = r G + (r even ? b : G - 1 - b) (snake over CTAs, counted in
// build_order), then a contiguous range of A units sized so that every CTA's cost is about the same. The W cost of
// every CTA comes from a difference array: in each snake row, each W expert's units cover one range of CTAs.
// Run by the reducer warp at kernel start (off the critical path); published through S.rready[ph].
__device__ __noinline__ void cta_range(Sched& S, int ph, int lane) {
  const int G = gridDim.x, b = blockIdx.x;
  const int nW = S.nW[ph], nA = S.nA[ph] - S.dp[ph];
  const int* wb = S.wb[ph];
  for (int i = lane; i <= G; i += 32) S.cdiff[i] = 0;
  __syncwarp();
  int tw = 0;
  for (int o = lane; o < S.nwe; o += 32) {
    const int u0 = wb[o], u1 = wb[o + 1], c = S.wc[o];
    tw += (u1 - u0) * c;
    for (int r = u0 / G; r * G < u1; r++) {
      int lo = max(u0, r * G) - r * G, hi = min(u1, (r + 1) * G) - 1 - r * G;
      if (r & 1) { const int t = G - 1 - hi; hi = G - 1 - lo; lo = t; }
      atomicAdd(&S.cdiff[lo], c);
      atomicAdd(&S.cdiff[hi + 1], -c);
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) tw += __shfl_xor_sync(FULL, tw, d);
  __syncwarp();
  const int tau = (nA * CA + tw + G - 1) / G;
  const int K = (G + 31) / 32;
  int dsum = 0;
  for (int q = 0; q < K; q++) {
    const int bb = lane * K + q;
    if (bb < G) dsum += S.cdiff[bb];
  }
  int incl = dsum;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, incl, d);
    if (lane >= d) incl += t;
  }
  int C = incl - dsum;
  int capsum = 0, pre_b = 0, cap_b = 0;
  for (int q = 0; q < K; q++) {
    const int bb = lane * K + q;
    if (bb >= G) break;
    C += S.cdiff[bb];
    const int cap = max(0, tau - C);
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
  // same float expression in every CTA: neighbours agree on their shared boundary
  const float f = total > 0 ? (float)nA / (float)total : 0.f;
  const int a0 = min(nA, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = min(nA, __float2int_rd((float)(pre + cap) * f + 0.5f));
  if (lane == 0) {
    S.a0[ph] = a0;
    S.a1[ph] = a1;
    st_release_cta(&S.rready[ph], 1);
  }
  __syncwarp();
}

// warp 0: expert order (heaviest first), pair-list offsets, W/A classification and this CTA's schedule
__device__ void build_order(Sched& S, int lane) {
  const int n = S.cnt[lane];
  const int key = (n << 5) | (31 - lane);
  int rank = 0;
#pragma unroll 8
  for (int k = 0; k < 32; k++) rank += __shfl_sync(FULL, key, k) > key;
  const int n_active = __popc(__ballot_sync(FULL, n > 0));
  if (n > 0) S.order[rank] = lane;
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
  S.nche[lane] = 1;
  __syncwarp();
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
    S.nwe = nwe;
    S.w13_ack = 0;
  }
  __syncwarp();
  if (lane < 2) {  // per phase: W rows of this CTA; with no W units the A range is a plain contiguous split
    const int ph = lane, G = gridDim.x, b = blockIdx.x;
    const int nW = S.nW[ph], nAll = S.nA[ph];  // totals (written by lane 31 before the syncwarp)
    const int D = min(nAll / 4, DQ_PER_CTA * G);
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
    int nwb = 0;
    for (int r = 0; r * G < nW; r++)
      if (r * G + ((r & 1) ? G - 1 - b : b) < nW) nwb = r + 1;
    S.nwb[ph] = nwb;
    if (nW == 0) {
      if (S.rr) {  // round robin over the A units (expert-major): each CTA takes a share of every expert in turn
        S.a0[ph] = 0;
        S.a1[ph] = (nA - b + G - 1) / G;
      } else {
        S.a0[ph] = b * nA / G;
        S.a1[ph] = (b + 1) * nA / G;
      }
      S.rready[ph] = 1;
    } else {
      S.rready[ph] = 0;
    }
  }
}

// consumer warps: per-expert pair lists in token order (deterministic, identical in every CTA)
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

__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory");
  return v;
}
// A items of phase ph exist? (waits for the range only when this CTA has no W items left to start with)
__device__ __forceinline__ int n_items(const Sched& S, int ph) {
  while (!ld_acquire_cta_c(&S.rready[ph])) __nanosleep(32);
  return S.nwb[ph] + S.a1[ph] - S.a0[ph];
}

// item k of phase ph of this CTA: its A units first (contiguous range, or round robin without W units), then its
// W units (snake rows). A-first keeps W2 units last (their W13 units finish meanwhile) and gives the token packing
// time to finish before any W13 unit needs it.
__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {
  const int G = gridDim.x, b = blockIdx.x;
  d.stage = 0;
  d.boff = 0;
  const int na = S.a1[ph] - S.a0[ph];  // callers went through n_items (range ready)
  if (k >= na) {
    const int kw = k - na;
    const int i = kw * G + ((kw & 1) ? G - 1 - b : b);
    const int* wb = S.wb[ph];
    const int o = wfind(wb, S.nwe, i);
    const int e = S.order[o], cnt = S.cnt[e], P = S.wp[o];
    const int U = ph == 0 ? NMT1 / WMT : NMT2 / WMT;
    const int r = i - wb[o], ps = r / U, rb = r - ps * U;
    d.kind = 3 + ph;
    d.e = e;
    d.mt = WMT * rb;
    d.col0 = ps * cnt / P;
    d.ncols = (ps + 1) * cnt / P - d.col0;
    d.nv = S.wnv[o];
    d.boff = S.wqoff[o] + ps * d.nv * 8192;
  } else {
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : S.a0[ph] + k;
    const int NMT = ph == 0 ? NMT1 : NMT2;
    const int oa = j / NMT;
    const int e = S.order[S.nwe + oa];
    d.kind = 1 + ph;
    d.e = e;
    d.mt = j - oa * NMT;
    d.col0 = 0;
    d.ncols = S.cnt[e];
    d.nv = 0;
  }
}

// A unit j of phase ph (unit order: experts heaviest first, m-tiles within)
__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
  const int NMT = ph == 0 ? NMT1 : NMT2;
  const int oa = j / NMT;
  const int e = S.order[S.nwe + oa];
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - oa * NMT;
  d.col0 = 0;
  d.ncols = S.cnt[e];
  d.nv = 0;
  d.stage = 0;
  d.boff = 0;
}

__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s) {
  int n = 0;
  auto emit = [&](Desc d, int ph) {
    const bool w = d.kind >= 3;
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
      mbar_wait(empty, ((n / NSLOT) & 1) ^ 1);
      d.stage = st;
      descs[slot] = d;
      mbar_arrive(descb);
      const uint32_t dst = ring_s + slot * STAGE;
      if (!w) {
        mbar_expect_tx(full, STAGE);
        tma_load(dst, base, STAGE, full);
#ifdef MOE_TRACE
        if (n == 0) TRACE(110);
#endif
      } else {
        mbar_expect_tx(full, WMT * kg * GRAN);  // the token tile: the loader warp's own arrival and bytes
#pragma unroll
        for (int i = 0; i < WMT; i++)
          tma_load(dst + i * kg * GRAN, base + ((size_t)i * 32 + st * kg) * GRAN, kg * GRAN, full);
      }
    }
  };
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    for (int k = 0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
    // the phase's dynamic pool: claim DQ_GRAB A units at a time until it is empty
    const int D = S.dp[ph], j0 = S.nA[ph] - D;
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
        emit(d, ph);
      }
    }
  }
  const int slot = n % NSLOT;
  mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
  descs[slot].kind = 0;
  mbar_arrive_release(bars_s + (2 * NSLOT + slot) * 8);
  mbar_arrive_release(bars_s + slot * 8);  // consumers read descriptors after the full barrier
}

// Loader warp (lane 0): the token tile of every W stage, one TMA from the packed tiles (xp: written by every CTA
// at kernel start; ip: written by the W13 epilogues), into the stage's slot after its weights, on the same barrier.
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }

__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {
  bool xready = false;
  int key_prev = -1;
  for (int n = 0;; n++) {
    const int slot = n % NSLOT;
    mbar_wait(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // the producer's descriptor (slot is free)
    const Desc d = descs[slot];
    if (d.kind == 0) {
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      break;
    }
    if (d.kind < 3) {  // A stage: the full barrier still takes this warp's arrival (2 per phase)
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
        key_prev = key;
        const int t = lane >> 2;
        if (t < d.ncols && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
          const int pair = S.pairs[S.off[d.e] + d.col0 + t];
          const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                       : p.inter + (size_t)pair * HD);
#pragma unroll
          for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
        }
      }
      continue;
    }
    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13) or the expert's W13 units complete (W2); acquire, then order for the async proxy
      const bool w13 = d.kind == 3;
      if (!w13 || !xready) {
        const int* ctr = w13 ? p.ctrl + C_XPREP : p.ctrl + C_CNT1 + d.e;
        const int target = w13 ? (int)gridDim.x : NMT1 * S.nche[d.e];
        int ns = 64;
        while (ld_acquire(ctr) < target) {
          __nanosleep(ns);
          ns = min(ns * 2, 512);
        }
        fence_proxy_async_global();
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

// Consumer warps at kernel start: pack the tokens of every W pass into wgmma core-matrix tiles (xp), all CTAs together.
// Item = (token, 64-K chunk): 128 B of x -> 8 rows of 16 B (k-steps 4 jj + s, halves h) of stage tile jj / 2.
__device__ void prepack_x(const Params& p, const Sched& S, int warp, int lane) {
  const int total = S.xpre[S.nwe];
  const int nw = gridDim.x * NCW;
  for (int base = (blockIdx.x * NCW + warp) * 32; base < total; base += nw * 32) {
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

// Helper warp: lane e polls expert e's completion counters (hints) and raises the CTA's ready flags.
__device__ void helper(const Params& p, Sched& S, int lane) {
  const bool active = S.cnt[lane] > 0;
  const int t1 = NMT1 * S.nche[lane], t2 = NMT2 * S.nche[lane];
  bool done1 = !active, done2 = !active;
  for (;;) {
    if (!done1 && ld_relaxed(p.ctrl + C_CNT1 + lane) >= t1) {
      *reinterpret_cast<volatile int*>(&S.ready1[lane]) = 1;
      done1 = true;
    }
    if (!done2 && ld_relaxed(p.ctrl + C_CNT2 + lane) >= t2) {
      *reinterpret_cast<volatile int*>(&S.ready2[lane]) = 1;
      done2 = true;
    }
    if (__all_sync(FULL, done1 && done2)) break;
    __nanosleep(200);
  }
}

__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2]) {
  const int g = lane >> 2, c = lane & 3;
  const bool valid = g < d.ncols;
  const int pair = valid ? (int)S.pairs[S.off[d.e] + d.col0 + g] : 0;
  const int kbase = warp * 512 + 16 * c;
  if (d.kind == 1) {
    const __nv_bfloat16* src = p.x + (size_t)(pair >> 3) * HD + kbase;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      bq[j][0] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
      bq[j][1] = valid ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    }
  } else {
    const __nv_bfloat16* src = p.inter + (size_t)pair * HD + kbase;
    while (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) __nanosleep(64);
    int ns = 64;
    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
          bq[j][0] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldca(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        } else {
          bq[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        stale |= has_sent4(bq[j][0]) | has_sent4(bq[j][1]);
      }
      if (!__any_sync(FULL, stale)) break;
      __nanosleep(ns);
      ns = min(ns * 2, 512);
    }
  }
}

// Warm L1 with this warp's B rows of an upcoming A unit (W2 rows only once the expert's W13 count is complete).
__device__ __forceinline__ void prefetch_b(const Params& p, Sched& S, const Desc& d, int warp, int lane) {
  const int g = lane >> 2, c = lane & 3;
  if (g >= d.ncols) return;
  const int pair = (int)S.pairs[S.off[d.e] + d.col0 + g];
  const __nv_bfloat16* src;
  if (d.kind == 1) {
    src = p.x + (size_t)(pair >> 3) * HD;
  } else {
    if (!*reinterpret_cast<volatile int*>(&S.ready1[d.e])) return;
    src = p.inter + (size_t)pair * HD;
  }
  src += warp * 512 + c * 128;
  prefetch_l1(src);
  prefetch_l1(src + 64);
}

// A unit: this warp's K slice (granules 4 warp .. 4 warp + 3) of one m-tile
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

__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int ca = 2 * c, cb = ca + 1;
  const int pa = ca < d.ncols ? (int)S.pairs[base + ca] : -1;
  const int pb = cb < d.ncols ? (int)S.pairs[base + cb] : -1;
  if (d.kind == 1) {
    const float gsc = S.gs1[d.e];
    const int f = 8 * d.mt + g;
    const float ga = v[0] * gsc, gb = v[1] * gsc, ua = v[2] * gsc, ub = v[3] * gsc;
    if (pa >= 0) p.inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
    if (pb >= 0) p.inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);
  } else {
    const float gsc = S.gs2[d.e];
    const int f0 = 16 * d.mt + g, f1 = f0 + 8;
    const float w0 = S.postw[f0] * gsc, w1 = S.postw[f1] * gsc;
    if (pa >= 0) {
      p.zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
      p.zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    }
    if (pb >= 0) {
      p.zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
      p.zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
    }
  }
  __syncwarp();
  if (lane == 0) atomicAdd(p.ctrl + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);
}

// W unit epilogue: this warp's m-tile (mt + 4 wg + wi) for every token of the pass
template <int NV>
__device__ __forceinline__ void epilogue_w(const Params& p, const Sched& S, const Desc& d, const float* acc, int warp,
                                           int lane) {
  const int g = lane >> 2, c = lane & 3;
  const int base = S.off[d.e] + d.col0;
  const int mt = d.mt + warp;  // warp = 4 wg + wi
  if (d.kind == 3) {
    // inter feature f = 8 mt + g of token col -> its place in the packed W2 token tile of stage f / 128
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
        if (col < d.ncols) {
          const float ga = acc[4 * j + h] * gsc, ua = acc[4 * j + 2 + h] * gsc;
          *reinterpret_cast<__nv_bfloat16*>(tile + (ks * (NV / 8) + (col >> 3)) * 256 + (col & 7) * 16) =
              __float2bfloat16(ga / (1.f + __expf(-ga)) * ua);
        }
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
        if (col < d.ncols) {
          const size_t row = (size_t)S.pairs[base + col] * HD;
          p.zbuf[row + f] = to_bf16(acc[4 * j + h] * w0);
          p.zbuf[row + f + 8] = to_bf16(acc[4 * j + 2 + h] * w1);
        }
      }
    }
  }
}

// W unit: 8 m-tiles (warp w: m-tile mt + w = rows 16 (w % 4) of warpgroup w / 4's 64), full K in 32 stages of 128,
// every token of the pass at once with wgmma (decoded weights from registers, the token tile from shared memory).
template <int NV>
__device__ __forceinline__ void run_w(const Params& p, const Sched& S, const Desc& d, const unsigned char* ring,
                                      uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane) {
  float acc[NV / 2];
#pragma unroll
  for (int i = 0; i < NV / 2; i++) acc[i] = 0.f;
  constexpr int KG = wkg(NV), NST = wstages(NV);
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;
    const uint32_t parity = (n / NSLOT) & 1;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(70 + 2 * st);  // stage: start waiting
#endif
    mbar_wait(bars_s + slot * 8, parity);  // weights (producer) and token tile (loader)
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && n == 0) TRACE(2);
    if (warp == 0 && lane == 0 && st < 24 && !S.wtr) TRACE(71 + 2 * st);  // stage: data ready
#endif
    const uint64_t d0 = bdesc(ring_s + slot * STAGE + wst(NV));
#pragma unroll
    for (int G = 0; G < KG; G++) {
      const unsigned char* ga = ring + slot * STAGE + (warp * KG + G) * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      uint4 qa[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sg = scale2(sa, 2 * jj), Sh = scale2(sa, 2 * jj + 1);
        uint32_t A[4][4];
#pragma unroll
        for (int s = 0; s < 4; s++) dequant(sel4(qa[jj], s), Sg, Sh, A[s][0], A[s][1], A[s][2], A[s][3]);
        wg_fence();
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const uint64_t desc = d0 + (uint64_t)((((4 * (2 * G + jj) + s) * (NV / 8) * 256) >> 4));
          wgmma<NV>(acc, A[s][0], A[s][1], A[s][2], A[s][3], desc);
        }
        wg_commit();
        wg_wait<1>();
      }
    }
#ifdef MOE_W_DEFER
    // release the previous stage's slot once its wgmmas are done (keeps the pipe full, holds 2 slots)
    if (st > 0) mbar_arrive_lane0(bars_s + (NSLOT + (n - 1) % NSLOT) * 8, lane);
#else
    // drain this stage's wgmmas and release its slot now: the producer gets 3 slots of lookahead
    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
#endif
  }
  wg_wait<0>();
#ifdef MOE_TRACE
  if (warp == 0 && lane == 0 && !S.wtr) { TRACE(118); const_cast<Sched&>(S).wtr = 1; }
#endif
#ifdef MOE_W_DEFER
  mbar_arrive_lane0(bars_s + (NSLOT + (n0 + NST - 1) % NSLOT) * 8, lane);
#endif
#ifdef DBG_NOEPI
  if (acc[0] == 1.2345f) p.out[lane] = __float2bfloat16(acc[1]);
#else
  epilogue_w<NV>(p, S, d, acc, warp, lane);
#endif
}

// post an item to the reducer: partial sums (A unit) or a W completion marker
__device__ __forceinline__ void post(Sched& S, float4* part, uint32_t bars_s, int na, const Desc& d, const float* acc,
                                     int warp, int lane) {
  const int b = na % NPART;
  const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
  if (acc != nullptr) part[(b * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  mbar_arrive_lane0(pfull, lane);  // the warp's shared stores above are performed in order before it
}

__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t ring_s,
                         float4* part, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, nw13 = 0;
#ifdef MOE_TRACE
  int item = 0;
  bool seen1 = false, seenw = false;
#endif
  for (;;) {
    int slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
    Desc d = descs[slot];
    if (d.kind == 0) break;
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
    if (d.kind <= 2) {
      // a run of A units: the B fragments (this warp's 512-K slice of up to 8 tokens) stay in registers
      uint4 bq[8][2];
      int key_prev = -1;
      for (;;) {
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
        if (key != key_prev) {
          load_b(p, S, d, warp, lane, bq);
          key_prev = key;
        }
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        post(S, part, bars_s, na++, d, acc, warp, lane);
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
        item++;
#endif
        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        d = descs[slot];
#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && !seen1 && (d.kind == 2 || d.kind == 4)) { TRACE(3); seen1 = true; }
#endif
        if (d.kind == 0 || d.kind > 2) break;
      }
      if (d.kind == 0) break;
    }
    // a W unit (32 stages)
#ifdef MOE_TRACE
    const bool trw = !seenw;

#endif
#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
    }
#endif
    n += wstages(d.nv);
#ifdef MOE_TRACE
    if (trw && warp == 0 && lane == 0) TRACEV(117, d.nv);
    seenw = true;
#endif
    if (d.kind == 3) {
      // the inter rows of this unit are published by the reducer (named barrier 2, then a GPU fence)
      while (*reinterpret_cast<volatile int*>(&S.w13_ack) < nw13) __nanosleep(32);
      nw13++;
      asm volatile("bar.arrive 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    post(S, part, bars_s, na++, d, nullptr, warp, lane);
#ifdef MOE_TRACE
    if (warp == 0 && lane == 0 && item < 100) TRACE(10 + item);
    item++;
#endif
  }
  // stop marker for the reducer
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}

// Reducer warp: for every A unit, in order, sum the consumer warps' partials and run the epilogue (global stores
// stay off the consumer warps); for every W unit, count it (W13: after the consumers' stores are made visible).
__device__ void reducer(const Params& p, Sched& S, float4* part, uint32_t bars_s, int lane) {
  for (int ph = 0; ph < 2; ph++)
    if (S.nW[ph] > 0) cta_range(S, ph, lane);
  for (int n = 0;; n++) {
    const int b = n % NPART;
    const uint32_t pfull = bars_s + (4 * NSLOT + b) * 8, pempty = bars_s + (4 * NSLOT + NPART + b) * 8;
    mbar_wait(pfull, (n / NPART) & 1);
    const Desc d = S.pdesc[b];
    if (d.kind == 0) break;
    if (d.kind <= 2) {
      float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int w = 0; w < NCW; w++) {
        const float4 t = part[(b * NCW + w) * 32 + lane];
        v[0] += t.x; v[1] += t.y; v[2] += t.z; v[3] += t.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
      epilogue(p, S, d, lane, v);
    } else {
      if (d.kind == 3) {
        asm volatile("bar.sync 2, %0;" ::"n"((NCW + 1) * 32) : "memory");
        if (lane == 0) {
          __threadfence();
          atomicAdd(p.ctrl + C_CNT1 + d.e, WMT);
          *reinterpret_cast<volatile int*>(&S.w13_ack) = S.w13_ack + 1;
        }
      } else if (lane == 0) {
        atomicAdd(p.ctrl + C_CNT2 + d.e, WMT);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(pempty);
    }
  }
}

// out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes
// features [512 w, 512 w + 512), 16 per lane. Compact on purpose: this code first runs at the very end of the
// kernel, from a cold L2 (the judge flushes it), so every instruction line costs a DRAM fetch: rolled slot loops,
// z staged in the (now idle) weight ring, per-token routing weights preloaded at kernel start.
__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;  // features per warp
  const int f = warp * FPW + lane * 16;
  uint4* stage = reinterpret_cast<uint4*>(ring) + (size_t)warp * TOPK * 64;  // [slot][32 lanes][2]
  // the ring is shared: no warp stages z into it before every consumer warp of the CTA is done with its last unit
  if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int it = 0;
  for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {
    const int e = lane < TOPK ? (int)S.eid[t * TOPK + lane] : NEXP;
    const bool act = e < NEXP;
    if (act) while (!*reinterpret_cast<volatile int*>(&S.ready2[e])) __nanosleep(32);
    __syncwarp();
    if (it == 0 && warp == 0 && lane == 0) TRACE(126);
    const unsigned okm = __ballot_sync(FULL, act);
    float* cred = S.cred[it & 1][warp];
#pragma unroll 1
    for (int j = 0; j < TOPK; j++) {
      if (!(okm >> j & 1)) continue;
      const uint4* zp = reinterpret_cast<const uint4*>(p.zbuf + (size_t)(t * TOPK + j) * HD + f);
      uint4 z0, z1;
      for (int ns = 32;; ns = min(ns * 2, 256)) {
        z0 = __ldcg(zp);
        z1 = __ldcg(zp + 1);
        if (!__any_sync(FULL, has_sent4(z0) | has_sent4(z1))) break;
        __nanosleep(ns);
      }
      stage[(j * 32 + lane) * 2] = z0;
      stage[(j * 32 + lane) * 2 + 1] = z1;
      float s = 0.f;
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
#pragma unroll
      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
      zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
      for (int q = 0; q < 4; q++) { const float2 a = __bfloat1622float2(zz[q]); s += a.x * a.x + a.y * a.y; }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(FULL, s, o);
      if (lane == 0) cred[j] = s;
    }
    if (it == 0 && warp == 0 && lane == 0) TRACE(127);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (act) {
      float tot = 0.f;
#pragma unroll
      for (int ww = 0; ww < NCW; ww++) tot += S.cred[it & 1][ww][lane];
      coef = (it < 8 ? S.ctopw[it * TOPK + lane] : __ldg(p.topw + t * TOPK + lane)) * rsqrtf(tot * (1.f / HD) + 1e-8f);
    }
    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++) o[q] = 0.f;
    const uint4 sv = make_uint4(SENT2, SENT2, SENT2, SENT2);
#pragma unroll 1
    for (int j = 0; j < TOPK; j++) {
      const float cf = __shfl_sync(FULL, coef, j);
      if (!(okm >> j & 1)) continue;
      const uint4 z[2] = {stage[(j * 32 + lane) * 2], stage[(j * 32 + lane) * 2 + 1]};
      const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const float2 a = __bfloat1622float2(zz[q]);
        o[2 * q] += cf * a.x;
        o[2 * q + 1] += cf * a.y;
      }
      // every W2 unit of this pair is done (its z is complete): clear z and inter for the next call
      uint4* zp = reinterpret_cast<uint4*>(p.zbuf + (size_t)(t * TOPK + j) * HD + f);
      uint4* ip = reinterpret_cast<uint4*>(p.inter + (size_t)(t * TOPK + j) * HD + f);
      zp[0] = sv; zp[1] = sv; ip[0] = sv; ip[1] = sv;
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

__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p) {
  extern __shared__ __align__(128) unsigned char smem[];
  unsigned char* ring = smem + RING_OFF;
  float4* part = reinterpret_cast<float4*>(smem + PART_OFF);
  Desc* descs = reinterpret_cast<Desc*>(smem + DESC_OFF);
  Sched& S = *reinterpret_cast<Sched*>(smem + SCHED_OFF);
  const uint32_t ring_s = smem_u32(ring), bars_s = smem_u32(smem + BAR_OFF);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }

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
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (tid < NEXP) S.cnt[tid] = 0;
  if (tid == 0) { S.rr = p.rr; S.wtr = 0; }
  __syncthreads();
  // PDL: everything below reads the previous kernel's outputs (pn, ids, wts)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lstart = __ldg(p.ls_ptr);
  const int npairs = p.M * TOPK;
  // routing ids -> shared memory once (all loads in flight together), then counts with one shared atomic per
  // distinct expert per 32 ids (hot experts would serialize otherwise)
#pragma unroll 4
  for (int i = tid; i < npairs; i += NTHREADS) {
    const int le = __ldg(p.ids + i) - lstart;
    S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
  }
  __syncthreads();
  for (int b = warp * 32; b < npairs; b += NTHREADS) {
    const int i = b + lane;
    const int e = i < npairs ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (warp == 0) build_order(S, lane);
  __syncthreads();
  if (tid == 0) {
    TRACE(1);
  }
  if (warp >= NCW) {
    // the support warpgroup (producer, reducer, loader, helper) hands registers to the consumer warpgroups
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s);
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
    build_pairs(S, p, warp, lane);
    for (int i = threadIdx.x; i < 8 * TOPK; i += NCW * 32) {  // preload: the combine runs from a cold L2
      const int t = blockIdx.x + (i / TOPK) * gridDim.x;
      if (t < p.M) S.ctopw[i] = __ldg(p.topw + t * TOPK + i % TOPK);
    }
    if (S.nwe > 0) {
      prepack_x(p, S, warp, lane);
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
      if (warp == 0 && lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_XPREP) : "memory");
    }
    // epilogue constants (consumer warps only; bar.sync 1 in build_pairs / the consumer loop order them)
    if (tid < NEXP) { S.gs1[tid] = p.gs1[tid]; S.gs2[tid] = p.gs2[tid]; }
    for (int i = tid; i < HD / 4; i += NCW * 32)
      reinterpret_cast<float4*>(S.postw)[i] = __ldg(reinterpret_cast<const float4*>(p.postw) + i);
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    if (warp == 0 && lane == 0) TRACE(5);
#ifndef DBG_NOCOMBINE
    combine(p, S, ring, warp, lane);
#endif
    if (warp == 0 && lane == 0) TRACE(6);
  }
  __syncthreads();
  if (tid == 0) {
    TRACE(7);
    TRACEV(125, clock64());
    TRACEV(120, n_items(S, 0));
    TRACEV(121, n_items(S, 1));
    TRACEV(122, S.nwb[0]);
    TRACEV(123, S.nwb[1]);
    __threadfence();
    if (atomicAdd(p.ctrl + C_EXIT, 1) == (int)gridDim.x - 1) {
      // every CTA is past its last use of the counters: clear them for the next call
      for (int e = 0; e < NEXP; e++) { p.ctrl[C_CNT1 + e] = 0; p.ctrl[C_CNT2 + e] = 0; }
      p.ctrl[C_XPREP] = 0;
      p.ctrl[C_DQ] = 0;
      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_EXIT] = 0;
    }
  }
}

}  // namespace

void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr) {
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.xp = xp.data_ptr<uint8_t>();
  p.ip = ip.data_ptr<uint8_t>();
  p.ids = ids.data_ptr<int>();
  p.topw = topw.data_ptr<float>();
  p.M = x.size(0);
  p.local_start = 0;
  p.ls_ptr = ls.data_ptr<int>();
  p.rr = (int)rr;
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
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  static int nopdl = -1;
  if (nopdl < 0) { const char* v = getenv("MUSE_NOPDL"); nopdl = (v && v[0] == '1') ? 1 : 0; }
  cfg.attrs = attr; cfg.numAttrs = nopdl ? 0 : 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, moe_kernel, p);
  TORCH_CHECK(e == cudaSuccess, "moe launch: ", cudaGetErrorString(e));
}
"""
MOE_CPP = """
void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr);
"""
_moe = None


def _moe_mod():
    global _moe
    if _moe is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe = load_inline("muse_layer_v31_moe", cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)
    return _moe


SIB_MAX_M = 256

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
            | _sib_place(codes[rh, k0], 3, 4, 5, 12) | _sib_place(codes[rh, k0 + 1], 19, 20, 21, 28)
            | _sib_place(codes[rg, k0 + 2], 0, 1, 2, 9) | _sib_place(codes[rg, k0 + 3], 16, 17, 18, 25)
            | _sib_place(codes[rh, k0 + 2], 13, 10, 11, 14) | _sib_place(codes[rh, k0 + 3], 29, 26, 27, 30))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # [n_mt, 8p, 8j, 32, 4]
    code_bytes = word.contiguous().view(torch.uint8).view(n_mt, 32, 1024)    # j = 2 G' + jj: granule 4p + G'
    # scales: [n_mt, 8p, 32 lanes, 8j, 2 (rows g, g+8)] of block 32p + 4j + c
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


# --- SGLang's Marlin W4A16 experts (as baseline.py runs them); replaced in later versions ---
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


# ------------------------------- weight packing (torch) -------------------------------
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
    # m can round to 8 only if f is not exactly representable (never for e4m3 inputs)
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
    # rows [E, NS, 16, K] -> [E, NS, quad(64), j(4), 16 rows, 16 k]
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
    # scales: [E, NS, 16 rows, 256 blocks] -> per quad [r(8)][j(4)][half(2)]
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


# 12-bit lossless weight tiles for wgemmc. Tile = 128 rows x 64 k (wgemm unit order). Warp w (8) owns rows 16 w ..;
# lane (g = lane >> 2, t = lane & 3) holds per k-step s the wgmma A fragment: reg j, half h -> row 16 w + g + 8 (j & 1),
# k = 16 s + 2 t + 8 (j >> 1) + h. Per value: low byte verbatim + 4-bit code (sign << 3 | exp[7:1] - base), per-tile
# base. Layout [warp 8][chunk 3][lane 32][16 B] (chunks: low bytes of k-steps 0-1, 2-3, code words of k-steps 0-3;
# code byte b = code(j = b >> 1, h = b & 1) | code(j = 2 + (b >> 1), h = b & 1) << 4), then a 128 B header (base),
# padded to 13312 B. Escapes (exp[7:1] outside [base, base + 7]): code 0 + low byte 0, i.e. the stand-in
# v = 2^(2 base - 127); the kernel adds (w - v) x from the escape list (row, k, w, v as fp32 bits), grouped by tile.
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
    # escapes, grouped by tile (wgemm unit order)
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
    # check: decoded stand-ins + corrections reproduce W exactly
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


def prepare(weights):
    ext = _load()
    _attn_mod()
    dev = weights["qkv_gate"].device
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    st = {
        "qkv_p": _pack(weights["qkv_gate"].contiguous()),
        "o_p": _pack(weights["o"].contiguous()),
        "pr_p": _pack(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "pr": torch.cat([weights["pooler"], hi, lo], 0).contiguous(),
        "qkv_t": _pack_tiles(weights["qkv_gate"].contiguous()),
        "o_t": _pack_tiles(weights["o"].contiguous()),
        "pr_t": _pack_tiles(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "unpooler_t": _pack_tiles(weights["unpooler"].contiguous()),
        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
        "o_c": _ct_compress(weights["o"].contiguous()),
        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "unpooler_c": _ct_compress(weights["unpooler"].contiguous()),
        "unpooler_p": _pack(weights["unpooler"].contiguous()),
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
    _moe_mod()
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
    # 0xFFFF everywhere: rows not yet written in a call (the moe kernel restores this after each call)
    st["minter"] = torch.full((SIB_MAX_M * 8, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    st["mzbuf"] = torch.full((SIB_MAX_M * 8, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    st["mctrl"] = torch.zeros((128,), dtype=torch.int32, device=dev)
    st["mxp"] = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    st["mip"] = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    st["mgrid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    # qkv split-K accumulator + attention counters: zero at rest; the last boundary kernel of a call re-zeroes it
    st["ws0"] = torch.zeros(GEMV_MAX_T * QKV_N + 65536, device=dev, dtype=torch.float32)
    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)
    st["gs13"] = (weights["w13_gs"].float() * 128.0).contiguous()
    st["gs2"] = (weights["w2_gs"].float() * 128.0).contiguous()
    st["post_w32"] = (1.0 + weights["post_expert_norm"].float()).contiguous()
    # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight, in BF16.
    st["post_w"] = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous()
    torch.cuda.synchronize()
    return st


def _unpermute_quads(xp, out):
    """quad-permuted [T, 4096] -> standard order (Marlin path)."""
    T = xp.shape[0]
    v = xp.view(T, 64, 4, 4, 4)  # [quad][qq][j][ii]
    out.copy_(v.permute(0, 1, 3, 2, 4).reshape(T, 4096))


_NOZERO = [None]
_RTAB = [0]
_MOE3 = int(os.environ.get("MUSE_MOE3", "8"))
_MOE4 = int(os.environ.get("MUSE_MOE4", "48"))
_MOE5 = int(os.environ.get("MUSE_MOE5", "33"))
_OLDMOE32 = int(os.environ.get("MUSE_OLDMOE32", "0"))
_MOEL = int(os.environ.get("MUSE_MOEL", "1"))
_PREW = int(os.environ.get("MUSE_PREW", "2"))


def kernel_fn(data, st):
    ext = _load()
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dev = data["stream"].device
    if _NOZERO[0] is None:
        _NOZERO[0] = torch.empty(0, device=dev, dtype=torch.float32)
        _RTAB[0] = int(ext.rtab_ints())
    nf = 1024 if T <= 8 else HIDDEN
    window = cfg["window"]
    ps = cfg["page_size"]
    max_pages = data["page_table"].shape[1]
    occ8 = 0
    if L == 8 and window:
        Ka, Ca, occ8 = _attn_split8h(B, 2, window + L - 1)
    else:
        Ka, Ca = _attn_split(B, L, window, ps, max_pages, 1)
    nctr = B * 2 * Ca                         # attention counters (per request, kv head, cluster CTA)
    if T <= GEMV_MAX_T:
        # small memset: the qkv accumulator and the attention counters; the qkv GEMV zeroes the rest
        nz = T * QKV_N + nctr
        nz += (-nz) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        qkv = ws0[:T * QKV_N].view(T, QKV_N)
        counter = ws0[T * QKV_N:].view(torch.int32)
        sizes = [T * HIDDEN, T * D_EXPERT, T * N_EXPERTS, T * nf, T * 4 + 4, T * 4 + 4, 4]
        pad = (-sum(sizes)) % 4
        ws = torch.empty(sum(sizes) + pad, device=dev, dtype=torch.float32)
        a, p, logits, f, mom1, mom2, mbar = torch.split(ws[:sum(sizes)], sizes)
        a, p, logits, f = (t.view(T, -1) for t in (a, p, logits, f))
        ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv, qkv, QKV_N, QKV_N, 1, ws, 8)
        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        ext.cvt_bf16(qkv, qkv_bf)
    else:
        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)
        mom1 = mom2 = mbar = None
        qkv_bf = torch.mm(data["attn_input"], st["qkv"].t())
    gpart = torch.empty(max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dtype=torch.float32, device=dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    chunk = -(-max_pages * ps // (Ka * Ca)) if not window else 0
    _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter, og, B, L, 16, 2,
                         ps.bit_length() - 1, window, 1 if cfg["rope_theta"] else 0, Ka, Ca, chunk,
                         (1 if (window and B <= 2) else 0) | (2 if occ8 == 1 else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])
    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 8)
    else:
        a = torch.mm(og, st["o"].t(), out_dtype=torch.float32)

    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 8:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])
    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)
    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)
    else:
        pr = torch.mm(h, st["pr"].t(), out_dtype=torch.float32)          # [T, 4096 + 256 hi + 256 lo]
    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    pn = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    assert T <= SIB_MAX_M
    if T <= GEMV_MAX_T:
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T)
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T)
    _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                           st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 0)
    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["unpooler_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)
    else:
        f = torch.mm(moe, st["unpooler"].t(), out_dtype=torch.float32)
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 8:
        ext.boundary_mc(f, st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, mom2, 1e-8, 1e-5, 1, ws0)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)
    return hid, s2, ids
