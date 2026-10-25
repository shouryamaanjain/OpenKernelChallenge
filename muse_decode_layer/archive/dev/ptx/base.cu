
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
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    const float* ar = a + (size_t)t * 8192 + i0;
    const float* sr = s + (size_t)t * 8192 + i0;
    float av[8], sv[8];
    *(float4*)&av[0] = *(const float4*)ar; *(float4*)&av[4] = *(const float4*)(ar + 4);
    *(float4*)&sv[0] = *(const float4*)sr; *(float4*)&sv[4] = *(const float4*)(sr + 4);
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += av[k] * av[k];
    float ra = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
    float ss2 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        sv[k] = alpha[i0 + k] * sv[k] + beta[i0 + k] * (av[k] * ra);
        ss2 += sv[k] * sv[k];
    }
    float rs = rsqrtf(block_sum(ss2, sh) * (1.f / 8192.f) + 1e-5f);
    float* so = s_out + (size_t)t * 8192 + i0;
    *(float4*)so = *(float4*)&sv[0]; *(float4*)(so + 4) = *(float4*)&sv[4];
    __align__(16) __nv_bfloat162 hv[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[2 * k] * rs * gain[i0 + 2 * k], sv[2 * k + 1] * rs * gain[i0 + 2 * k + 1]);
    *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
}

// FFN boundary: f' = f*(1+w_pf) (zeros past nf); stream2 = a2*s1 + b2*rms(f', 1e-8);
// hidden = rms(stream2)*(1+w_next) -> bf16.
__global__ void boundary2_kernel(const float* __restrict__ f, int nf, const float* __restrict__ s,
                                 const float* __restrict__ alpha, const float* __restrict__ beta,
                                 const float* __restrict__ gain_f, const float* __restrict__ gain_n,
                                 float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int t = blockIdx.x;
    const int i0 = threadIdx.x * 8;
    float fv[8], sv[8];
    if (i0 < nf) {
        const float* fr = f + (size_t)t * nf + i0;
        *(float4*)&fv[0] = *(const float4*)fr; *(float4*)&fv[4] = *(const float4*)(fr + 4);
        #pragma unroll
        for (int k = 0; k < 8; k++) fv[k] *= gain_f[i0 + k];
    } else {
        #pragma unroll
        for (int k = 0; k < 8; k++) fv[k] = 0.f;
    }
    const float* sr = s + (size_t)t * 8192 + i0;
    *(float4*)&sv[0] = *(const float4*)sr; *(float4*)&sv[4] = *(const float4*)(sr + 4);
    float ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) ss += fv[k] * fv[k];
    float rf = rsqrtf(block_sum(ss, sh) * (1.f / 8192.f) + 1e-8f);
    float ss2 = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        sv[k] = alpha[i0 + k] * sv[k] + beta[i0 + k] * (fv[k] * rf);
        ss2 += sv[k] * sv[k];
    }
    float rs = rsqrtf(block_sum(ss2, sh) * (1.f / 8192.f) + 1e-5f);
    float* so = s_out + (size_t)t * 8192 + i0;
    *(float4*)so = *(float4*)&sv[0]; *(float4*)(so + 4) = *(float4*)&sv[4];
    __align__(16) __nv_bfloat162 hv[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) hv[k] = __floats2bfloat162_rn(sv[2 * k] * rs * gain_n[i0 + 2 * k], sv[2 * k + 1] * rs * gain_n[i0 + 2 * k + 1]);
    *(uint4*)(h_out + (size_t)t * 8192 + i0) = *(uint4*)hv;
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
        float* __restrict__ mom, unsigned int* __restrict__ counter, int T, float eps_b, float eps_s) {
    PDL_WAIT(); PDL_TRIGGER();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = blockIdx.x * BND_ELEMS + lane * 4;   // this lane's 4 elements
    const float4 al = *(const float4*)(alpha + e), be = *(const float4*)(beta + e);
    float4 gbv = make_float4(1.f, 1.f, 1.f, 1.f);
    if (gb) gbv = *(const float4*)(gb + e);
    const bool hasb = e < nb;
    auto loadb = [&](int t) {
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (hasb) { v = *(const float4*)(b + (size_t)t * nb + e); v.x *= gbv.x; v.y *= gbv.y; v.z *= gbv.z; v.w *= gbv.w; }
        return v;
    };
    // phase 1: warp per token, partial moments over this CTA's 128 elements
    for (int t = warp; t < T; t += 8) {
        float4 bv = loadb(t);
        float4 sv = *(const float4*)(s + (size_t)t * 8192 + e);
        float as[4] = {al.x * sv.x, al.y * sv.y, al.z * sv.z, al.w * sv.w};
        float bb[4] = {be.x * bv.x, be.y * bv.y, be.z * bv.z, be.w * bv.w};
        float bq[4] = {bv.x, bv.y, bv.z, bv.w};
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
    const float4 gn = *(const float4*)(gnext + e);
    for (int t = warp; t < T; t += 8) {
        float m0 = __ldcg(&mom[t * 4 + 0]), m1 = __ldcg(&mom[t * 4 + 1]), m2 = __ldcg(&mom[t * 4 + 2]), m3 = __ldcg(&mom[t * 4 + 3]);
        float rb = rsqrtf(m0 * (1.f / 8192.f) + eps_b);
        float rs = rsqrtf((m1 + 2.f * rb * m2 + rb * rb * m3) * (1.f / 8192.f) + eps_s);
        float4 bv = loadb(t);
        float4 sv = *(const float4*)(s + (size_t)t * 8192 + e);
        float4 o;
        o.x = al.x * sv.x + be.x * bv.x * rb; o.y = al.y * sv.y + be.y * bv.y * rb;
        o.z = al.z * sv.z + be.z * bv.z * rb; o.w = al.w * sv.w + be.w * bv.w * rb;
        *(float4*)(s_out + (size_t)t * 8192 + e) = o;
        __align__(8) __nv_bfloat162 hv[2];
        hv[0] = __floats2bfloat162_rn(o.x * rs * gn.x, o.y * rs * gn.y);
        hv[1] = __floats2bfloat162_rn(o.z * rs * gn.z, o.w * rs * gn.w);
        *(uint2*)(h_out + (size_t)t * 8192 + e) = *(uint2*)hv;
    }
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
        o[i] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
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
                inter[(size_t)(st + j) * 4096 + p] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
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
        const float* __restrict__ p, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn, int* __restrict__ tabg) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    __shared__ int sids[MAXR];
    __shared__ int wcnt[8][NEXP];
    __shared__ RTab R;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        cta_route(logits, bias, T, local_start_p[0], R, sids, wcnt, ids, wts);
        for (int i = tid; i < RTAB_INTS; i += blockDim.x) tabg[i] = ((const int*)&R)[i];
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
void prenorm_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls,
                   torch::Tensor p, torch::Tensor gain, torch::Tensor pn, torch::Tensor tab) {
    int T = logits.size(0);
    launch_pdl(prenorm_route_kernel, dim3(1 + T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), logits.data_ptr<float>(),
        bias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>(), ls.data_ptr<int>(), T, p.data_ptr<float>(),
        gain.data_ptr<float>(), (__nv_bfloat16*)pn.data_ptr(), tab.data_ptr<int>());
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
DEV void m5_run(const RTab& R, int e, int sl0, int nu, unsigned char* myring, uint64_t* mybar, float* red,
                const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ xin, float g,
                __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp, const float* __restrict__ post_w,
                int warp, int lane) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    constexpr bool REG = NT <= 2;
    constexpr int RF = REG ? 8 : 16;                 // floats per lane per partial buffer
    const int tid = threadIdx.x;
    const int r = lane >> 2, q = lane & 3;
    const int ne = R.count[e], st = R.start[e];
    const __nv_bfloat16* brow[4];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        const int j = t * 8 + r;
        brow[t] = nullptr;
        if (t < NT && j < ne) brow[t] = xin + (size_t)(UP ? (R.rt[st + j] >> 3) : (st + j)) * 4096 + q * 16;
    }
    uint4 bq[2][4][2];
    if (REG) {
        #pragma unroll
        for (int t = 0; t < 2; t++)
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                if (t < NT && brow[t]) { bq[t][k][0] = ldg_nc_v4(brow[t] + (warp * 4 + k) * 64); bq[t][k][1] = ldg_nc_v4(brow[t] + (warp * 4 + k) * 64 + 8); }
                else { bq[t][k][0] = make_uint4(0, 0, 0, 0); bq[t][k][1] = make_uint4(0, 0, 0, 0); }
            }
    }
    for (int k = 0; k < nu; k++) {
        const int slot = k % S;
        mbar_wait(smem_u32(&mybar[slot]), (k / S) & 1);
        float acc[4][4];
        #pragma unroll
        for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
        if (REG) m5_quads_reg<UP, NT>(bq, myring + slot * SLOT, acc, lane);
        else run_quads<UP, NT>(brow, myring + slot * SLOT, M_QS, warp * 4, acc, lane);
        __syncwarp();
        if (lane == 0 && k + S < nu) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            const uint32_t bar = smem_u32(&mybar[slot]);
            mbar_expect_tx(bar, SLOT);
            bulk_g2s(smem_u32(myring + slot * SLOT), wp + (((size_t)e * NS + sl0 + k + S) * 64 + warp * 4) * QB, SLOT, bar);
        }
        // partials -> red[buf][warp][lane][RF]
        float* rb = red + (size_t)(REG ? (k & 1) : 0) * 16 * 32 * RF;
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
                    inter[(size_t)(st + j) * 4096 + p] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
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
        if (!REG) bar_sync_n(1, 512);     // single buffer: protect it before the next unit's writes
    }
}

template <bool UP, int S>
__global__ void __launch_bounds__(512, 1)
moe5_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
            const int* __restrict__ tabg, __nv_bfloat16* __restrict__ inter, float* __restrict__ z, float* __restrict__ ssp,
            const float* __restrict__ post_w, const float* __restrict__ logits, const float* __restrict__ rbias,
            const int* __restrict__ local_start_p, int T) {
    constexpr int NS = UP ? 512 : 256;
    constexpr int SLOT = M_QS * QB;
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* myring = smem + (size_t)warp * S * SLOT;
    uint64_t* mybar = (uint64_t*)(smem + 16 * S * SLOT) + warp * S;
    RTab& R = *(RTab*)(smem + 16 * S * SLOT + 16 * S * 8);
    float* red = (float*)(smem + 16 * S * SLOT + 16 * S * 8 + ((sizeof(RTab) + 15) & ~15));
    __shared__ int asg[3];   // expert id, first slab, slab count
    if (UP && logits) {
        __shared__ int sids[MAXR];
        __shared__ int wcnt[8][NEXP];
        cta_route(logits, rbias, T, __ldcg(local_start_p), R, sids, wcnt, nullptr, nullptr);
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
        if (lane < A) { const int ne = R.count[R.active[lane]]; wgt = 16 + ((ne + 7) >> 3); }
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
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nu; i++) {
            const uint32_t bar = smem_u32(&mybar[i]);
            mbar_expect_tx(bar, SLOT);
            bulk_g2s(smem_u32(myring + i * SLOT), wp + (((size_t)e * NS + sl0 + i) * 64 + warp * 4) * QB, SLOT, bar);
        }
    }
    __syncwarp();
    if (!UP || logits) { PDL_WAIT(); PDL_TRIGGER(); }
    if (nu <= 0) return;
    const int ne = R.count[e], nt = (ne + 7) >> 3;
    const float g = gs[e];
    if (nt <= 1) m5_run<UP, 1, S>(R, e, sl0, nu, myring, mybar, red, wp, xin, g, inter, z, ssp, post_w, warp, lane);
    else if (nt == 2) m5_run<UP, 2, S>(R, e, sl0, nu, myring, mybar, red, wp, xin, g, inter, z, ssp, post_w, warp, lane);
    else if (nt == 3) m5_run<UP, 3, S>(R, e, sl0, nu, myring, mybar, red, wp, xin, g, inter, z, ssp, post_w, warp, lane);
    else m5_run<UP, 4, S>(R, e, sl0, nu, myring, mybar, red, wp, xin, g, inter, z, ssp, post_w, warp, lane);
}
template <bool UP, int S>
static void moe5_launch(torch::Tensor wp, torch::Tensor gs, torch::Tensor x, torch::Tensor tab, torch::Tensor inter,
                        torch::Tensor z, torch::Tensor ssp, torch::Tensor pw, const float* logits, const float* rbias,
                        const int* ls, int T) {
    auto k = moe5_kernel<UP, S>;
    size_t sm = (size_t)16 * S * M_QS * QB + 16 * S * 8 + ((sizeof(RTab) + 15) & ~15) + (size_t)16 * 32 * 16 * 4;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(512), sm, at::cuda::getCurrentCUDAStream(), (const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)x.data_ptr(), tab.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr(), z.data_ptr<float>(),
        ssp.data_ptr<float>(), pw.data_ptr<float>(), logits, rbias, ls, T);
}
void moe5_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor pn, torch::Tensor tab, torch::Tensor inter,
             torch::Tensor logits, torch::Tensor rbias, torch::Tensor ls, int64_t stages) {
    const float* lg = logits.numel() ? logits.data_ptr<float>() : nullptr;
    int T = logits.numel() ? logits.size(0) : 0;
    if (stages == 2) moe5_launch<true, 2>(wp, gs, pn, tab, inter, gs, gs, gs, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T);
    else moe5_launch<true, 3>(wp, gs, pn, tab, inter, gs, gs, gs, lg, rbias.data_ptr<float>(), ls.data_ptr<int>(), T);
}
void moe5_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor tab, torch::Tensor z, torch::Tensor ssp, torch::Tensor pw,
               int64_t stages) {
    if (stages == 2) moe5_launch<false, 2>(wp, gs, inter, tab, inter, z, ssp, pw, nullptr, nullptr, nullptr, 0);
    else moe5_launch<false, 3>(wp, gs, inter, tab, inter, z, ssp, pw, nullptr, nullptr, nullptr, 0);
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
                tile[col * 32 + pos] = __float2bfloat16(lo / (1.f + __expf(-lo)) * hi);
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
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4) {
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
            for (int i = 0; i < npre; i++) {
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();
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
    int rbcur = u0 / KC;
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
    for (int i = 0; i < nu; i++) {
        const int slot = i % S;
        const int u = u0 + i, rb = u / KC;
        if (rb != rbcur) {
            wg_wait<0>();
            if (i > 0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            flush(rbcur);
            rbcur = rb;
        }
        mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
        const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
        const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
        wg_commit();
        if (i > 0 && (u - 1) / KC == rb) {
            wg_wait<1>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
        }
    }
    wg_wait<0>();
    if (nu > 0) flush(rbcur);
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
                         float4* zp, int zn4) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;
    auto k = wgemm_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3(132), dim3(288), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4);
}
void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf) {
    float4* zp = zbuf.numel() >= 4 ? (float4*)zbuf.data_ptr<float>() : nullptr;
    int zn4 = zp ? (int)(zbuf.numel() / 4) : 0;
    int T = x.size(0), K = x.size(1);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : 32;
    CUtensorMap xm;
    make_map_rows(&xm, x.data_ptr(), T, K, TN);
    const unsigned char* wp = (const unsigned char*)wpk.data_ptr();
    float* o0 = out0.data_ptr<float>(); float* o1 = out1.data_ptr<float>();
    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4);
}


// ---------------------------------------------------------------------------------------------
// moeL (T > 32): 256-row units (16 slabs) x one token chunk (n <= 96). 4 consumer warpgroups (64 rows each,
// one slab per warp, decoded into wgmma A registers) share each stage's activation tile; a producer warp
// streams stages (one 9 KB block-major weight copy + an N x 64 activation box by TMA) through a 6-slot
// ring and grabs units dynamically (largest token chunks first). Weights: [E][NS/16][64 quads][16][576].
// ---------------------------------------------------------------------------------------------
constexpr int LS = 6;                         // ring slots
constexpr int L_WB = 16 * QB;                 // 9216 B of weights per stage
constexpr int L_STG = L_WB + 64 * 128;        // + up to 64 activation rows (64 k each)

template <bool UP, int N>
DEV void mL_unit(const WgItems& I, int item, int block, int& s_tot, unsigned char* smem, uint64_t* full, uint64_t* empty,
                 const float* __restrict__ gs, void* __restrict__ out, int wgi, int w, int lane) {
    const int e = I.item_e[item], st = I.item_st[item], n = I.item_n[item];
    float acc[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
    // A registers are read asynchronously by wgmma: alternate two buffers (the decode of quad q+1 may
    // overlap the wgmma of quad q; wait_group<1> before reusing a buffer)
    uint32_t A0[4][4], A1[4][4];
    const uint32_t sbase = smem_u32(smem);
    auto step = [&](uint32_t (&A)[4][4], int q) {
        const int slot = s_tot % LS;
        mbar_wait(smem_u32(&full[slot]), (s_tot / LS) & 1);
        const uint32_t sb = sbase + slot * L_STG;
        wg_decode_quad(sb + (wgi * 4 + w) * QB, lane, A);
        const uint64_t d0 = make_desc(sb + L_WB);
        // pin all A fragments (and the accumulators) before the wgmma batch, so ptxas does not interleave
        // the decode with the async wgmmas (which forces a wait after every wgmma)
        #pragma unroll
        for (int j = 0; j < 4; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++) asm volatile("" : "+r"(A[j][i]) :: "memory");
        #pragma unroll
        for (int i = 0; i < N / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_fence();
        #pragma unroll
        for (int j = 0; j < 4; j++) wgmma_dispatch<N>(acc, A[j][0], A[j][1], A[j][2], A[j][3], d0 + 2 * j);
        wg_commit();
        #pragma unroll
        for (int i = 0; i < N / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
        wg_wait<1>();
        // the previous stage's wgmmas (all 4 warps of this warpgroup) are done: release it
        if (q > 0 && w == 0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(s_tot - 1) % LS]));
        ++s_tot;
    };
    #pragma unroll 1
    for (int q = 0; q < 64; q += 2) {
        step(A0, q);
        step(A1, q + 1);
    }
    wg_wait<0>();
    if (w == 0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(s_tot - 1) % LS]));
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
                    o[(size_t)(st + col) * 4096 + pos] = __float2bfloat16(lo / (1.f + __expf(-lo)) * hi);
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
               torch::Tensor gain_n, torch::Tensor s_out, torch::Tensor h_out) {
    int T = s.size(0);
    launch_pdl(boundary2_kernel, dim3(T), dim3(1024), 0, at::cuda::getCurrentCUDAStream(), 
        f.data_ptr<float>(), (int)f.size(1), s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
        gain_f.data_ptr<float>(), gain_n.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr());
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
                 torch::Tensor s_out, torch::Tensor h_out, torch::Tensor mom, double eps_b, double eps_s, int64_t use_gb) {
    int T = s.size(0);
    launch_pdl(boundary_mc_kernel, dim3(BND_CTAS), dim3(256), 0, at::cuda::getCurrentCUDAStream(), b.data_ptr<float>(), (int)b.size(1),
        use_gb ? gb.data_ptr<float>() : (const float*)nullptr, s.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
        gnext.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)h_out.data_ptr(), mom.data_ptr<float>(),
        (unsigned int*)(mom.data_ptr<float>() + T * 4), T, (float)eps_b, (float)eps_s);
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
