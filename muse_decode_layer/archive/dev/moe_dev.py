# MoE (NVFP4 W4A16) for T <= 32: stream-K GEMV over (active expert, slab, quad) units.
#  moe_up:    h13[route, 0:8192] += x[token] @ W13[e]^T   (gate rows 0-4095, up rows 4096-8191)
#  silu_mul:  inter[route] = bf16(silu(gate) * up)        (quad-permuted K order)
#  moe_down:  y[route, 0:4096] += inter[route] @ W2[e]^T
#  finalize:  out[t] = bf16(sum_routes w * rms(y * (1+w_post)) * ...)
# Weights repacked per (slab of 16 rows, quad of 64 K): 512 B of E2M1 codes in mma A-fragment order
# (bit layout decoded by shifts and masks) + 64 B of block scales re-encoded as E5M3.
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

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
DEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV uint4 ldg_nc_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DEV float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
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
    // parallel: count per local expert, scan, then scatter route ids grouped by expert (stable order
    // not required; each route appears once)
    __shared__ int cnt_s[NEXP], fill_s[NEXP];
    const int n = T * 8;
    if (threadIdx.x < NEXP) { cnt_s[threadIdx.x] = 0; fill_s[threadIdx.x] = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int e = ((ids[i] - local_start) % 256 + 256) % 256;
        if (e < NEXP) atomicAdd(&cnt_s[e], 1);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int cnt = cnt_s[lane];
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int e = ((ids[i] - local_start) % 256 + 256) % 256;
        if (e < NEXP) R.rt[R.start[e] + atomicAdd(&fill_s[e], 1)] = i;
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

// Process units [u, u1) of one expert (constant e) from shared memory at qp (consecutive QB blocks).
// cur_s / cur_q track the slab / quad of unit u. Flushes at slab ends. Returns updated cursors.
template <bool UP, int NT>
DEV void run_units(const MoeCtx<UP>& C, int e, const unsigned char* qp, int n, int& cur_s, int& cur_q,
                   float (&acc)[4][4], int lane) {
    constexpr int NQ = 64;
    constexpr int OUTW = UP ? 8192 : 4096;
    const int r = lane >> 2, q = lane & 3;
    const Routes& R = *C.R;
    const int ne = R.count[e], st = R.start[e];
    const __nv_bfloat16* brow[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        int j = t * 8 + r;
        brow[t] = nullptr;
        if (j < ne) {
            int route = R.rt[st + j];
            brow[t] = C.xin + (size_t)(UP ? (route >> 3) : route) * 4096 + q * 16;
        }
    }
    for (int k = 0; k < n; k++) {
        const unsigned char* p = qp + k * QB;
        {   // L1 prefetch of this lane's activations PF quads ahead (wraps within the row)
            constexpr int PF = 3;
            int pq = cur_q + PF; if (pq >= NQ) pq -= NQ;
            #pragma unroll
            for (int t = 0; t < NT; t++)
                if (brow[t]) asm volatile("prefetch.global.L1 [%0];" :: "l"(brow[t] + pq * 64));
        }
        uint4 bc[NT][2];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (brow[t]) { bc[t][0] = ldg_nc_v4(brow[t] + cur_q * 64); bc[t][1] = ldg_nc_v4(brow[t] + cur_q * 64 + 8); }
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
                mma16816(acc[t], a0, a1, a2, a3, b0, b1);
            }
        }
        if (++cur_q == NQ) {
            cur_q = 0;
            float g = C.gs[e];
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                #pragma unroll
                for (int h = 0; h < 2; h++) {
                    int j = t * 8 + q * 2 + h;
                    if (j < ne) {
                        float* o = C.out + (size_t)R.rt[st + j] * OUTW;
                        if (UP) {
                            red_add(o + cur_s * 8 + r, acc[t][h] * g);
                            red_add(o + 4096 + cur_s * 8 + r, acc[t][2 + h] * g);
                        } else {
                            red_add(o + cur_s * 16 + r, acc[t][h] * g);
                            red_add(o + cur_s * 16 + 8 + r, acc[t][2 + h] * g);
                        }
                    }
                }
                acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            }
            ++cur_s;
        }
    }
}

template <bool UP>
DEV void flush_partial(const MoeCtx<UP>& C, int e, int cur_s, float (&acc)[4][4], int lane) {
    constexpr int OUTW = UP ? 8192 : 4096;
    const int r = lane >> 2, q = lane & 3;
    const Routes& R = *C.R;
    const int ne = R.count[e], st = R.start[e];
    float g = C.gs[e];
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int j = t * 8 + q * 2 + h;
            if (j < ne) {
                float* o = C.out + (size_t)R.rt[st + j] * OUTW;
                if (UP) {
                    red_add(o + cur_s * 8 + r, acc[t][h] * g);
                    red_add(o + 4096 + cur_s * 8 + r, acc[t][2 + h] * g);
                } else {
                    red_add(o + cur_s * 16 + r, acc[t][h] * g);
                    red_add(o + cur_s * 16 + 8 + r, acc[t][2 + h] * g);
                }
            }
        }
        acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    }
}

// Generic NVFP4 stream-K GEMV over (active expert, slab, quad).
//  UP = true:  W13 (512 slabs, gate rows in mma rows 0-7, up rows in 8-15), x = xin[token], out = h13[route][8192]
//  UP = false: W2 (256 slabs), x = xin[route], out = y[route][4096]
template <bool UP, int NW, int S, int UPS>
__global__ void __launch_bounds__(NW * 32, 1)
moe_gemv_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __nv_bfloat16* __restrict__ xin,
                const int* __restrict__ ids, const int* __restrict__ local_start_p, float* __restrict__ out, int T) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int NSLAB = UP ? 512 : 256;
    constexpr int NQ = 64;
    constexpr int SLOT = UPS * QB;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* ring = smem;
    uint64_t* bars = (uint64_t*)(smem + NW * S * SLOT);
    Routes& R = *(Routes*)(smem + NW * S * SLOT + NW * S * 8);
    build_routes(R, ids, T, local_start_p[0]);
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
    if (wbeg >= wend) return;

    MoeCtx<UP> C{&R, xin, out, gs};
    float acc[4][4];
    #pragma unroll
    for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    int u = wbeg;
    int cur_a = u / per_e, cur_s = (u % per_e) / NQ, cur_q = u % NQ;
    for (int i = 0; i < nst; i++) {
        int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        const unsigned char* sp = myring + slot * SLOT;
        int u1 = min(wend, wbeg + (i + 1) * UPS);
        while (u < u1) {
            int e = R.active[cur_a];
            int n = min(u1 - u, per_e - (cur_s * NQ + cur_q));
            int nt = (R.count[e] + 7) >> 3;
            const unsigned char* qp = sp + (u - (wbeg + i * UPS)) * QB;
            if (nt <= 1) run_units<UP, 1>(C, e, qp, n, cur_s, cur_q, acc, lane);
            else if (nt == 2) run_units<UP, 2>(C, e, qp, n, cur_s, cur_q, acc, lane);
            else if (nt == 3) run_units<UP, 3>(C, e, qp, n, cur_s, cur_q, acc, lane);
            else run_units<UP, 4>(C, e, qp, n, cur_s, cur_q, acc, lane);
            u += n;
            if (cur_s == NSLAB) { cur_s = 0; ++cur_a; }
        }
        __syncwarp();
        if (lane == 0 && i + S < nst) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
    }
    if (cur_q != 0) flush_partial<UP>(C, R.active[cur_a], cur_s, acc, lane);
}

// inter[route][p] = bf16(silu(h13[route][k]) * h13[route][4096 + k]), p quad-permuted from k.
// One block (512 threads) per route row; non-local routes skipped.
__global__ void silu_mul_kernel(const float* __restrict__ h13, const int* __restrict__ ids,
                                const int* __restrict__ local_start_p, __nv_bfloat16* __restrict__ inter) {
    const int route = blockIdx.x;
    int e = ((ids[route] - local_start_p[0]) % 256 + 256) % 256;
    if (e >= NEXP) return;
    const float* g = h13 + (size_t)route * 8192;
    // thread handles 8 consecutive permuted positions p = 8*tid .. 8*tid+7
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
    *(uint4*)(inter + (size_t)route * 4096 + p0) = *(uint4*)o;
}

// out[t][k] = bf16( sum over local routes of w * z * rsqrt(mean(z^2) + 1e-8) ), z = y * post_w.
// One block (512 threads) per token, 8 values per thread.
__global__ void moe_finalize_kernel(const float* __restrict__ y, const int* __restrict__ ids, const float* __restrict__ wts,
                                    const int* __restrict__ local_start_p, const float* __restrict__ post_w,
                                    __nv_bfloat16* __restrict__ out) {
    __shared__ float sh[16];
    const int t = blockIdx.x, k0 = threadIdx.x * 8;
    const int ls = local_start_p[0];
    float accv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) accv[i] = 0.f;
    float pw[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) pw[i] = post_w[k0 + i];
    for (int s = 0; s < 8; s++) {
        int route = t * 8 + s;
        int e = ((ids[route] - ls) % 256 + 256) % 256;
        if (e >= NEXP) continue;
        float z[8];
        const float* yr = y + (size_t)route * 4096 + k0;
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
        float sc = wts[route] * rsqrtf(tot * (1.f / 4096.f) + 1e-8f);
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
    const int t = blockIdx.x;
    for (int p = threadIdx.x; p < 4096; p += blockDim.x) {
        int quad = p >> 6, w = p & 63, qq = w >> 4, j = (w >> 2) & 3, ii = w & 3;
        int k = quad * 64 + j * 16 + qq * 4 + ii;
        xp[(size_t)t * 4096 + p] = x[(size_t)t * 4096 + k];
    }
}

#define MOE_CFG 16, 2, 4
void moe_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor xp, torch::Tensor ids, torch::Tensor ls, torch::Tensor h13) {
    int T = ids.size(0);
    auto k = moe_gemv_kernel<true, MOE_CFG>;
    constexpr int NW = 16, S = 2, UPS = 4;
    size_t sm = (size_t)NW * S * UPS * QB + NW * S * 8 + sizeof(Routes);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    k<<<132, NW * 32, sm, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)xp.data_ptr(), ids.data_ptr<int>(), ls.data_ptr<int>(), h13.data_ptr<float>(), T);
}
void moe_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor ids, torch::Tensor ls, torch::Tensor y) {
    int T = ids.size(0);
    auto k = moe_gemv_kernel<false, MOE_CFG>;
    constexpr int NW = 16, S = 2, UPS = 4;
    size_t sm = (size_t)NW * S * UPS * QB + NW * S * 8 + sizeof(Routes);
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    k<<<132, NW * 32, sm, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(),
        (const __nv_bfloat16*)inter.data_ptr(), ids.data_ptr<int>(), ls.data_ptr<int>(), y.data_ptr<float>(), T);
}
void silu_mul(torch::Tensor h13, torch::Tensor ids, torch::Tensor ls, torch::Tensor inter) {
    int T = ids.size(0);
    silu_mul_kernel<<<T * 8, 512, 0, at::cuda::getCurrentCUDAStream()>>>(h13.data_ptr<float>(), ids.data_ptr<int>(),
        ls.data_ptr<int>(), (__nv_bfloat16*)inter.data_ptr());
}
void moe_finalize(torch::Tensor y, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor post_w, torch::Tensor out) {
    int T = ids.size(0);
    moe_finalize_kernel<<<T, 512, 0, at::cuda::getCurrentCUDAStream()>>>(y.data_ptr<float>(), ids.data_ptr<int>(),
        wts.data_ptr<float>(), ls.data_ptr<int>(), post_w.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr());
}
void permute_x(torch::Tensor x, torch::Tensor xp) {
    permute_x_kernel<<<x.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)xp.data_ptr());
}
"""
CPP_SRC = """
void moe_up(torch::Tensor wp, torch::Tensor gs, torch::Tensor xp, torch::Tensor ids, torch::Tensor ls, torch::Tensor h13);
void moe_down(torch::Tensor wp, torch::Tensor gs, torch::Tensor inter, torch::Tensor ids, torch::Tensor ls, torch::Tensor y);
void silu_mul(torch::Tensor h13, torch::Tensor ids, torch::Tensor ls, torch::Tensor inter);
void moe_finalize(torch::Tensor y, torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor post_w, torch::Tensor out);
void permute_x(torch::Tensor x, torch::Tensor xp);
"""

_mod = None
def mod():
    global _mod
    if _mod is None:
        _mod = load_inline("moe_dev", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["moe_up", "moe_down", "silu_mul", "moe_finalize", "permute_x"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
    return _mod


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

def pack_experts(w, sf, up):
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
    return torch.cat([wbytes, s5], dim=-1).contiguous()  # [E, NS, 64, 576]


if __name__ == "__main__":
    import sys, math
    sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
    from run import load_module
    ref = load_module("/work/muse_decode_layer/reference.py", "reference")
    import nvfp4
    w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    m = mod()
    w13p = pack_experts(w["w13"], w["w13_sf"], True)
    w2p = pack_experts(w["w2"], w["w2_sf"], False)
    gs13 = (w["w13_gs"].float() * 128.0).contiguous()
    gs2 = (w["w2_gs"].float() * 128.0).contiguous()
    post_w = (1.0 + w["post_expert_norm"].float()).contiguous()
    print("packed", w13p.shape, w2p.shape)
    torch.manual_seed(0)
    for T in (1, 8, 16, 32):
        x = (torch.randn(T, 4096, device="cuda")).to(torch.bfloat16)
        # skewed routing: random top-8 over 256 with preference for some experts in 0..31
        logits = torch.randn(T, 256, device="cuda")
        logits[:, :32] += torch.linspace(2.0, -1.0, 32, device="cuda")
        ids = logits.topk(8, dim=-1).indices.to(torch.int32)
        wts = torch.rand(T, 8, device="cuda")
        wts = wts / wts.sum(-1, keepdim=True)
        ls = torch.zeros(1, dtype=torch.int32, device="cuda")
        # reference: experts in fp32 with dequantized weights, inter rounded to bf16 like SGLang
        outr = torch.zeros(T, 4096, device="cuda")
        for e in torch.unique(ids).tolist():
            if e >= 32: continue
            tok, slot = (ids == e).nonzero(as_tuple=True)
            W13 = nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e])
            h = x[tok].float() @ W13.T
            inter = (torch.nn.functional.silu(h[:, :4096]) * h[:, 4096:]).to(torch.bfloat16).float()
            W2 = nvfp4.dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e])
            y = inter @ W2.T
            z = y * post_w
            z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + 1e-8)
            outr.index_add_(0, tok, z * wts[tok, slot, None])
        xp = torch.empty_like(x)
        h13 = torch.zeros(T * 8, 8192, device="cuda")
        inter = torch.zeros(T * 8, 4096, device="cuda", dtype=torch.bfloat16)
        y = torch.zeros(T * 8, 4096, device="cuda")
        out = torch.empty(T, 4096, device="cuda", dtype=torch.bfloat16)
        def run():
            h13.zero_(); y.zero_()
            m.permute_x(x, xp)
            m.moe_up(w13p, gs13, xp, ids, ls, h13)
            m.silu_mul(h13, ids, ls, inter)
            m.moe_down(w2p, gs2, inter, ids, ls, y)
            m.moe_finalize(y, ids, wts, ls, post_w, out)
        run(); torch.cuda.synchronize()
        err = float((out.float() - outr).norm() / outr.norm())
        nexp = int((torch.unique(ids) < 32).sum())
        # timing
        flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
        def graph_time(fn, reps=20):
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s): fn()
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g): fn()
            ts = []
            for _ in range(reps):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); g.replay(); b.record(); ts.append((a, b))
            torch.cuda.synchronize()
            v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
        z0 = torch.zeros(1, device="cuda")
        fixed = graph_time(lambda: z0.add_(1))
        tt = graph_time(run) - fixed
        tu = graph_time(lambda: m.moe_up(w13p, gs13, xp, ids, ls, h13)) - fixed
        td = graph_time(lambda: m.moe_down(w2p, gs2, inter, ids, ls, y)) - fixed
        mb = nexp * (w13p[0].numel() + w2p[0].numel()) / 1e6
        print(f"T={T:2d} experts={nexp:2d} err={err:.2e} total {tt:6.1f}us  up {tu:6.1f}us down {td:6.1f}us  -> {mb:.0f} MB, {mb / (tu + td):.2f} TB/s (gemvs)")
