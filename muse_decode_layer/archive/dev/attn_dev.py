# Decode / verify attention over the paged FP8 KV cache (GQA 16 q heads / 2 kv heads, d=64).
# Split-KV: each warp (L=1) processes a chunk of keys for both kv heads and writes a partial
# (O, m, l); a combine kernel merges chunks and applies the per-head RMSNorm * sigmoid(gate).
#  QK^T: mma.m16n8k32 e4m3 (A = 8 query heads of one kv head + 8 zero rows, B = K rows as col-major)
#  PV:   mma.m16n8k16 f16 (A = P in f16 from the S fragments, B = V converted e4m3->f16 in smem, ldmatrix.trans)
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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
        attn_decode_kernel<<<(int)G, NWARP1 * 32, sm, at::cuda::getCurrentCUDAStream()>>>(p);
    } else {
        size_t sm = (size_t)VERIFY_SMEM;
        cudaFuncSetAttribute(attn_verify_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
        attn_verify_kernel<<<(int)G, 128, sm, at::cuda::getCurrentCUDAStream()>>>(p);
    }
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "attn_decode launch: ", cudaGetErrorString(e), " L=", p.L, " G=", G);
}
void attn_combine(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor out,
                  int64_t L, int64_t G, int64_t window) {
    int T = qkv.size(0), B = seq_lens.size(0);
    attn_combine_kernel<<<T * 16, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        part_o.data_ptr<float>(), part_ml.data_ptr<float>(), qkv.data_ptr<float>(), seq_lens.data_ptr<int>(),
        (__nv_bfloat16*)out.data_ptr(), T, (int)L, B, (int)G, (int)window);
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "attn_combine launch: ", cudaGetErrorString(e));
}
"""
CPP_SRC = """
void attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor seq_lens,
                 torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml,
                 int64_t ps, int64_t window, int64_t G, double scale_log2);
void attn_combine(torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor out,
                  int64_t L, int64_t G, int64_t window);
"""

_mod = None
def mod():
    global _mod
    if _mod is None:
        _mod = load_inline("attn_dev", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["attn_decode", "attn_combine"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
    return _mod


def plan(B, L, window, max_kv):
    """chunk size and count from shapes only."""
    span = min(max_kv, window + L - 1) if window else max_kv
    target_units = 132 * 2
    chunk = max(128, (B * span) // target_units)
    chunk = (chunk + 127) // 128 * 128
    nchunk = (span + chunk - 1) // chunk
    return chunk, nchunk


if __name__ == "__main__":
    import sys, math, json
    sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
    from run import load_module, gen
    ref = load_module("/work/muse_decode_layer/reference.py", "reference")
    sub = load_module("/work/muse_decode_layer/sub_v2.py", "sub")
    w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    st = sub.prepare(w)
    ext = sub._load()
    m = mod()
    from sgl_kernel.flash_attn import flash_attn_with_kvcache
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
    z0 = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z0.add_(1))
    cases = [dict(batch=1, ctx=80000, layer="sliding", page=1, dist="soft"),
             dict(batch=1, ctx=80000, layer="full", page=1, dist="soft"),
             dict(batch=16, ctx=80000, layer="sliding", page=1, spread="agentic", dist="soft"),
             dict(batch=16, ctx=80000, layer="full", page=1, spread="agentic", dist="soft"),
             dict(batch=32, ctx=80000, layer="sliding", page=1, spread="agentic", dist="soft"),
             dict(batch=32, ctx=80000, layer="full", page=1, spread="agentic", dist="soft"),
             dict(batch=4, ctx=3000, layer="full", page=64),
             dict(batch=1, ctx=80000, layer="sliding", page=1, q_len=8, dist="soft"),
             dict(batch=1, ctx=80000, layer="full", page=1, q_len=8, dist="soft"),
             dict(batch=16, ctx=80000, layer="sliding", page=1, q_len=8, spread="agentic", dist="soft"),
             dict(batch=16, ctx=80000, layer="full", page=1, q_len=8, spread="agentic", dist="soft"),
             dict(batch=32, ctx=80000, layer="sliding", page=1, q_len=8, spread="agentic", dist="soft"),
             dict(batch=32, ctx=80000, layer="full", page=1, q_len=8, spread="agentic", dist="soft"),
             dict(batch=5, ctx=5000, layer="sliding", page=1, q_len=8, spread="mixed"),
             dict(batch=4, ctx=7000, layer="sliding", page=1, q_len=8, kv_scale=0.015625),
             dict(batch=3, ctx=6000, layer="full", q_len=8),
             dict(batch=3, ctx=2047, layer="sliding", page=64, kv_scale=0.015625)]
    for case in cases:
        d = gen(ref, case, w, seed=7)
        cfg = d["config"]; T = cfg["tokens"]; B = cfg["batch"]; L = cfg["q_len"]
        qkv = torch.zeros(T, 2304, device="cuda")
        if T <= 32: ext.gemv(st["qkv_p"], d["attn_input"], qkv, qkv, 2304, 2304, 1)
        else: qkv.copy_(torch.mm(d["attn_input"], st["qkv"].t(), out_dtype=torch.float32))
        q8 = torch.empty((T, 16, 64), device="cuda", dtype=torch.float8_e4m3fn)
        ext.qk_prep(qkv, d["positions"], d["cache_loc"], st["inv_freq"], d["k_scale"], d["v_scale"], q8, d["k_cache"], d["v_cache"], 1 if cfg["rope_theta"] else 0)
        window = cfg["window"]
        descale = {}
        if cfg["kv_scale"] != 1.0:
            descale = dict(k_descale=d["k_scale"].reshape(1, 1).expand(B, 2), v_descale=d["v_scale"].reshape(1, 1).expand(B, 2))
        fa = lambda: flash_attn_with_kvcache(q=q8, k_cache=d["k_cache"], v_cache=d["v_cache"], page_table=d["page_table"],
                cache_seqlens=d["cache_seqlens"], cu_seqlens_q=d["cu_seqlens_q"], max_seqlen_q=L,
                softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=d["scheduler_metadata"], **descale)
        # reference: the reference implementation's attention with FP8 queries (fresh cache copy)
        d2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in d.items()}
        o_ref8, _, _ = ref._attention(d2, d["attn_input"].float(), w, torch.float8_e4m3fn)
        og_ref = o_ref8.to(torch.bfloat16)
        use_fa = L == 1
        for G in (66, 132, 264):
            chunk, nchunk = 0, G
            part_o = torch.empty(B * G * L * 16 * 64, device="cuda")
            part_ml = torch.empty(B * G * L * 16 * 2, device="cuda")
            og = torch.empty((T, 1024), device="cuda", dtype=torch.bfloat16)
            sl2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * math.log2(math.e)
            def mine():
                m.attn_decode(q8, d["k_cache"], d["v_cache"], d["page_table"], d["seq_lens"], d["k_scale"], d["v_scale"],
                              part_o, part_ml, cfg["page_size"], window, G, sl2)
                m.attn_combine(part_o, part_ml, qkv, d["seq_lens"], og, L, G, window)
            mine(); torch.cuda.synchronize()
            err = float((og.float() - og_ref.float()).norm() / og_ref.float().norm())
            t_fa = graph_time(fa) - fixed if use_fa else float("nan")
            t_me = graph_time(mine) - fixed
            kvb = float(sum(min(int(s) + 1, window if window else 10**9) for s in d["seq_lens"].tolist())) * 256
            print(f"B={B:2d} {cfg['window'] and 'slide' or 'full '} ps={cfg['page_size']:2d} G={G} err vs ref(fp8 q) {err:.2e} | FA3 {t_fa:7.1f}us | mine {t_me:7.1f}us ({kvb / t_me / 1e6:.2f} TB/s)")
