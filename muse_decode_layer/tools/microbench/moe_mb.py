# MoE (NVFP4 W13) inner-loop microbenchmark: 2 experts x 512 slabs x 64 quads, T tokens (<= 8), 132 CTAs x 16 warps.
# Per-warp TMA rings of 4-quad slots; variants of the decode/mma loop. Output h13[route][8192] fp32 (full-K per warp item).
import sys, math, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline
from run import load_module, flush_l2
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
__device__ unsigned long long g_t[132][2];
DEV unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory"); }
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void mma16816r(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t mulhi(uint32_t a, uint32_t b) { uint32_t d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DEV uint4 ld_ca_v4(const void* p) { uint4 v; asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV void decode8(uint32_t w, uint32_t s_lo, uint32_t s_hi, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t M = 0x81C081C0u;
    uint32_t p0 = w & M, p1 = (w * 8u) & M, p2 = (w * 64u) & M;
    uint32_t t1 = w * 2u, t2 = mulhi(w, 1u << 29), t3 = mulhi(w, 1u << 25);
    uint32_t p3 = (t1 & 0x80008000u) | (t2 & 0x01800180u) | (t3 & 0x00400040u);
    r0 = hmul2(p0, s_lo); r1 = hmul2(p1, s_hi); r2 = hmul2(p2, s_lo); r3 = hmul2(p3, s_hi);
}
DEV uint32_t scale_b(uint32_t w, uint32_t sel) { return imad(__byte_perm(w, 0u, sel), 0x00100010u, 0x76007600u); }

constexpr int RS = 2, QB = 576, SLOTQ = 4, SLOTB = SLOTQ * QB;
// units: (expert a, slab s) full K (64 quads in 4 bands of 16). CTA c gets units [U*c/132, U*(c+1)/132), split among
// warps: item = unit; if fewer units than warps, units are K-split (np parts per unit, quads of each band split).
template <int V, int NTE, int NW, int SMJ>
__global__ void __launch_bounds__(NW * 32, 1) moe_mb(const uint8_t* __restrict__ w13p, const int* __restrict__ experts, int A,
        const __nv_bfloat16* __restrict__ xs, int T, float* __restrict__ out, const float* __restrict__ gs) {
    extern __shared__ __align__(1024) unsigned char smem[];
    __shared__ __align__(8) uint64_t mbar[NW * RS];
    if (threadIdx.x == 0) g_t[blockIdx.x][0] = gtimer();
    __shared__ float part[32][1][128];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned char* ring = smem + warp * RS * SLOTB;
    __nv_bfloat16* xsm = (__nv_bfloat16*)(smem + NW * RS * SLOTB);      // [8 tokens][4096] quad-permuted
    // stage activations (T rows x 4096, permuted already) into smem
    for (int i = threadIdx.x; i < T * 512; i += NW * 32) {
        int t = i >> 9, c = i & 511;
        *(uint4*)(xsm + t * 4096 + c * 8) = *(const uint4*)(xs + (size_t)t * 4096 + c * 8);
    }
    const int U = A * 512;
    const int u0 = (U * blockIdx.x) / gridDim.x, u1 = (U * (blockIdx.x + 1)) / gridDim.x;
    const int nu = u1 - u0;
    // warp -> unit (u0 + warp*nu/16), part p of np
    const int ui = (warp * nu) / NW;
    const int fw = (NW * ui + nu - 1) / nu, fw1 = (NW * (ui + 1) + nu - 1) / nu;
    const int p = warp - fw, np = fw1 - fw;
    const int unit = u0 + ui;
    const int ea = unit / 512, slab = unit % 512;
    const int e = experts[ea];
    // band-major: per band quads [qb, qe); slab-major (SMJ): one contiguous range of the slab's 64 quads
    const int qb = SMJ ? (64 * p) / np : (16 * p) / np, qe = SMJ ? (64 * (p + 1)) / np : (16 * (p + 1)) / np;
    const int spb = (qe - qb + SLOTQ - 1) / SLOTQ;
    const int nslots = SMJ ? spb : 4 * spb;
    if (lane == 0) for (int i = 0; i < RS; i++) mbar_init(smem_u32(&mbar[warp * RS + i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    auto issue = [&](int k) {
        int band = k / spb, m = k % spb;
        int q0 = qb + m * SLOTQ, n = min(SLOTQ, qe - q0);
        int slot = k % RS;
        uint32_t bar = smem_u32(&mbar[warp * RS + slot]);
        mbar_expect_tx(bar, n * QB);
        const uint8_t* srcp = SMJ ? w13p + (((size_t)e * 512 + slab) * 64 + q0) * QB : w13p + ((((size_t)e * 4 + band) * 512 + slab) * 16 + q0) * QB;
        bulk_g2s(smem_u32(ring + slot * SLOTB), srcp, n * QB, bar);
    };
    if (lane == 0) for (int k = 0; k < RS && k < nslots; k++) issue(k);
    const int r_ = lane >> 2, q = lane & 3;
    const __nv_bfloat16* brow = xsm + (r_ < T ? r_ : 0) * 4096 + q * 16;   // rows >= T duplicate token 0 (discarded)
    float acc[NTE][4], acc2[NTE][4];
    #pragma unroll
    for (int t = 0; t < NTE; t++) { acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f; acc2[t][0] = acc2[t][1] = acc2[t][2] = acc2[t][3] = 0.f; }
    for (int k = 0; k < nslots; k++) {
        const int slot = k % RS;
        mbar_wait(smem_u32(&mbar[warp * RS + slot]), (k / RS) & 1);
        const unsigned char* sp = ring + slot * SLOTB;
        const int band = k / spb, m = k % spb;
        const int q0 = qb + m * SLOTQ, n = min(SLOTQ, qe - q0);
        if (V == 9) {
            // streaming only: touch one word so the slot is consumed
            acc[0][0] += __uint_as_float(*(const uint32_t*)(sp + lane * 4) & 0x00800000u);
        } else if (V == 0) {
            // baseline: activations from global (L1), one accumulator chain
            #pragma unroll 1
            for (int u = 0; u < n; u++) {
                const unsigned char* pq = sp + u * QB;
                const int quad = SMJ ? q0 + u : band * 16 + q0 + u;
                const __nv_bfloat16* gb = xs + (size_t)(r_ < T ? r_ : 0) * 4096 + q * 16;
                uint4 b0v = ld_ca_v4(gb + quad * 64), b1v = ld_ca_v4(gb + quad * 64 + 8);
                const uint4 wv = *(const uint4*)(pq + lane * 16);
                const uint2 sv = *(const uint2*)(pq + 512 + r_ * 8);
                #pragma unroll
                for (int jq = 0; jq < 4; jq++) {
                    const uint32_t w = jq == 0 ? wv.x : jq == 1 ? wv.y : jq == 2 ? wv.z : wv.w;
                    const uint32_t sw = jq < 2 ? sv.x : sv.y;
                    const uint32_t b0sel = (jq & 1) * 2;
                    uint32_t a0, a1, a2, a3;
                    decode8(w, scale_b(sw, 0x4440u | b0sel), scale_b(sw, 0x4440u | (b0sel + 1)), a0, a1, a2, a3);
                    const uint32_t bb0 = jq == 0 ? b0v.x : jq == 1 ? b0v.z : jq == 2 ? b1v.x : b1v.z;
                    const uint32_t bb1 = jq == 0 ? b0v.y : jq == 1 ? b0v.w : jq == 2 ? b1v.y : b1v.w;
                    mma16816r(acc[0], a0, a1, a2, a3, bb0, bb1);
                }
            }
        } else {
            // smem activations, two accumulator chains, quads unrolled by the slot size
            #pragma unroll
            for (int u = 0; u < SLOTQ; u++) {
                if (u < n) {
                    const unsigned char* pq = sp + u * QB;
                    const int quad = SMJ ? q0 + u : band * 16 + q0 + u;
                    uint4 bv[NTE][2];
                    #pragma unroll
                    for (int t = 0; t < NTE; t++) {
                        bv[t][0] = *(const uint4*)(brow + t * 8 * 4096 + quad * 64);
                        bv[t][1] = *(const uint4*)(brow + t * 8 * 4096 + quad * 64 + 8);
                    }
                    const uint4 wv = *(const uint4*)(pq + lane * 16);
                    const uint2 sv = *(const uint2*)(pq + 512 + r_ * 8);
                    #pragma unroll
                    for (int jq = 0; jq < 4; jq++) {
                        const uint32_t w = jq == 0 ? wv.x : jq == 1 ? wv.y : jq == 2 ? wv.z : wv.w;
                        const uint32_t sw = jq < 2 ? sv.x : sv.y;
                        const uint32_t b0sel = (jq & 1) * 2;
                        uint32_t a0, a1, a2, a3;
                        decode8(w, scale_b(sw, 0x4440u | b0sel), scale_b(sw, 0x4440u | (b0sel + 1)), a0, a1, a2, a3);
                        #pragma unroll
                        for (int t = 0; t < NTE; t++) {
                            const uint32_t bb0 = jq == 0 ? bv[t][0].x : jq == 1 ? bv[t][0].z : jq == 2 ? bv[t][1].x : bv[t][1].z;
                            const uint32_t bb1 = jq == 0 ? bv[t][0].y : jq == 1 ? bv[t][0].w : jq == 2 ? bv[t][1].y : bv[t][1].w;
                            mma16816r((jq & 1) ? acc2[t] : acc[t], a0, a1, a2, a3, bb0, bb1);
                        }
                    }
                }
            }
        }
        __syncwarp();
        if (lane == 0 && k + RS < nslots) issue(k + RS);
    }
    #pragma unroll
    for (int t = 0; t < NTE; t++) { acc[t][0] += acc2[t][0]; acc[t][1] += acc2[t][1]; acc[t][2] += acc2[t][2]; acc[t][3] += acc2[t][3]; }
    // reduce K parts via smem, write h13 for tokens < T (gate rows 8s+r, up rows 4096+8s+r)
    if (np > 1) {
        #pragma unroll
        for (int t = 0; t < NTE; t++) *(float4*)&part[warp][t][lane * 4] = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
    __syncthreads();
    if (threadIdx.x == 0) g_t[blockIdx.x][1] = gtimer();
    if (p == 0) {
        for (int pp = 1; pp < np; pp++) {
            #pragma unroll
            for (int t = 0; t < NTE; t++) {
                float4 v = *(const float4*)&part[warp + pp][t][lane * 4];
                acc[t][0] += v.x; acc[t][1] += v.y; acc[t][2] += v.z; acc[t][3] += v.w;
            }
        }
        const float g = gs[e];
        #pragma unroll
        for (int t = 0; t < NTE; t++)
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                int tok = t * 8 + q * 2 + hh;
                if (tok < T) {
                    float* o = out + ((size_t)ea * T + tok) * 8192;
                    o[slab * 8 + r_] = acc[t][hh] * g;
                    o[4096 + slab * 8 + r_] = acc[t][2 + hh] * g;
                }
            }
    }
}

torch::Tensor times() {
    auto o = torch::empty({132 * 2}, torch::dtype(torch::kInt64));
    cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 132 * 2);
    return o;
}
void run(torch::Tensor w13p, torch::Tensor w13s, torch::Tensor experts, torch::Tensor xs, torch::Tensor out, torch::Tensor gs, int64_t V) {
    int A = experts.size(0), T = xs.size(0);
    auto st = at::cuda::getCurrentCUDAStream();
    #define L(VV, NN, NWV) LS(VV, NN, NWV, 0)
    #define LS(VV, NN, NWV, SMJV) { auto k = moe_mb<VV, NN, NWV, SMJV>; size_t sm = (size_t)NWV * RS * SLOTB + (size_t)T * 4096 * 2; \
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        k<<<132, NWV * 32, sm, st>>>((const uint8_t*)(SMJV ? w13s.data_ptr() : w13p.data_ptr()), experts.data_ptr<int>(), A, (const __nv_bfloat16*)xs.data_ptr(), T, out.data_ptr<float>(), gs.data_ptr<float>()); }
    if (V == 0) L(0, 1, 16) else if (V == 1) L(1, 1, 16) else if (V == 2) L(1, 1, 24) else if (V == 3) L(1, 1, 32) else if (V == 4) L(0, 1, 32) else if (V == 5) L(9, 1, 16) else if (V == 6) L(9, 1, 32) else if (V == 7) LS(1, 1, 16, 1) else if (V == 8) LS(9, 1, 16, 1) else LS(1, 1, 32, 1)
}
"""
CPP = "torch::Tensor times(); void run(torch::Tensor w13p, torch::Tensor w13s, torch::Tensor experts, torch::Tensor xs, torch::Tensor out, torch::Tensor gs, int64_t V);"
ext = load_inline("moe_mb7", cpp_sources=CPP, cuda_sources=SRC, functions=["run", "times"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

ref = load_module("/work/muse_decode_layer/reference.py", "reference")
v8 = load_module("/work/muse_decode_layer/sub_v8.py", "v8")
nvfp4 = sys.modules["nvfp4"]
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
w13p = v8.pack_experts(w["w13"], w["w13_sf"], True)
w13s = w13p.permute(0, 2, 1, 3, 4).contiguous()   # [E, band, NS, 16, 576] -> [E, NS, band, 16, 576] = slab-major
gs13 = (w["w13_gs"].float() * 128.0).contiguous()
T = int(sys.argv[1]) if len(sys.argv) > 1 else 1
experts = torch.tensor([3, 17], dtype=torch.int32, device="cuda")
x = torch.randn(T, 4096, device="cuda").to(torch.bfloat16)
xp = x.view(T, 64, 4, 4, 4).permute(0, 1, 3, 2, 4).reshape(T, 4096).contiguous()   # quad-permute: k=quad*64+j*16+qq*4+ii -> p=quad*64+qq*16+j*4+ii
out = torch.zeros(2, T, 8192, device="cuda")
for V in (1, 5, 7, 8, 9):
    out.zero_()
    ext.run(w13p, w13s, experts, xp, out, gs13, V)
    torch.cuda.synchronize()
    errs = []
    for i, e in enumerate(experts.tolist()):
        W13 = nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e])
        r = x.float() @ W13.T
        errs.append(((out[i] - r).norm() / r.norm()).item())
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        ext.run(w13p, w13s, experts, xp, out, gs13, V); torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            ext.run(w13p, w13s, experts, xp, out, gs13, V)
    ts = []; spans = []
    for _ in range(30):
        flush_l2(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
        tt = ext.times().view(132, 2).double()
        spans.append(((tt[:, 1].max() - tt[:, 0].min()) / 1e3).item())
    spans.sort()
    ts.sort()
    nbytes = 2 * 512 * 64 * 576
    print(f"V{V} T={T}: err {max(errs):.2e}  replay med {ts[15]:.1f} us | in-kernel span med {spans[15]:.1f} us ({nbytes / spans[15] / 1e6:.2f} TB/s)")
