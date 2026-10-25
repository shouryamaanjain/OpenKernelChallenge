# Megakernel v2 for T <= 32 (decode, L = 1): compact code (one copy of each phase body).
MK16_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__
#define NOINL __device__ __noinline__

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEV void mma16816r(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
DEV uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t mulhi(uint32_t a, uint32_t b) { uint32_t d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DEV uint4 ld_ca_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DEV float ld_cg(const float* p) { float v; asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEV float2 ld_cg2(const float* p) { float2 v; asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p)); return v; }
DEV float4 ld_cg4(const float* p) { float4 v; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v; }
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
DEV uint32_t pack_h2(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
DEV uint32_t cvt_e4m3x2_f16x2(uint16_t v) { uint32_t d; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(v)); return d; }
DEV uint32_t movtrans(uint32_t a) { uint32_t d; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a)); return d; }
DEV unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
DEV void l2_prefetch(const void* p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
DEV void fence_ar() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV void csync() { asm volatile("bar.sync 3, 512;" ::: "memory"); }
DEV void pf_l2(const void* p) { asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p)); }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }

DEV void decode8(uint32_t w, uint32_t s_lo, uint32_t s_hi, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t M = 0x81C081C0u;
    uint32_t p0 = w & M;
    uint32_t p1 = (w * 8u) & M;
    uint32_t p2 = (w * 64u) & M;
    uint32_t t1 = w * 2u, t2 = mulhi(w, 1u << 29), t3 = mulhi(w, 1u << 25);
    uint32_t p3 = (t1 & 0x80008000u) | (t2 & 0x01800180u) | (t3 & 0x00400040u);
    r0 = hmul2(p0, s_lo); r1 = hmul2(p1, s_hi); r2 = hmul2(p2, s_lo); r3 = hmul2(p3, s_hi);
}
DEV uint32_t scale_b(uint32_t w, uint32_t sel) { return imad(__byte_perm(w, 0u, sel), 0x00100010u, 0x76007600u); }
DEV int qperm(int k) { int quad = k >> 6, w = k & 63, j = w >> 4, qq = (w >> 2) & 3, ii = w & 3; return quad * 64 + qq * 16 + j * 4 + ii; }

constexpr int MKW = 16;
constexpr int RS = 2;
constexpr int SLOTB = 2304;
constexpr int RING_B = MKW * RS * SLOTB;
constexpr int BK = 32, KROW = 144, VROW = 272, NWA = 4, ASTG = 2;
constexpr int WARP_SMEM = ASTG * 2 * BK * KROW + BK * VROW;
constexpr int SCR_B = NWA * WARP_SMEM;
constexpr int MK_SMEM = RING_B + SCR_B;
constexpr int QB = 576;
constexpr int MAXR = 256;
constexpr int NEXP = 32;
constexpr int XSTAGE_B = 66560;

struct MKP {
    int T, B, L, nsm, nf, G;
    int KB, nb, KBu, nbu;
    const __nv_bfloat16* x; const float* s;
    const int64_t* positions; const int64_t* cache_loc;
    uint8_t* kc; uint8_t* vc;
    const int* page_table; const int* seq_lens; int maxp, ps, lgps, window, rope;
    const float* k_scale; const float* v_scale; const int* local_start;
    float scale_log2;
    const uint8_t* qkv_p; const uint8_t* o_p; const uint8_t* pr_p; const uint8_t* un_p;
    const uint8_t* w13p; const uint8_t* w2p; const float* gs13; const float* gs2;
    const float* inv_freq; const float* a1; const float* b1; const float* g_preffn; const float* g_preexp;
    const float* router_bias; const float* post_w; const float* a2; const float* b2; const float* g_postffn; const float* g_next;
    float* qkv; float* part_o; float* part_ml;
    __nv_bfloat16* og; float* a; __nv_bfloat16* h;
    float* p; float* logits; __nv_bfloat16* pg;
    __nv_bfloat16* inter; float* y; __nv_bfloat16* moe; float* f;
    float* mom1; float* mom2; float* pmom; float* ymom;
    unsigned* bar; unsigned* slab_ctr; unsigned* batch_ctr; unsigned* soft; unsigned* logit_ctr; unsigned* route_ctr; float* rwts;
    float* zbuf; int zcount;
    __nv_bfloat16* hid; float* s2; int* ids;
    unsigned long long* dbg;
    int stop_after;
    int mode;            // 0 whole layer, 1 qkv phase only, 2 from the o projection on (attention done by separate kernels)
};

struct Routes {
    int n_active, nr;
    int active[NEXP], count[NEXP], start[NEXP];
    int rt[MAXR], inv[MAXR];
};

struct __align__(16) MKS {
    uint8_t q8[1024];
    uint8_t kvn[256];
    uint64_t mbar[MKW * RS];
    uint64_t xbar;
    int con[MKW];
    struct WIss { const uint8_t* base; int left, ub, seq, ph, a, b, sub; } wi[MKW];   // per-warp issue state (lane 0)
    WIss pwi[MKW];                           // prefetch-engine cursors (same schedule, run ahead into L2)
    volatile long long tma_bytes[MKW];       // bytes issued by each warp's TMA ring
    long long pf_bytes[MKW];                 // bytes prefetched by the engine for each warp
    int bs_band[3], bs_wbeg[3][MKW], bs_wend[3][MKW];
    int rt_wbeg[MKW], rt_wend[MKW];          // router-row units of the pooler phase (done first)
    int sc_s0[3], sc_s1[3], sc_n[3][MKW];
    volatile int routes_ready;
    int xpar, rt_done;
    unsigned bar_target;
    Routes R;
    float tokf[8][32];        // 0 rb1, 1 rs1, 2 rs_pre, 3 rb2, 4 rs2
    float wts[MAXR];
    int ids[MAXR];
    int boff[33];
    int misc[8];
    int wcnt[8][NEXP];
};

__shared__ MKS S;
extern __shared__ __align__(1024) unsigned char smem_dyn[];

#define DBGW(i) do { if (P.dbg && (threadIdx.x & 31) == 0 && (blockIdx.x == 0 || blockIdx.x == 77)) P.dbg[(size_t)P.nsm * 64 + ((blockIdx.x == 0 ? 0 : 1) * 16 + (threadIdx.x >> 5)) * 40 + (i)] = gtimer(); } while (0)
#define DBGT(slot, k) do { if (P.dbg && threadIdx.x == 0) P.dbg[((size_t)blockIdx.x * 32 + (slot)) * 2 + (k)] = gtimer(); } while (0)

// ------------------------------- grid barrier -------------------------------
NOINL void grid_sync(const MKP& P, int k) {
    csync();
    if (threadIdx.x == 0) {
        if (P.dbg) P.dbg[((size_t)blockIdx.x * 32 + k) * 2] = gtimer();
        S.bar_target += P.nsm;
        const unsigned target = S.bar_target;
        fence_ar();
        atomicAdd(P.bar, 1u);
        unsigned v;
        long spins = 0;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.bar) : "memory");
        while (v < target) {
            __nanosleep(100);
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.bar) : "memory");
            if (++spins > (1L << 24)) __trap();
        }
        fence_ar();
        if (P.dbg) P.dbg[((size_t)blockIdx.x * 32 + k) * 2 + 1] = gtimer();
    }
    csync();
}

// ------------------------------- plans -------------------------------
struct SCItem { int slab, p, np, ub, ue, spb; };
NOINL SCItem sc_item(int s0, int s1, int r, int w, int UPB) {
    int base = s0 + 16 * r;
    int nr = min(16, s1 - base);
    int i = (w * nr) / 16;
    int fw = (16 * i + nr - 1) / nr, fw1 = (16 * (i + 1) + nr - 1) / nr;
    SCItem it;
    it.slab = base + i; it.p = w - fw; it.np = fw1 - fw;
    it.ub = UPB * it.p / it.np; it.ue = UPB * (it.p + 1) / it.np;
    it.spb = (it.ue - it.ub + 3) >> 2;
    return it;
}
NOINL int sc_nslots(int s0, int s1, int w, int NBSC, int UPB) {
    if (s1 <= s0) return 0;
    int nrounds = (s1 - s0 + 15) / 16;
    SCItem it = sc_item(s0, s1, nrounds - 1, w, UPB);
    return 16 * (nrounds - 1) + NBSC * it.spb;
}
// band-split stream-K plan for dense phase bi: CTAs of band b are [b*nsm/nb, (b+1)*nsm/nb)
DEV int bs_band_of(int nb, int nsm, int cta) {
    int band = 0;
    while (band + 1 < nb && ((band + 1) * nsm) / nb <= cta) band++;
    return band;
}
// band-split stream-K plan of dense phase bi for one warp (32-bit math; UB * cn < 2^31)
DEV void pool_plan_warp(int nb, int KSB, int nsm, int cta, int w) {
    const int band = bs_band_of(nb, nsm, cta);
    const int c0 = (band * nsm) / nb, c1 = ((band + 1) * nsm) / nb;
    const int ci = cta - c0, cn = c1 - c0;
    S.bs_band[1] = band;
    const int R0 = 256 * KSB, Ur = 32 * KSB, Up = 256 * KSB;
    const int rb = R0 + (Ur * ci) / cn, re = R0 + (Ur * (ci + 1)) / cn;
    S.rt_wbeg[w] = rb + ((re - rb) * w) / MKW;
    S.rt_wend[w] = rb + ((re - rb) * (w + 1)) / MKW;
    const int pb = (Up * ci) / cn, pe = (Up * (ci + 1)) / cn;
    const int NWP = MKW - 1;                       // the last warp computes the routing instead
    S.bs_wbeg[1][w] = w < NWP ? pb + ((pe - pb) * w) / NWP : pe;
    S.bs_wend[1][w] = w < NWP ? pb + ((pe - pb) * (w + 1)) / NWP : pe;
}
DEV void bs_plan_warp(int bi, int NS, int nb, int KSB, int nsm, int cta, int w) {
    const int band = bs_band_of(nb, nsm, cta);
    const int c0 = (band * nsm) / nb, c1 = ((band + 1) * nsm) / nb;
    const int ci = cta - c0, cn = c1 - c0;
    const int UB = NS * KSB;
    const int cb = (UB * ci) / cn, ce = (UB * (ci + 1)) / cn;
    const int len = ce - cb;
    S.bs_band[bi] = band;
    S.bs_wbeg[bi][w] = cb + (len * w) / MKW;
    S.bs_wend[bi][w] = cb + (len * (w + 1)) / MKW;
}

// ------------------------------- weight ring: issue (lane 0 of each warp) -------------------------------
// Each phase is a sequence of segments (contiguous runs of units in global memory: a slab's band for the
// band-split phases, one band of an item for the slab-complete phases); slots take <= 4 units of a segment.
NOINL bool next_segment(const MKP& P, int warp, int which = 0) {
    auto& W = which ? S.pwi[warp] : S.wi[warp];
    for (;;) {
        const int ph = W.ph;
        if (ph >= (P.mode == 1 ? 1 : 6)) return false;
        if ((ph == 3 || ph == 4) && !S.routes_ready) return false;
        if (ph == 0 || ph == 2 || ph == 5) {
            const int bi = ph == 0 ? 0 : ph == 2 ? 1 : 2;
            const int KSB = S.misc[4 + (bi == 2)], KS = bi == 2 ? 256 : 512;
            if (W.a < 0) {
                if (bi == 1) { W.sub = 0; W.a = S.rt_wbeg[warp]; W.b = S.rt_wend[warp] - W.a; }
                else { W.a = S.bs_wbeg[bi][warp]; W.b = S.bs_wend[bi][warp] - W.a; }
            }
            if (bi == 1 && W.b <= 0 && W.sub == 0) { W.sub = 1; W.a = S.bs_wbeg[1][warp]; W.b = S.bs_wend[1][warp] - W.a; }
            if (W.b > 0) {
                const int u = W.a, s = u / KSB, j = u - s * KSB;
                const int n = min(KSB - j, W.b);
                const uint8_t* wp = bi == 0 ? P.qkv_p : bi == 1 ? P.pr_p : P.un_p;
                W.base = wp + ((size_t)s * KS + (size_t)S.bs_band[bi] * KSB + j) * 512;
                W.left = n; W.ub = 512;
                W.a = u + n; W.b -= n;
                return true;
            }
        } else {
            const int si = ph == 1 ? 0 : ph == 3 ? 1 : 2;
            const int UPB = ph == 1 ? 64 : 16, NBSC = ph == 1 ? 1 : 4;
            const int s0 = S.sc_s0[si], s1 = S.sc_s1[si];
            const int nrounds = s1 > s0 ? (s1 - s0 + 15) / 16 : 0;
            if (W.a < 0) { W.a = 0; W.b = 0; }
            if (W.a < nrounds) {
                SCItem it = sc_item(s0, s1, W.a, warp, UPB);
                const int band = W.b;
                if (ph == 1) {
                    W.base = P.o_p + ((size_t)it.slab * 64 + it.ub) * 512; W.ub = 512;
                } else {
                    const int NSLE = ph == 3 ? 512 : 256;
                    const int a = it.slab / NSLE, sl = it.slab - a * NSLE;
                    const int e = S.R.active[a];
                    W.base = (ph == 3 ? P.w13p : P.w2p) + ((((size_t)e * 4 + band) * NSLE + sl) * 16 + it.ub) * QB; W.ub = QB;
                }
                W.left = it.ue - it.ub;
                if (++W.b == NBSC) { W.b = 0; W.a++; }
                return true;
            }
        }
        W.ph = ph + 1; W.a = -1;
    }
}
DEV void issue_next(const MKP& P, int warp) {
    auto& W = S.wi[warp];
    if (W.left <= 0 && !next_segment(P, warp)) return;
    const int n = min(4, W.left);
    const int seq = W.seq, slot = seq % RS;
    const uint32_t bytes = (uint32_t)(n * W.ub);
    const uint32_t bar = smem_u32(&S.mbar[warp * RS + slot]);
    mbar_expect_tx(bar, bytes);
    bulk_g2s_ef(smem_u32(smem_dyn + (warp * RS + slot) * SLOTB), W.base, bytes, bar);
    W.base += bytes; W.left -= n; W.seq = seq + 1;
    S.tma_bytes[warp] = S.tma_bytes[warp] + bytes;
}

// ---- prefetch engine (warp MKW): streams each consumer warp's future weights into L2, WPW bytes ahead of its ring
constexpr long long WPW = 12288;
NOINL void engine_critical(const MKP& P) {
    // latency-critical data into L2 first: inputs, small vectors, and (sliding layers) the attention window
    const int lane = threadIdx.x & 31, cta = blockIdx.x, nsm = P.nsm;
    const int T = P.T;
    auto pf_range = [&](const void* p, long bytes, int part, int nparts) {
        const char* c = (const char*)p;
        const long nl = (bytes + 127) / 128;
        const long l0 = nl * part / nparts, l1 = nl * (part + 1) / nparts;
        for (long l = l0 + lane; l < l1; l += 32) pf_l2(c + l * 128);
    };
    pf_range(P.s, (long)T * 32768, cta, nsm);
    pf_range(P.a1, 32768, cta, nsm); pf_range(P.b1, 32768, cta, nsm); pf_range(P.a2, 32768, cta, nsm); pf_range(P.b2, 32768, cta, nsm);
    pf_range(P.g_preffn, 32768, cta, nsm); pf_range(P.g_postffn, 32768, cta, nsm); pf_range(P.g_next, 32768, cta, nsm);
    pf_range(P.g_preexp, 16384, cta, nsm); pf_range(P.post_w, 16384, cta, nsm);
    if (cta == 0) { pf_range(P.router_bias, 1024, 0, 1); pf_range(P.seq_lens, 128, 0, 1); pf_range(P.positions, 256, 0, 1); pf_range(P.cache_loc, 256, 0, 1); }
    if (P.window && P.mode != 2) {
        // sliding window rows of every request: page-table entries, then the K and V rows (128 B each)
        for (int b = 0; b < P.B; b++) {
            const int seq = P.seq_lens[b];
            const int kv0 = max(0, seq - P.window + 1), n = seq - kv0;
            const int* pt = P.page_table + (size_t)b * P.maxp;
            for (int i = cta * 32 + lane; i < n; i += nsm * 32) {
                const int kp = kv0 + i;
                const int pg = pt[kp >> P.lgps];
                const size_t row = ((size_t)pg << P.lgps) + (kp & (P.ps - 1));
                pf_l2(P.kc + row * 128); pf_l2(P.vc + row * 128);
            }
        }
    }
}
NOINL void engine_loop(const MKP& P) {
    const int lane = threadIdx.x & 31;
    const int limit = P.mode == 1 ? 1 : 6;
    for (int w = lane; w < MKW; w += 32) { S.pf_bytes[w] = 0; }
    __syncwarp();
    long spins = 0;
    for (;;) {
        bool any = false, all_done = true;
        for (int w = 0; w < MKW; w++) {
            auto& W = S.pwi[w];
            int done = 0;
            const uint8_t* base = nullptr; uint32_t bytes = 0;
            if (lane == 0) {
                const long long tma = S.tma_bytes[w];
                for (int guard = 0; guard < 64; guard++) {
                    if (W.ph >= limit) { done = 1; break; }
                    if (W.left <= 0 && !next_segment(P, w, 1)) { if (W.ph >= limit) done = 1; break; }
                    const long long pf = S.pf_bytes[w];
                    if (pf < tma) {
                        // behind the ring: skip without prefetching
                        const long long need = (tma - pf + W.ub - 1) / W.ub;
                        const int n = (int)min((long long)W.left, need);
                        W.base += (size_t)n * W.ub; W.left -= n; S.pf_bytes[w] = pf + (long long)n * W.ub;
                        continue;
                    }
                    if (pf >= tma + WPW) break;
                    const int room = (int)((tma + WPW - pf + W.ub - 1) / W.ub);
                    const int n = min(W.left, min(room, 32));
                    bytes = (uint32_t)(n * W.ub);
                    base = W.base;
                    W.base += bytes; W.left -= n; S.pf_bytes[w] = pf + bytes;
                    break;
                }
            }
            done = __shfl_sync(0xffffffffu, done, 0);
            bytes = __shfl_sync(0xffffffffu, bytes, 0);
            base = (const uint8_t*)__shfl_sync(0xffffffffu, (unsigned long long)base, 0);
            if (!done) all_done = false;
            if (bytes) {
                any = true;
                for (uint32_t off = lane * 128; off < bytes; off += 32 * 128) pf_l2(base + off);
            }
        }
        if (all_done) break;
        if (!any) { __nanosleep(200); if (++spins > (1L << 22)) break; }
    }
}
NOINL void top_up(int warp, int lane, const MKP& P) {
    if (lane == 0) {
        for (int i = 0; i < RS && S.wi[warp].seq < S.con[warp] + RS; i++) {
            const int before = S.wi[warp].seq;
            issue_next(P, warp);
            if (S.wi[warp].seq == before) break;
        }
    }
    __syncwarp();
}
DEV const unsigned char* slot_wait(int con, int warp) {
    const int slot = con % RS;
    mbar_wait(smem_u32(&S.mbar[warp * RS + slot]), (uint32_t)((con / RS) & 1));
    return smem_dyn + (warp * RS + slot) * SLOTB;
}
DEV void slot_release(int& con, int warp, int lane, const MKP& P) {
    __syncwarp();
    con++;
    if (lane == 0 && S.wi[warp].seq < con + RS) issue_next(P, warp);
}

// x staging: rows [0, TR) of src (row stride ld) columns [c0, c0 + KBx) -> scratch rows of stride KBx*2+32
// x staging with cp.async (LSU path: does not queue behind the TMA weight copies)
DEV void stage_x_issue(const __nv_bfloat16* src, int ld, int c0, int KBx, int TR) {
    unsigned char* scr = smem_dyn + RING_B;
    const int cpr = KBx >> 3;              // 16-byte chunks per row
    const int n = TR * cpr;
    for (int i = threadIdx.x; i < n; i += 512) {
        const int r = i / cpr, c = i - r * cpr;
        cp_async16(smem_u32(scr + (size_t)r * (KBx * 2 + 32) + c * 16), src + (size_t)r * ld + c0 + c * 8);
    }
    cp_commit();
}
DEV void stage_x_wait() { cp_wait<0>(); csync(); }
NOINL void stage_x(const __nv_bfloat16* src, int ld, int c0, int KBx, int TR) {
    stage_x_issue(src, ld, c0, KBx, TR);
    stage_x_wait();
}

// ------------------------------- dense band-split phase -------------------------------
// last contributor of a slab: epilogue (bi 1: pooler pmom + pg; bi 2: unpooler boundary-2 moments)
NOINL void bs_epilogue(const MKP& P, int bi, int slab) {
    const int lane = threadIdx.x & 31, rr16 = lane & 15;
    const int T = P.T;
    const int k = slab * 16 + rr16;
    if (bi == 1) {
        if (slab * 16 >= 4096) return;
        const float g = P.g_preexp[k];
        const int pk = qperm(k);
        for (int t0 = 0; t0 < T; t0 += 2) {
            int t = t0 + (lane >> 4);
            float v = t < T ? ld_cg(P.p + (size_t)t * 4096 + k) : 0.f;
            float sq = v * v;
            sq += __shfl_xor_sync(0xffffffffu, sq, 1); sq += __shfl_xor_sync(0xffffffffu, sq, 2);
            sq += __shfl_xor_sync(0xffffffffu, sq, 4); sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            if (t < T) {
                if (rr16 == 0) red_add(P.pmom + t, sq);
                P.pg[(size_t)t * 4096 + pk] = __float2bfloat16(v * g);
            }
        }
    } else {
        const float gf = P.g_postffn[k], al1 = P.a1[k], be1 = P.b1[k], al2 = P.a2[k], be2 = P.b2[k];
        for (int t0 = 0; t0 < T; t0 += 2) {
            int t = t0 + (lane >> 4);
            float m0 = 0.f, m2 = 0.f, m3 = 0.f;
            if (t < T) {
                float fv = ld_cg(P.f + (size_t)t * P.nf + k) * gf;
                float s1 = al1 * P.s[(size_t)t * 8192 + k] + be1 * P.a[(size_t)t * 8192 + k] * S.tokf[0][t];
                float as = al2 * s1, bf = be2 * fv;
                m0 = fv * fv; m2 = as * bf; m3 = bf * bf;
            }
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                m0 += __shfl_xor_sync(0xffffffffu, m0, o); m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
            }
            if (t < T && rr16 == 0) { red_add(P.mom2 + t * 4 + 0, m0); red_add(P.mom2 + t * 4 + 2, m2); red_add(P.mom2 + t * 4 + 3, m3); }
        }
    }
}

template <int NT>
NOINL void bs_flush(const MKP& P, int bi, float (&acc)[NT][4], int slab, int nk) {
    const int lane = threadIdx.x & 31;
    const int T = P.T;
    float* out0 = bi == 0 ? P.qkv : bi == 1 ? P.p : P.f;
    const int N0 = bi == 0 ? 2304 : bi == 1 ? 4096 : P.nf;
    const int r = lane >> 2, cc = (lane & 3) * 2;
    const int row = slab * 16 + r;
    float* o; int ld, rr;
    if (row < N0) { o = out0; ld = N0; rr = row; } else { o = P.logits; ld = 256; rr = (row - N0) & 255; }
    #pragma unroll
    for (int t = 0; t < NT; t++) {
        int n = t * 8 + cc;
        if (n < T) { red_add(o + (size_t)n * ld + rr, acc[t][0]); red_add(o + (size_t)n * ld + rr + 8, acc[t][2]); }
        if (n + 1 < T) { red_add(o + (size_t)(n + 1) * ld + rr, acc[t][1]); red_add(o + (size_t)(n + 1) * ld + rr + 8, acc[t][3]); }
    }
    return;
    fence_ar();
    __syncwarp();
    unsigned old = 0;
    if (lane == 0) old = atomicAdd(P.slab_ctr + (bi == 1 ? 0 : 288) + slab, (unsigned)nk);
    old = __shfl_sync(0xffffffffu, old, 0);
    if (old + nk != (unsigned)(bi == 2 ? 256 : 512)) return;
    fence_ar();
    bs_epilogue(P, bi, slab);
}


// routing by one warp, as soon as every CTA's router rows are in (runs during the pooler phase)
NOINL void route_warp(const MKP& P) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, cta = blockIdx.x;
    const int T = P.T;
    if (lane == 0) {
        unsigned v;
        long spins = 0;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.logit_ctr) : "memory");
        while (v < (unsigned)P.nsm) {
            __nanosleep(128);
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.logit_ctr) : "memory");
            if (++spins > (1L << 24)) __trap();
        }
        fence_ar();
    }
    __syncwarp();
    if (P.dbg && lane == 0) P.dbg[((size_t)cta * 32 + 13) * 2] = gtimer();
    if (T > 4) {
        // distributed: CTA t routes token t, publishes ids / weights, every CTA collects them
        if (cta < T) {
            const int t = cta;
            float scv[8];
            unsigned key[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const int e = k * 32 + lane;
                const float l = ld_cg(P.logits + (size_t)t * 256 + e) * 0.1767766952966369f;
                scv[k] = 1.f / (1.f + __expf(-l));
                const unsigned u = __float_as_uint(scv[k] + P.router_bias[e]);
                const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
                key[k] = (o & 0xFFFFFF00u) | (unsigned)(255 - e);
            }
            float tot = 0.f, my_s = 0.f; int my_e = 0;
            #pragma unroll
            for (int rr = 0; rr < 8; rr++) {
                unsigned m = max(max(max(key[0], key[1]), max(key[2], key[3])), max(max(key[4], key[5]), max(key[6], key[7])));
                m = __reduce_max_sync(0xffffffffu, m);
                const int be = 255 - (int)(m & 0xFFu);
                float sv = 0.f;
                #pragma unroll
                for (int k = 0; k < 8; k++) if (k * 32 + lane == be) { sv = scv[k]; key[k] = 0u; }
                sv = __shfl_sync(0xffffffffu, sv, be & 31);
                if (lane == rr) { my_s = sv; my_e = be; }
                tot += sv;
            }
            if (lane < 8) { P.ids[t * 8 + lane] = my_e; P.rwts[t * 8 + lane] = my_s / (tot + 1e-15f); }
            __syncwarp();
            if (lane == 0) { fence_ar(); atomicAdd(P.route_ctr, 1u); }
        }
        if (lane == 0) {
            unsigned v;
            long spins = 0;
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.route_ctr) : "memory");
            while (v < (unsigned)T) {
                __nanosleep(64);
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.route_ctr) : "memory");
                if (++spins > (1L << 24)) __trap();
            }
            fence_ar();
        }
        __syncwarp();
        for (int i = lane; i < T * 8; i += 32) {
            int idv;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idv) : "l"(P.ids + i));
            S.ids[i] = idv;
            S.wts[i] = ld_cg(P.rwts + i);
        }
    } else {
    // stage logits [T][256] and the bias in shared memory (scratch past the expert-phase partials is free here)
    float* lg = (float*)(smem_dyn + RING_B + 67584);      // T*256 floats (<= 32 KB), past the x staging
    float* bias = lg + 32 * 256;
    for (int i = lane; i < T * 64; i += 32) *(float4*)(lg + i * 4) = ld_cg4(P.logits + i * 4);
    for (int i = lane; i < 64; i += 32) *(float4*)(bias + i * 4) = *(const float4*)(P.router_bias + i * 4);
    __syncwarp();
    if (P.dbg && lane == 0) P.dbg[((size_t)cta * 32 + 11) * 2] = gtimer();
    // two tokens at a time: half-warp h handles token t0 + h, lane l16 holds experts l16 + 16k (k < 16)
    const int h = lane >> 4, l16 = lane & 15;
    const unsigned hmask = h ? 0xFFFF0000u : 0x0000FFFFu;
    for (int t0 = 0; t0 < T; t0 += 2) {
        const int t = t0 + h;
        const bool valid = t < T;
        float scv[16];
        unsigned key[16];
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            const int e = k * 16 + l16;
            const float l = (valid ? lg[t * 256 + e] : 0.f) * 0.1767766952966369f;
            scv[k] = 1.f / (1.f + __expf(-l));
            const unsigned u = __float_as_uint(scv[k] + bias[e]);
            const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            key[k] = (o & 0xFFFFFF00u) | (unsigned)(255 - e);
        }
        float tot = 0.f, my_s = 0.f; int my_e = 0;
        #pragma unroll
        for (int rr = 0; rr < 8; rr++) {
            unsigned m = key[0];
            #pragma unroll
            for (int k = 1; k < 16; k++) m = max(m, key[k]);
            m = __reduce_max_sync(hmask, m);
            const int be = 255 - (int)(m & 0xFFu);
            float sv = 0.f;
            #pragma unroll
            for (int k = 0; k < 16; k++) if (k * 16 + l16 == be) { sv = scv[k]; key[k] = 0u; }
            sv = __shfl_sync(hmask, sv, (h << 4) | (be & 15));
            if (l16 == rr) { my_s = sv; my_e = be; }
            tot += sv;
        }
        if (valid && l16 < 8) {
            S.ids[t * 8 + l16] = my_e;
            S.wts[t * 8 + l16] = my_s / (tot + 1e-15f);
            if (cta == 0) P.ids[t * 8 + l16] = my_e;
        }
    }
    }
    __syncwarp();
    if (P.dbg && lane == 0) P.dbg[((size_t)cta * 32 + 11) * 2 + 1] = gtimer();
    // deterministic route table (by expert, then route index) with one warp
    const int n = T * 8, ls = P.local_start[0];
    const unsigned lt = (1u << lane) - 1;
    S.wcnt[0][lane] = 0;
    for (int k = lane; k < MAXR; k += 32) S.R.inv[k] = -1;
    __syncwarp();
    for (int r = 0; r * 32 < n; r++) {
        const int i = r * 32 + lane;
        const int e = i < n ? ((S.ids[i] - ls) % 256 + 256) % 256 : 255;
        const unsigned mm = __match_any_sync(0xffffffffu, e);
        if (e < NEXP && __popc(mm & lt) == 0) S.wcnt[0][e] += __popc(mm);
        __syncwarp();
    }
    const int cnt = S.wcnt[0][lane];
    int inc = cnt;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    S.R.count[lane] = cnt;
    S.R.start[lane] = inc - cnt;
    S.wcnt[1][lane] = inc - cnt;          // running offsets
    const unsigned act = __ballot_sync(0xffffffffu, cnt > 0);
    if (cnt > 0) S.R.active[__popc(act & lt)] = lane;
    if (lane == 0) S.R.n_active = __popc(act);
    if (lane == 31) S.R.nr = inc;
    __syncwarp();
    for (int r = 0; r * 32 < n; r++) {
        const int i = r * 32 + lane;
        const int e = i < n ? ((S.ids[i] - ls) % 256 + 256) % 256 : 255;
        const unsigned mm = __match_any_sync(0xffffffffu, e);
        if (e < NEXP) {
            const int pos = S.wcnt[1][e] + __popc(mm & lt);
            S.R.rt[pos] = i;
            S.R.inv[i] = pos;
        }
        __syncwarp();
        if (e < NEXP && __popc(mm & lt) == 0) S.wcnt[1][e] += __popc(mm);
        __syncwarp();
    }
    if (lane == 0) {
        const int A = S.R.n_active, nsm = P.nsm;
        S.sc_s0[1] = (A * 512 * cta) / nsm; S.sc_s1[1] = (A * 512 * (cta + 1)) / nsm;
        S.sc_s0[2] = (A * 256 * cta) / nsm; S.sc_s1[2] = (A * 256 * (cta + 1)) / nsm;
        __threadfence_block();
        S.routes_ready = 1;
        if (P.dbg) P.dbg[((size_t)cta * 32 + 13) * 2 + 1] = gtimer();
    }
    __syncwarp();
}

template <int NT>
NOINL void phase_bs(const MKP& P, int bi) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int T = P.T, TR = T < NT * 8 ? T : NT * 8;
    const int KBx = bi == 2 ? P.KBu : P.KB, KSBx = KBx >> 4;
    const int band = S.bs_band[bi];
    const int wbeg = S.bs_wbeg[bi][warp], wend = S.bs_wend[bi][warp];
    const __nv_bfloat16* xsrc = bi == 0 ? P.x : bi == 1 ? P.h : P.moe;
    if (bi != 0) stage_x(xsrc, bi == 2 ? 4096 : 8192, band * KBx, KBx, TR);
    DBGT(16 + bi, 0);
    const int rstride = KBx * 2 + 32;
    const int tok = lane >> 2;
    const unsigned char* xb = smem_dyn + RING_B + (size_t)tok * rstride + (lane & 3) * 8;
    int con = S.con[warp];
    auto run_range = [&](int ub, int ue) {
        for (int u = ub; u < ue;) {
            const int s = u / KSBx, j0 = u - s * KSBx;
            const int segn = min(KSBx - j0, ue - u);
            float acc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            for (int d = 0; d < segn; d += 4) {
                const unsigned char* sp = slot_wait(con, warp) + lane * 16;
                const int n = min(4, segn - d);
                const unsigned char* xj = xb + (size_t)(j0 + d) * 32;
                for (int uu = 0; uu < n; uu++) {
                    uint4 a = *(const uint4*)(sp + uu * 512);
                    #pragma unroll
                    for (int t = 0; t < NT; t++) {
                        uint32_t b0 = 0, b1 = 0;
                        if (t * 8 + tok < T) { uint2 bb = *(const uint2*)(xj + (size_t)t * 8 * rstride + uu * 32); b0 = bb.x; b1 = bb.y; }
                        mma16816(acc[t], a, b0, b1);
                    }
                }
                slot_release(con, warp, lane, P);
            }
            bs_flush<NT>(P, bi, acc, s, segn);
            u += segn;
        }
    };
    if (bi == 1) {
        run_range(S.rt_wbeg[warp], S.rt_wend[warp]);
        if (lane == 0 && P.dbg && warp == 0) P.dbg[((size_t)blockIdx.x * 32 + 19) * 2] = gtimer();
        // router rows of this warp done: the last warp of the CTA publishes the CTA's logit contributions
        __syncwarp();
        if (lane == 0) {
            int old;
            asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;" : "=r"(old) : "r"(smem_u32(&S.rt_done)) : "memory");
            if (old == MKW - 1) { fence_ar(); atomicAdd(P.logit_ctr, 1u); if (P.dbg) P.dbg[((size_t)blockIdx.x * 32 + 12) * 2] = gtimer(); }
        }
        if (warp == MKW - 1) route_warp(P);
        run_range(S.bs_wbeg[1][warp], S.bs_wend[1][warp]);
    } else {
        run_range(wbeg, wend);
    }
    if (lane == 0 && P.dbg && warp == 0) P.dbg[((size_t)blockIdx.x * 32 + 16 + bi) * 2 + 1] = gtimer();
    S.con[warp] = con;
}

// ------------------------------- attention (L = 1): warps 0-3 of CTAs < G -------------------------------
NOINL void attn_combine(const MKP& P, int b, int N, int G, int vf, int vl) {
    // thread (head = tid/8, dims d0..d0+7); partials of contributors v in [vf, vl] (nonempty only)
    const int tid = threadIdx.x;
    float* wsm = (float*)(smem_dyn + RING_B + 32768);       // [contrib][16] weights, then [16] totals
    const long Nl = N;
    const int nc = vl - vf + 1;
    // pass 1: m and l of all contributors (independent loads)
    for (int i = tid; i < nc * 16; i += 128) {
        int v = vf + i / 16, hh = i % 16;
        bool ne = (Nl * v) / G < (Nl * (v + 1)) / G;
        float2 ml = ne ? ld_cg2(P.part_ml + (((size_t)b * G + v) * 16 + hh) * 2) : make_float2(-INFINITY, 0.f);
        wsm[i * 2] = ml.x; wsm[i * 2 + 1] = ml.y;
    }
    named_sync(1, 128);
    const int head = tid >> 3, d0 = (tid & 7) * 8;
    float M = -INFINITY;
    for (int c = 0; c < nc; c++) M = fmaxf(M, wsm[(c * 16 + head) * 2]);
    float l = 0.f, accv[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) accv[k] = 0.f;
    #pragma unroll 4
    for (int c = 0; c < nc; c++) {
        float m = wsm[(c * 16 + head) * 2];
        if (m == -INFINITY) continue;
        float w = exp2f(m - M);
        l += wsm[(c * 16 + head) * 2 + 1] * w;
        const float* po = P.part_o + (((size_t)b * G + vf + c) * 16 + head) * 64 + d0;
        float4 o0 = ld_cg4(po), o1 = ld_cg4(po + 4);
        accv[0] += o0.x * w; accv[1] += o0.y * w; accv[2] += o0.z * w; accv[3] += o0.w * w;
        accv[4] += o1.x * w; accv[5] += o1.y * w; accv[6] += o1.z * w; accv[7] += o1.w * w;
    }
    float inv = 1.f / l, ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) { accv[k] *= inv; ss += accv[k] * accv[k]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float* gt = P.qkv + (size_t)b * 2304 + 1280 + head * 64 + d0;
    __align__(16) __nv_bfloat16 ov[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) ov[k] = __float2bfloat16(accv[k] * rr / (1.f + __expf(-gt[k])));
    *(uint4*)(P.og + (size_t)b * 1024 + head * 64 + d0) = *(uint4*)ov;
}

NOINL void phase_attn(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    const int G = P.G, B = P.B;
    unsigned char* scr = smem_dyn + RING_B;
    if (warp == 0) {
        int carry = 0;
        for (int b0 = 0; b0 < B; b0 += 32) {
            int b = b0 + lane, nb = 0;
            if (b < B) {
                int seq = P.seq_lens[b], e = seq + 1, a0 = P.window ? max(0, seq - P.window + 1) : 0;
                nb = (e - a0 + BK - 1) / BK;
            }
            int inc = nb;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
            if (b < B) S.boff[b] = carry + inc - nb;
            carry += __shfl_sync(0xffffffffu, inc, 31);
        }
        if (lane == 0) S.boff[B] = carry;
    }
    named_sync(1, 128);
    const int N = S.boff[B];
    const int cbeg = (int)((long)N * cta / G), cend = (int)((long)N * (cta + 1) / G);
    unsigned char* ws = scr + (size_t)warp * WARP_SMEM;
    unsigned char* kst = ws;
    unsigned char* vst = ws + ASTG * BK * KROW;
    unsigned char* vh = ws + 2 * ASTG * BK * KROW;
    const int g = lane >> 2, q4 = lane & 3;
    const float kscale = P.k_scale[0], vscale = P.v_scale[0];
    const float sl2 = P.scale_log2 * kscale;
    int b = 0;
    while (b < B && S.boff[b + 1] <= cbeg) ++b;
    for (int pos = cbeg; pos < cend; ++b) {
        const int seg_end = min(cend, S.boff[b + 1]);
        const int seq = P.seq_lens[b];
        const int kv_end = seq + 1;
        const int kv0 = P.window ? max(0, seq - P.window + 1) : 0;
        const int blk0 = pos - S.boff[b];
        const int nseg = seg_end - pos;
        const bool has_new = seg_end == S.boff[b + 1];
        {
            const float* row = P.qkv + (size_t)b * 2304;
            float sn = 0.f, cs = 1.f;
            if (P.rope) sincosf((float)P.positions[b] * P.inv_freq[lane], &sn, &cs);
            for (int i = 0; i < 4; i++) {
                int hh = warp * 4 + i;
                float2 v = *(const float2*)(row + hh * 64 + 2 * lane);
                float rr = rsqrtf(warp_sum(v.x * v.x + v.y * v.y) * (1.f / 64.f) + 1e-5f);
                v.x *= rr; v.y *= rr;
                if (P.rope) { float e0 = v.x * cs - v.y * sn, o0 = v.x * sn + v.y * cs; v.x = e0; v.y = o0; }
                __nv_fp8x2_e4m3 q2(v);
                *(__nv_fp8x2_e4m3*)(S.q8 + hh * 64 + 2 * lane) = q2;
            }
            if (has_new && warp < 2) {
                for (int hk = 0; hk < 2; hk++) {
                    float2 v = *(const float2*)(row + 1024 + warp * 128 + hk * 64 + 2 * lane);
                    if (warp == 0) {
                        float rr = rsqrtf(warp_sum(v.x * v.x + v.y * v.y) * (1.f / 64.f) + 1e-5f);
                        v.x *= rr; v.y *= rr;
                        if (P.rope) { float e0 = v.x * cs - v.y * sn, o0 = v.x * sn + v.y * cs; v.x = e0; v.y = o0; }
                        v.x /= kscale; v.y /= kscale;
                    } else {
                        v.x /= vscale; v.y /= vscale;
                    }
                    __nv_fp8x2_e4m3 c2(v);
                    *(__nv_fp8x2_e4m3*)(S.kvn + warp * 128 + hk * 64 + 2 * lane) = c2;
                    uint8_t* dst = (warp == 0 ? P.kc : P.vc) + ((size_t)P.cache_loc[b] * 2 + hk) * 64 + 2 * lane;
                    *(__nv_fp8x2_e4m3*)dst = c2;
                }
            }
        }
        named_sync(1, 128);
        uint32_t qb[2][2][2];
        #pragma unroll
        for (int hk = 0; hk < 2; hk++)
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                const uint8_t* rq = S.q8 + (8 * hk + g) * 64 + kc * 32 + q4 * 4;
                qb[hk][kc][0] = *(const uint32_t*)rq;
                qb[hk][kc][1] = *(const uint32_t*)(rq + 16);
            }
        float m_run[2][2], l_run[2][2];
        float o[2][4][4];
        #pragma unroll
        for (int hk = 0; hk < 2; hk++) {
            m_run[hk][0] = m_run[hk][1] = -INFINITY; l_run[hk][0] = l_run[hk][1] = 0.f;
            #pragma unroll
            for (int md = 0; md < 4; md++) o[hk][md][0] = o[hk][md][1] = o[hk][md][2] = o[hk][md][3] = 0.f;
        }
        const int nblk = nseg > warp ? (nseg - warp + NWA - 1) / NWA : 0;
        const int* ptab = P.page_table + (size_t)b * P.maxp;
        const int newkey = kv_end - 1;
        auto pt_load = [&](int blk) {
            int kp = kv0 + (blk0 + blk * NWA + warp) * BK + lane;
            int pgv = 0;
            if (blk < nblk && kp < kv_end) pgv = __ldg(ptab + (kp >> P.lgps));
            return pgv;
        };
        auto load_block = [&](int blk, int stage, int pgv) {
            int kb0 = kv0 + (blk0 + blk * NWA + warp) * BK;
            int rowi = (pgv << P.lgps) + ((kb0 + lane) & (P.ps - 1));
            #pragma unroll
            for (int i = 0; i < BK / 4; i++) {
                int key = 4 * i + (lane >> 3);
                int rk = __shfl_sync(0xffffffffu, rowi, key);
                int ch = lane & 7;
                if (kb0 + key < kv_end) {
                    cp_async16(smem_u32(kst + (stage * BK + key) * KROW + ch * 16), P.kc + (size_t)rk * 128 + ch * 16);
                    cp_async16(smem_u32(vst + (stage * BK + key) * KROW + ch * 16), P.vc + (size_t)rk * 128 + ch * 16);
                }
            }
        };
        int pg_cur = pt_load(0);
        if (0 < nblk) load_block(0, 0, pg_cur);
        cp_commit();
        int pg_nxt = pt_load(1);
        #pragma unroll 1
        for (int blk = 0; blk < nblk; blk++) {
            const int stage = blk % ASTG;
            if (blk + 1 < nblk) load_block(blk + 1, (blk + 1) % ASTG, pg_nxt);
            cp_commit();
            pg_nxt = pt_load(blk + 2);
            cp_wait<ASTG - 1>();
            __syncwarp();
            unsigned char* ks_ = kst + stage * BK * KROW;
            unsigned char* vs_ = vst + stage * BK * KROW;
            const int kb0 = kv0 + (blk0 + blk * NWA + warp) * BK;
            const int nvalid = min(BK, kv_end - kb0);
            if (has_new && newkey >= kb0 && newkey < kb0 + BK) {
                int i = newkey - kb0;
                if (lane < 8) *(uint4*)(ks_ + i * KROW + lane * 16) = *(const uint4*)(S.kvn + lane * 16);
                else if (lane < 16) *(uint4*)(vs_ + i * KROW + (lane - 8) * 16) = *(const uint4*)(S.kvn + 128 + (lane - 8) * 16);
                __syncwarp();
            }
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                uint4 wv[4];
                #pragma unroll
                for (int it = 0; it < 4; it++) {
                    int i = (half * 4 + it) * 4 + (lane >> 3), ch = lane & 7;
                    wv[it] = i < nvalid ? *(const uint4*)(vs_ + i * KROW + ch * 16) : make_uint4(0, 0, 0, 0);
                }
                #pragma unroll
                for (int it = 0; it < 4; it++) {
                    int i = (half * 4 + it) * 4 + (lane >> 3), ch = lane & 7;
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
            __syncwarp();
            #pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                float s[2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
                    const unsigned char* kr = ks_ + (mt * 16 + g) * KROW + hk * 64 + q4 * 4;
                    #pragma unroll
                    for (int kc = 0; kc < 2; kc++) {
                        uint32_t a0 = *(const uint32_t*)(kr + kc * 32), a1 = *(const uint32_t*)(kr + 8 * KROW + kc * 32);
                        uint32_t a2 = *(const uint32_t*)(kr + kc * 32 + 16), a3 = *(const uint32_t*)(kr + 8 * KROW + kc * 32 + 16);
                        mma_fp8(s[mt], a0, a1, a2, a3, qb[hk][kc][0], qb[hk][kc][1]);
                    }
                }
                #pragma unroll
                for (int mt = 0; mt < 2; mt++)
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        int key = mt * 16 + g + ((e >> 1) << 3);
                        s[mt][e] = key < nvalid ? s[mt][e] * sl2 : -INFINITY;
                    }
                #pragma unroll
                for (int jj = 0; jj < 2; jj++) {
                    float mx = fmaxf(fmaxf(s[0][jj], s[0][2 + jj]), fmaxf(s[1][jj], s[1][2 + jj]));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
                    float m_new = fmaxf(m_run[hk][jj], mx);
                    float alpha = exp2f(m_run[hk][jj] - m_new);
                    float p0 = exp2f(s[0][jj] - m_new), p1 = exp2f(s[0][2 + jj] - m_new);
                    float p2 = exp2f(s[1][jj] - m_new), p3 = exp2f(s[1][2 + jj] - m_new);
                    s[0][jj] = p0; s[0][2 + jj] = p1; s[1][jj] = p2; s[1][2 + jj] = p3;
                    l_run[hk][jj] = l_run[hk][jj] * alpha + (p0 + p1 + p2 + p3);
                    m_run[hk][jj] = m_new;
                    #pragma unroll
                    for (int md = 0; md < 4; md++) { o[hk][md][jj] *= alpha; o[hk][md][2 + jj] *= alpha; }
                }
                #pragma unroll
                for (int ks2 = 0; ks2 < 2; ks2++) {
                    uint32_t b0 = movtrans(pack_h2(s[ks2][0], s[ks2][1]));
                    uint32_t b1 = movtrans(pack_h2(s[ks2][2], s[ks2][3]));
                    #pragma unroll
                    for (int md = 0; md < 4; md++) {
                        int mi = lane >> 3, rr = lane & 7;
                        int key = ks2 * 16 + (mi >> 1) * 8 + rr;
                        int dim = hk * 64 + md * 16 + (mi & 1) * 8;
                        uint32_t a0, a1, a2, a3;
                        ldsm_x4_trans(smem_u32(vh + key * VROW + dim * 2), a0, a1, a2, a3);
                        mma_f16(o[hk][md], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }
        cp_wait<0>();
        named_sync(1, 128);
        float* mo = (float*)scr;
        float* mml = (float*)(scr + NWA * 16 * 64 * 4);
        #pragma unroll
        for (int hk = 0; hk < 2; hk++) {
            #pragma unroll
            for (int jj = 0; jj < 2; jj++) {
                float lsum = l_run[hk][jj];
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                int head = 8 * hk + 2 * q4 + jj;
                #pragma unroll
                for (int md = 0; md < 4; md++) {
                    mo[(warp * 16 + head) * 64 + md * 16 + g] = o[hk][md][jj];
                    mo[(warp * 16 + head) * 64 + md * 16 + 8 + g] = o[hk][md][2 + jj];
                }
                if (g == 0) *(float2*)(mml + (warp * 16 + head) * 2) = make_float2(m_run[hk][jj], lsum);
            }
        }
        named_sync(1, 128);
        {
            int head = tid >> 3, d0 = (tid & 7) * 8;
            float M = -INFINITY;
            #pragma unroll
            for (int w = 0; w < NWA; w++) M = fmaxf(M, mml[(w * 16 + head) * 2]);
            float l = 0.f, accv[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) accv[k] = 0.f;
            #pragma unroll
            for (int w = 0; w < NWA; w++) {
                float m = mml[(w * 16 + head) * 2];
                float scl = m == -INFINITY ? 0.f : exp2f(m - M);
                l += mml[(w * 16 + head) * 2 + 1] * scl;
                #pragma unroll
                for (int k = 0; k < 8; k++) accv[k] += mo[(w * 16 + head) * 64 + d0 + k] * scl;
            }
            size_t slotp = (size_t)b * G + cta;
            float* po = P.part_o + (slotp * 16 + head) * 64 + d0;
            #pragma unroll
            for (int k = 0; k < 8; k += 4) *(float4*)(po + k) = make_float4(accv[k] * vscale, accv[k + 1] * vscale, accv[k + 2] * vscale, accv[k + 3] * vscale);
            if ((tid & 7) == 0) *(float2*)(P.part_ml + (slotp * 16 + head) * 2) = make_float2(M, l);
        }
        named_sync(1, 128);
        if (tid == 0) {
            long Nl = N;
            int vf = (int)(((long)G * (S.boff[b] + 1) + Nl - 1) / Nl) - 1;
            int vl = (int)(((long)G * S.boff[b + 1] + Nl - 1) / Nl) - 1;
            int cnt = 0;
            for (int v = vf; v <= vl; v++) cnt += (Nl * v) / G < (Nl * (v + 1)) / G;
            fence_ar();
            unsigned old = atomicAdd(P.batch_ctr + b, 1u);
            S.misc[0] = (old + 1 == (unsigned)cnt) ? 1 : 0;
            S.misc[1] = vf; S.misc[2] = vl;
            fence_ar();
        }
        named_sync(1, 128);
        if (S.misc[0]) attn_combine(P, b, N, G, S.misc[1], S.misc[2]);
        named_sync(1, 128);
        pos = seg_end;
    }
}

// ------------------------------- o: slab-complete, epilogue a + boundary-1 moments -------------------------------
template <int NT>
NOINL void phase_o(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int T = P.T, TR = T < NT * 8 ? T : NT * 8;
    DBGT(20, 0);
    stage_x(P.og, 1024, 0, 1024, TR);
    DBGT(20, 1);
    unsigned char* scr = smem_dyn + RING_B;
    const int rstride = 1024 * 2 + 32;
    float* part = (float*)(scr + XSTAGE_B);
    float* mpart = part + MKW * 16 * NT * 8;
    for (int i = tid; i < 16 * 32 * 4; i += 512) mpart[i] = 0.f;
    csync();
    const int tok = lane >> 2;
    const unsigned char* xb = scr + (size_t)tok * rstride + (lane & 3) * 8;
    const int s0 = S.sc_s0[0], s1 = S.sc_s1[0];
    const int nrounds = (s1 - s0 + 15) / 16;
    int con = S.con[warp];
    for (int r = 0; r < nrounds; r++) {
        SCItem it = sc_item(s0, s1, r, warp, 64);
        float acc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
        for (int m = 0; m < it.spb; m++) {
            const unsigned char* sp = slot_wait(con, warp) + lane * 16;
            const int u0 = it.ub + 4 * m, u1 = min(it.ue, u0 + 4);
            for (int u = u0; u < u1; u++) {
                uint4 a = *(const uint4*)(sp + (u - u0) * 512);
                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    uint32_t b0 = 0, b1 = 0;
                    if (t * 8 + tok < T) { uint2 bb = *(const uint2*)(xb + (size_t)t * 8 * rstride + u * 32); b0 = bb.x; b1 = bb.y; }
                    mma16816(acc[t], a, b0, b1);
                }
            }
            slot_release(con, warp, lane, P);
        }
        const bool split = it.np > 1;
        if (split) {
            #pragma unroll
            for (int t = 0; t < NT; t++) *(float4*)(part + ((size_t)warp * NT + t) * 128 + lane * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
        }
        const int nr_ = min(16, s1 - (s0 + 16 * r));
        if (nr_ < 16) named_sync(2, 512);
        if (it.p == 0) {
            for (int q = 1; q < it.np; q++) {
                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    float4 v = *(const float4*)(part + ((size_t)(warp + q) * NT + t) * 128 + lane * 4);
                    acc[t][0] += v.x; acc[t][1] += v.y; acc[t][2] += v.z; acc[t][3] += v.w;
                }
            }
            // transpose the 16 x (NT*8) slab result through this warp's own partial slot (never read by others)
            float* tile = part + (size_t)warp * NT * 128;
            {
                const int rr = lane >> 2, cc = (lane & 3) * 2;
                #pragma unroll
                for (int t = 0; t < NT; t++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int n = t * 8 + cc + e;
                        tile[n * 16 + rr] = acc[t][e];
                        tile[n * 16 + rr + 8] = acc[t][2 + e];
                    }
            }
            __syncwarp();
            const int sslot = it.slab - s0 - 16 * r;
            if (lane < T) {
                const int n = lane, c0 = it.slab * 16;
                float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
                #pragma unroll
                for (int q4 = 0; q4 < 4; q4++) {
                    const float4 v = *(const float4*)(tile + n * 16 + q4 * 4);
                    const float4 sv = *(const float4*)(P.s + (size_t)n * 8192 + c0 + q4 * 4);
                    const float4 al = *(const float4*)(P.a1 + c0 + q4 * 4), be = *(const float4*)(P.b1 + c0 + q4 * 4);
                    *(float4*)(P.a + (size_t)n * 8192 + c0 + q4 * 4) = v;
                    const float s0 = al.x * sv.x, s1 = al.y * sv.y, s2 = al.z * sv.z, s3 = al.w * sv.w;
                    const float b0 = be.x * v.x, b1 = be.y * v.y, b2 = be.z * v.z, b3 = be.w * v.w;
                    m0 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                    m1 += s0 * s0 + s1 * s1 + s2 * s2 + s3 * s3;
                    m2 += s0 * b0 + s1 * b1 + s2 * b2 + s3 * b3;
                    m3 += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
                }
                float* mp = mpart + ((size_t)sslot * 32 + n) * 4;
                mp[0] += m0; mp[1] += m1; mp[2] += m2; mp[3] += m3;
            }
        }
        if (nr_ < 16) named_sync(2, 512);
    }
    S.con[warp] = con;
    if (lane == 0 && P.dbg && warp == 0) P.dbg[((size_t)blockIdx.x * 32 + 21) * 2] = gtimer();
    csync();
    DBGT(21, 1);
    if (tid < T * 4) {
        int n = tid >> 2, c = tid & 3;
        float sacc = 0.f;
        for (int sl = 0; sl < 16; sl++) sacc += mpart[((size_t)sl * 32 + n) * 4 + c];
        red_add(P.mom1 + n * 4 + c, sacc);
    }
}

// ------------------------------- glue: h slices + boundary-2 m1 -------------------------------
NOINL void phase_h(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    const int T = P.T;
    if (tid < T) {
        float m0 = ld_cg(P.mom1 + tid * 4 + 0), m1 = ld_cg(P.mom1 + tid * 4 + 1), m2 = ld_cg(P.mom1 + tid * 4 + 2), m3 = ld_cg(P.mom1 + tid * 4 + 3);
        float rb = rsqrtf(m0 * (1.f / 8192.f) + 1e-8f);
        float rs = rsqrtf((m1 + 2.f * rb * m2 + rb * rb * m3) * (1.f / 8192.f) + 1e-5f);
        S.tokf[0][tid] = rb; S.tokf[1][tid] = rs;
    }
    csync();
    for (int sl = cta; sl < 128; sl += P.nsm) {
        const int k = sl * 64 + 2 * lane;
        const float2 al = *(const float2*)(P.a1 + k), be = *(const float2*)(P.b1 + k), gg = *(const float2*)(P.g_preffn + k), al2 = *(const float2*)(P.a2 + k);
        for (int t = warp; t < T; t += MKW) {
            float2 sv = *(const float2*)(P.s + (size_t)t * 8192 + k), av = *(const float2*)(P.a + (size_t)t * 8192 + k);
            float rb = S.tokf[0][t], rs = S.tokf[1][t];
            float s1x = al.x * sv.x + be.x * av.x * rb, s1y = al.y * sv.y + be.y * av.y * rb;
            *(__nv_bfloat162*)(P.h + (size_t)t * 8192 + k) = __floats2bfloat162_rn(s1x * rs * gg.x, s1y * rs * gg.y);
            float q1 = al2.x * s1x, q2 = al2.y * s1y;
            float m1 = warp_sum(q1 * q1 + q2 * q2);
            if (lane == 0) red_add(P.mom2 + t * 4 + 1, m1);
        }
    }
}

// ------------------------------- routing + route table + expert plans -------------------------------
NOINL void phase_route(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    const int T = P.T;
    if (T <= 4) {
        // activations of the up projection straight into shared memory: xsm[t][qperm(k)] = bf16(p * g), rs_pre from |p|^2
        __nv_bfloat16* xsm = (__nv_bfloat16*)(smem_dyn + RING_B + 32768);
        float* red = (float*)(smem_dyn + RING_B + 32768 + 4 * 8192);     // [16 warps][4]
        float ss[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = tid; i < 1024; i += 512) {            // 4 consecutive k per thread
            const int k = i * 4;
            const float4 g4 = *(const float4*)(P.g_preexp + k);
            const int pk = qperm(k);                        // k..k+3 stay contiguous under the permutation
            for (int t = 0; t < T; t++) {
                const float4 v = ld_cg4(P.p + (size_t)t * 4096 + k);
                ss[t] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                __align__(8) __nv_bfloat162 hv[2];
                hv[0] = __floats2bfloat162_rn(v.x * g4.x, v.y * g4.y);
                hv[1] = __floats2bfloat162_rn(v.z * g4.z, v.w * g4.w);
                *(uint2*)(xsm + t * 4096 + pk) = *(uint2*)hv;
            }
        }
        for (int t = 0; t < T; t++) { float v = warp_sum(ss[t]); if (lane == 0) red[warp * 4 + t] = v; }
        csync();
        if (tid < T) {
            float a = 0.f;
            for (int w = 0; w < MKW; w++) a += red[w * 4 + tid];
            S.tokf[2][tid] = rsqrtf(a * (1.f / 4096.f) + 1e-5f);
        }
    } else {
        // pre-expert activations bf16(p * g) for a 32-column slice, |p|^2 partials; published with a counter
        if (cta < 128) {
            for (int i = tid; i < T * 32; i += 512) {
                const int t = i >> 5, k = cta * 32 + (i & 31);
                const float v = ld_cg(P.p + (size_t)t * 4096 + k);
                P.pg[(size_t)t * 4096 + qperm(k)] = __float2bfloat16(v * P.g_preexp[k]);
                const float sq = warp_sum(v * v);
                if (lane == 0) red_add(P.pmom + t, sq);
            }
        }
        csync();
        if (tid == 0) { fence_ar(); atomicAdd(P.soft, 1u); }
    }
    csync();
    top_up(warp, lane, P);
    if (T > 4) {
        if (tid == 0) {
            unsigned v;
            long spins = 0;
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.soft) : "memory");
            while (v < (unsigned)P.nsm) {
                __nanosleep(64);
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(P.soft) : "memory");
                if (++spins > (1L << 24)) __trap();
            }
            fence_ar();
        }
        csync();
        if (tid < T) S.tokf[2][tid] = rsqrtf(ld_cg(P.pmom + tid) * (1.f / 4096.f) + 1e-5f);
        csync();
    }
}

// ------------------------------- expert phases (slab-complete) -------------------------------
template <int NTE, bool SMX = false>
DEV void moe_item(const MKP& P, int up, const SCItem& it, int e, int sl, int ne, int st, int& con, int warp, int lane, bool sync) {
    float* part = (float*)(smem_dyn + RING_B);
    const int r_ = lane >> 2, q = lane & 3;
    const __nv_bfloat16* xin = SMX ? (const __nv_bfloat16*)(smem_dyn + RING_B + 32768) : (up ? P.pg : P.inter);
    const __nv_bfloat16* brow[NTE];
    #pragma unroll
    for (int t = 0; t < NTE; t++) {
        int jj = t * 8 + r_;
        int row = 0;
        if (jj < ne) row = up ? (S.R.rt[st + jj] >> 3) : (st + jj);
        else row = up ? (S.R.rt[st] >> 3) : st;            // duplicate a valid row (results discarded)
        brow[t] = xin + (size_t)row * 4096 + q * 16;
    }
    float acc[NTE][4];
    #pragma unroll
    for (int t = 0; t < NTE; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    for (int band = 0; band < 4; band++) {
        for (int m = 0; m < it.spb; m++) {
            if (up && P.dbg) { int ii = band * it.spb + m; if (ii < 36) DBGW(ii + 2); }
            const unsigned char* sp = slot_wait(con, warp);
            const int u0 = it.ub + 4 * m, n = min(it.ue, u0 + 4) - u0;
            const int qbase = band * 16 + u0;
            #pragma unroll 1
            for (int u = 0; u < n; u++) {
                const unsigned char* pq = sp + u * QB;
                const int quad = qbase + u;
                uint4 bc[NTE][2];
                #pragma unroll
                for (int t = 0; t < NTE; t++) {
                    if (SMX) { bc[t][0] = *(const uint4*)(brow[t] + quad * 64); bc[t][1] = *(const uint4*)(brow[t] + quad * 64 + 8); }
                    else { bc[t][0] = ld_ca_v4(brow[t] + quad * 64); bc[t][1] = ld_ca_v4(brow[t] + quad * 64 + 8); }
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
                        const uint32_t b0 = jq == 0 ? bc[t][0].x : jq == 1 ? bc[t][0].z : jq == 2 ? bc[t][1].x : bc[t][1].z;
                        const uint32_t b1 = jq == 0 ? bc[t][0].y : jq == 1 ? bc[t][0].w : jq == 2 ? bc[t][1].y : bc[t][1].w;
                        mma16816r(acc[t], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            slot_release(con, warp, lane, P);
        }
    }
    const bool split = it.np > 1;
    if (split) {
        #pragma unroll
        for (int t = 0; t < NTE; t++) *(float4*)(part + ((size_t)warp * 4 + t) * 128 + lane * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
    }
    if (sync) named_sync(2, 512);
    if (it.p == 0) {
        for (int qq = 1; qq < it.np; qq++) {
            #pragma unroll
            for (int t = 0; t < NTE; t++) {
                float4 v = *(const float4*)(part + ((size_t)(warp + qq) * 4 + t) * 128 + lane * 4);
                acc[t][0] += v.x; acc[t][1] += v.y; acc[t][2] += v.z; acc[t][3] += v.w;
            }
        }
        const float gsc = (up ? P.gs13 : P.gs2)[e];
        #pragma unroll
        for (int t = 0; t < NTE; t++) {
            #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int jj = t * 8 + q * 2 + hh;
                const float v0 = acc[t][hh] * gsc, v1 = acc[t][2 + hh] * gsc;
                float ym = 0.f;
                if (jj < ne) {
                    const int crow = st + jj;
                    if (up) {
                        const float rsp = S.tokf[2][S.R.rt[crow] >> 3];
                        const float gt = v0 * rsp, uv = v1 * rsp;
                        P.inter[(size_t)crow * 4096 + qperm(sl * 8 + r_)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * uv);
                    } else {
                        const int c0 = sl * 16 + r_, c1 = c0 + 8;
                        P.y[(size_t)crow * 4096 + c0] = v0; P.y[(size_t)crow * 4096 + c1] = v1;
                        const float z0 = v0 * P.post_w[c0], z1 = v1 * P.post_w[c1];
                        ym = z0 * z0 + z1 * z1;
                    }
                }
                if (!up) {
                    ym += __shfl_xor_sync(0xffffffffu, ym, 4); ym += __shfl_xor_sync(0xffffffffu, ym, 8); ym += __shfl_xor_sync(0xffffffffu, ym, 16);
                    if (r_ == 0 && jj < ne) red_add(P.ymom + st + jj, ym);
                }
            }
        }
    }
    if (sync) named_sync(2, 512);
}

NOINL void phase_moe(const MKP& P, int up) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (up) DBGW(0);
    const int NSLE = up ? 512 : 256;
    const int si = up ? 1 : 2;
    const int s0 = S.sc_s0[si], s1 = S.sc_s1[si];
    const int nrounds = (s1 - s0 + 15) / 16;
    int con = S.con[warp];
    for (int rd = 0; rd < nrounds; rd++) {
        SCItem it = sc_item(s0, s1, rd, warp, 16);
        const int a = it.slab / NSLE, sl = it.slab - a * NSLE;
        const int e = S.R.active[a];
        const int ne = S.R.count[e], st = S.R.start[e];
        const int nt = (ne + 7) >> 3;
        const bool sync = min(16, s1 - (s0 + 16 * rd)) < 16;
        if (up && P.T <= 4) moe_item<1, true>(P, up, it, e, sl, ne, st, con, warp, lane, sync);
        else if (nt <= 1) moe_item<1>(P, up, it, e, sl, ne, st, con, warp, lane, sync);
        else if (nt == 2) moe_item<2>(P, up, it, e, sl, ne, st, con, warp, lane, sync);
        else if (nt == 3) moe_item<3>(P, up, it, e, sl, ne, st, con, warp, lane, sync);
        else moe_item<4>(P, up, it, e, sl, ne, st, con, warp, lane, sync);
    }
    if (up) DBGW(1);
    S.con[warp] = con;
}

// ------------------------------- moe vector slices -------------------------------
NOINL void phase_moevec(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    const int T = P.T;
    for (int sl = cta; sl < 64; sl += P.nsm) {
        const int k = sl * 64 + 2 * lane;
        const float2 pw = *(const float2*)(P.post_w + k);
        for (int t = warp; t < T; t += MKW) {
            float ax = 0.f, ay = 0.f;
            for (int s8 = 0; s8 < 8; s8++) {
                int row = S.R.inv[t * 8 + s8];
                if (row < 0) continue;
                float sc = S.wts[t * 8 + s8] * rsqrtf(ld_cg(P.ymom + row) * (1.f / 4096.f) + 1e-8f);
                float2 yv = ld_cg2(P.y + (size_t)row * 4096 + k);
                ax += yv.x * pw.x * sc; ay += yv.y * pw.y * sc;
            }
            *(__nv_bfloat162*)(P.moe + (size_t)t * 4096 + k) = __floats2bfloat162_rn(ax, ay);
        }
    }
}

// ------------------------------- outputs -------------------------------
// f moments over a column slice (T > 8: f is 8192 wide)
NOINL void phase_fmom(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    const int T = P.T;
    for (int sl = cta; sl < 128; sl += P.nsm) {
        const int k = sl * 64 + 2 * lane;
        const float2 al = *(const float2*)(P.a1 + k), be = *(const float2*)(P.b1 + k);
        const float2 al2 = *(const float2*)(P.a2 + k), be2 = *(const float2*)(P.b2 + k), gf = *(const float2*)(P.g_postffn + k);
        for (int t = warp; t < T; t += MKW) {
            const float2 sv = *(const float2*)(P.s + (size_t)t * 8192 + k), av = *(const float2*)(P.a + (size_t)t * 8192 + k);
            const float2 fv = ld_cg2(P.f + (size_t)t * P.nf + k);
            const float rb1 = S.tokf[0][t];
            const float fx = fv.x * gf.x, fy = fv.y * gf.y;
            const float s1x = al.x * sv.x + be.x * av.x * rb1, s1y = al.y * sv.y + be.y * av.y * rb1;
            const float ax = al2.x * s1x, ay = al2.y * s1y, bx = be2.x * fx, by = be2.y * fy;
            const float m0 = warp_sum(fx * fx + fy * fy), m2 = warp_sum(ax * bx + ay * by), m3 = warp_sum(bx * bx + by * by);
            if (lane == 0) { red_add(P.mom2 + t * 4 + 0, m0); red_add(P.mom2 + t * 4 + 2, m2); red_add(P.mom2 + t * 4 + 3, m3); }
        }
    }
}

NOINL void phase_out(const MKP& P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    const int T = P.T;
    DBGT(22, 0);
    if (T <= 8 && warp < T) {
        // f is 1024 wide: its moments per token, redundantly in every CTA
        const int t = warp;
        float m0 = 0.f, m2 = 0.f, m3 = 0.f;
        const float rb1 = S.tokf[0][t];
        for (int k = lane * 4; k < 1024; k += 128) {
            const float4 fv = ld_cg4(P.f + (size_t)t * P.nf + k), gf = *(const float4*)(P.g_postffn + k);
            const float4 sv = *(const float4*)(P.s + (size_t)t * 8192 + k), av = *(const float4*)(P.a + (size_t)t * 8192 + k);
            const float4 al = *(const float4*)(P.a1 + k), be = *(const float4*)(P.b1 + k), al2 = *(const float4*)(P.a2 + k), be2 = *(const float4*)(P.b2 + k);
            const float f[4] = {fv.x * gf.x, fv.y * gf.y, fv.z * gf.z, fv.w * gf.w};
            const float s1[4] = {al.x * sv.x + be.x * av.x * rb1, al.y * sv.y + be.y * av.y * rb1, al.z * sv.z + be.z * av.z * rb1, al.w * sv.w + be.w * av.w * rb1};
            const float a2v[4] = {al2.x, al2.y, al2.z, al2.w}, b2v[4] = {be2.x, be2.y, be2.z, be2.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) { const float as = a2v[j] * s1[j], bf = b2v[j] * f[j]; m0 += f[j] * f[j]; m2 += as * bf; m3 += bf * bf; }
        }
        m0 = warp_sum(m0); m2 = warp_sum(m2); m3 = warp_sum(m3);
        if (lane == 0) { S.tokf[5][t] = m0; S.tokf[6][t] = m2; S.tokf[7][t] = m3; }
    }
    csync();
    if (tid < T) {
        float m0 = ld_cg(P.mom2 + tid * 4 + 0), m1 = ld_cg(P.mom2 + tid * 4 + 1), m2 = ld_cg(P.mom2 + tid * 4 + 2), m3 = ld_cg(P.mom2 + tid * 4 + 3);
        if (T <= 8) { m0 = S.tokf[5][tid]; m2 = S.tokf[6][tid]; m3 = S.tokf[7][tid]; }
        float rb = rsqrtf(m0 * (1.f / 8192.f) + 1e-8f);
        float rs = rsqrtf((m1 + 2.f * rb * m2 + rb * rb * m3) * (1.f / 8192.f) + 1e-5f);
        S.tokf[3][tid] = rb; S.tokf[4][tid] = rs;
    }
    csync();
    for (int sl = cta; sl < 128; sl += P.nsm) {
        const int k = sl * 64 + 2 * lane;
        const float2 al = *(const float2*)(P.a1 + k), be = *(const float2*)(P.b1 + k);
        const float2 al2 = *(const float2*)(P.a2 + k), be2 = *(const float2*)(P.b2 + k);
        const float2 gf = *(const float2*)(P.g_postffn + k), gn = *(const float2*)(P.g_next + k);
        for (int t = warp; t < T; t += MKW) {
            float2 sv = *(const float2*)(P.s + (size_t)t * 8192 + k), av = *(const float2*)(P.a + (size_t)t * 8192 + k);
            float rb1 = S.tokf[0][t];
            float s1x = al.x * sv.x + be.x * av.x * rb1, s1y = al.y * sv.y + be.y * av.y * rb1;
            float fx = 0.f, fy = 0.f;
            if (k < P.nf) { float2 fv = ld_cg2(P.f + (size_t)t * P.nf + k); fx = fv.x * gf.x; fy = fv.y * gf.y; }
            float rb2 = S.tokf[3][t], rs2 = S.tokf[4][t];
            float o0 = al2.x * s1x + be2.x * fx * rb2, o1 = al2.y * s1y + be2.y * fy * rb2;
            *(float2*)(P.s2 + (size_t)t * 8192 + k) = make_float2(o0, o1);
            *(__nv_bfloat162*)(P.hid + (size_t)t * 8192 + k) = __floats2bfloat162_rn(o0 * rs2 * gn.x, o1 * rs2 * gn.y);
        }
    }
}

// ------------------------------- the kernel -------------------------------
template <int NT>
__global__ void __launch_bounds__(544, 1) mk16_kernel(const __grid_constant__ MKP P) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
    if (P.dbg && tid == 0) P.dbg[((size_t)cta * 32 + 15) * 2] = gtimer();
    const int mode = P.mode;
    if (mode == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    // activations of the first phase first (TMA, nothing else in flight yet)
    if (tid == 0) {
        mbar_init(smem_u32(&S.xbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if (mode != 2) {
            const int TRx = P.T < NT * 8 ? P.T : NT * 8, c0 = bs_band_of(P.nb, P.nsm, cta) * P.KB;
            const uint32_t xb = smem_u32(&S.xbar);
            mbar_expect_tx(xb, (uint32_t)TRx * P.KB * 2);
            for (int n = 0; n < TRx; n++)
                bulk_g2s(smem_u32(smem_dyn + RING_B + (size_t)n * (P.KB * 2 + 32)), P.x + (size_t)n * 8192 + c0, (uint32_t)P.KB * 2, xb);
        }
    }
    if (warp == MKW) {
        // prefetch engine: its own cursors (initialised by the consumer warps below), then the run-ahead loop
        if (lane < MKW) { S.pwi[lane].ph = mode == 2 ? 1 : 0; S.pwi[lane].a = -1; S.pwi[lane].left = 0; S.pwi[lane].sub = 0; S.tma_bytes[lane] = 0; }
        engine_critical(P);
        asm volatile("bar.sync 4, 544;" ::: "memory");     // plans are ready
        engine_loop(P);
        return;
    }
    if (lane == 0) {
        for (int i = 0; i < RS; i++) mbar_init(smem_u32(&S.mbar[warp * RS + i]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        S.misc[4] = P.KB / 16; S.misc[5] = P.KBu / 16;
        S.routes_ready = 0;
        S.sc_s0[0] = (512 * cta) / P.nsm; S.sc_s1[0] = (512 * (cta + 1)) / P.nsm;
        bs_plan_warp(0, 144, P.nb, P.KB / 16, P.nsm, cta, warp);
        pool_plan_warp(P.nb, P.KB / 16, P.nsm, cta, warp);
        bs_plan_warp(2, P.nf / 16, P.nbu, P.KBu / 16, P.nsm, cta, warp);
        S.con[warp] = 0; S.wi[warp].seq = 0; S.wi[warp].ph = mode == 2 ? 1 : 0; S.wi[warp].a = -1; S.wi[warp].left = 0; S.wi[warp].sub = 0;
    }
    if (tid == 0) { S.bar_target = 0; S.rt_done = 0; S.xpar = 0; }
    asm volatile("bar.sync 4, 544;" ::: "memory");          // release the engine (plans + cursors initialised)
    if (mode == 2 && lane == 0) for (int i = 0; i < RS; i++) issue_next(P, warp);   // o weights while the attention finishes
    if (mode != 2) {
        float4* z = (float4*)P.zbuf;
        const int n4 = P.zcount >> 2;
        for (int i = cta * 512 + tid; i < n4; i += P.nsm * 512) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    csync();
    if (mode != 2) {
        mbar_wait(smem_u32(&S.xbar), 0u);
        csync();
        if (tid == 0) S.xpar = 1;
        top_up(warp, lane, P);
        phase_bs<NT>(P, 0);
        if (mode == 1) return;
        grid_sync(P, 0);
        if (warp < NWA && cta < P.G) phase_attn(P);
        grid_sync(P, 1);
    } else {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    phase_o<NT>(P);
    grid_sync(P, 2);
    phase_h(P);
    grid_sync(P, 3);
    phase_bs<NT>(P, 1);
    grid_sync(P, 4);
    phase_route(P);
    phase_moe(P, 1);
    grid_sync(P, 5);
    phase_moe(P, 0);
    grid_sync(P, 6);
    phase_moevec(P);
    grid_sync(P, 7);
    phase_bs<NT>(P, 2);
    grid_sync(P, 8);
    if (P.T > 8) { phase_fmom(P); grid_sync(P, 9); }
    phase_out(P);
    if (P.dbg) { csync(); if (tid == 0) P.dbg[((size_t)cta * 32 + 14) * 2] = gtimer(); }
}

void mk_run(std::vector<torch::Tensor> t, std::vector<int64_t> iv, double scale_log2, int64_t NT) {
    MKP P;
    memset(&P, 0, sizeof(P));
    P.T = iv[0]; P.B = iv[1]; P.L = iv[2]; P.nsm = iv[3]; P.nf = iv[4]; P.G = iv[5];
    P.KB = iv[6]; P.nb = iv[7]; P.KBu = iv[8]; P.nbu = iv[9];
    P.maxp = iv[10]; P.ps = iv[11]; P.lgps = iv[12]; P.window = iv[13]; P.rope = iv[14];
    P.scale_log2 = (float)scale_log2;
    auto bf = [&](int i) { return (__nv_bfloat16*)t[i].data_ptr(); };
    auto fp = [&](int i) { return (float*)t[i].data_ptr(); };
    auto u8 = [&](int i) { return (uint8_t*)t[i].data_ptr(); };
    P.x = bf(0); P.s = fp(1); P.positions = (const int64_t*)t[2].data_ptr(); P.cache_loc = (const int64_t*)t[3].data_ptr();
    P.kc = u8(4); P.vc = u8(5); P.page_table = (const int*)t[6].data_ptr(); P.seq_lens = (const int*)t[7].data_ptr();
    P.k_scale = fp(8); P.v_scale = fp(9); P.local_start = (const int*)t[10].data_ptr();
    P.qkv_p = u8(11); P.o_p = u8(12); P.pr_p = u8(13); P.un_p = u8(14); P.w13p = u8(15); P.w2p = u8(16);
    P.gs13 = fp(17); P.gs2 = fp(18);
    P.inv_freq = fp(19); P.a1 = fp(20); P.b1 = fp(21); P.g_preffn = fp(22); P.g_preexp = fp(23); P.router_bias = fp(24);
    P.post_w = fp(25); P.a2 = fp(26); P.b2 = fp(27); P.g_postffn = fp(28); P.g_next = fp(29);
    unsigned* w0 = (unsigned*)t[30].data_ptr();
    P.bar = w0; P.soft = w0 + 16; P.logit_ctr = w0 + 17; P.route_ctr = w0 + 18; P.batch_ctr = w0 + 32;
    P.rwts = (float*)(w0 + 64 + (size_t)iv[0] * 2304); P.qkv = (float*)(w0 + 64);
    float* z = fp(31);
    const int T = P.T;
    P.slab_ctr = (unsigned*)z; P.mom1 = z + 800; P.mom2 = z + 928; P.pmom = z + 1056; P.ymom = z + 1088;
    P.p = z + 1344; P.logits = P.p + (size_t)T * 4096; P.f = P.logits + (size_t)T * 256;
    P.zbuf = z; P.zcount = 1344 + T * (4096 + 256 + P.nf);
    P.part_o = fp(32); P.part_ml = fp(33);
    P.og = bf(34); P.a = fp(35); P.h = bf(36); P.pg = bf(37); P.inter = bf(38); P.y = fp(39); P.moe = bf(40);
    P.hid = bf(41); P.s2 = fp(42); P.ids = (int*)t[43].data_ptr();
    P.dbg = t.size() > 44 ? (unsigned long long*)t[44].data_ptr() : nullptr;
    P.stop_after = iv.size() > 15 ? iv[15] : 0;
    P.mode = iv.size() > 16 ? iv[16] : 0;
    if (P.mode == 2) P.bar = w0 + 1;
    auto st = at::cuda::getCurrentCUDAStream();
    void (*k)(MKP) = NT == 1 ? mk16_kernel<1> : NT == 2 ? mk16_kernel<2> : mk16_kernel<4>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MK_SMEM);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(P.nsm); cfg.blockDim = dim3(544); cfg.dynamicSmemBytes = MK_SMEM; cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = P.mode == 2 ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k, P);
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "mk launch: ", cudaGetErrorString(e));
}
"""
MK16_CPP = "void mk_run(std::vector<torch::Tensor> t, std::vector<int64_t> iv, double scale_log2, int64_t NT);"
