# Megakernel CUDA source for T <= 32 (decode, L = 1): one persistent kernel per layer call.
MK_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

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
DEV int mbar_test(uint32_t bar, uint32_t phase) {
    uint32_t ok;
    asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
    return (int)ok;
}
DEV void fence_ar() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV void named_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#define DBGW(k) do { if (P.dbg && lane == 0 && (cta == 0 || cta == 100)) P.dbg[(size_t)P.nsm * 32 + ((cta == 0 ? 0 : 1) * 16 + warp) * 8 + (k)] = gtimer(); } while (0)
#define DBGT(slot, k) do { if (P.dbg && tid == 0) P.dbg[((size_t)cta * 16 + (slot)) * 2 + (k)] = gtimer(); } while (0)

// E2M1 decode (triton hopper_value layout) -> bf16x2 * 2^-126, times block scales (bf16x2 of sf * 2^119)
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

// quad-permuted index of k (activation layout of the expert GEMMs)
DEV int qperm(int k) { int quad = k >> 6, w = k & 63, j = w >> 4, qq = (w >> 2) & 3, ii = w & 3; return quad * 64 + qq * 16 + j * 4 + ii; }

constexpr int MKW = 16;                 // warps per CTA
constexpr int RS = 3;                   // ring slots per warp
constexpr int SLOTB = 2304;             // bytes per slot (4 bf16 tiles or 4 NVFP4 quads)
constexpr int RING_B = MKW * RS * SLOTB;
constexpr int BK = 32, KROW = 144, VROW = 272, NWA = 4, ASTG = 2;
constexpr int WARP_SMEM = ASTG * 2 * BK * KROW + BK * VROW;
constexpr int SCR_B = NWA * WARP_SMEM;  // 108544
constexpr int MK_SMEM = RING_B + SCR_B;
constexpr int QB = 576;
constexpr int MAXR = 256;
constexpr int NEXP = 32;
constexpr int XSTAGE_B = 66560;         // max x staging bytes (32 rows x (1024*2+32))

struct MKP {
    int T, B, L, nsm, nf, G;
    int KB, nb, KBu, nbu;               // K bands for K=8192 and K=4096 dense phases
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
    unsigned* bar; unsigned* slab_ctr; unsigned* batch_ctr;
    float* zbuf; int zcount;            // in-kernel zeroed region (float count, multiple of 4)
    __nv_bfloat16* hid; float* s2; int* ids;
    unsigned long long* dbg;
};

struct Routes {
    int n_active;
    int nr;
    int active[NEXP];
    int count[NEXP];
    int start[NEXP];
    int rt[MAXR];       // route (token*8+slot) per compact row, grouped by expert
    int inv[MAXR];      // compact row per route, -1 if not local
};

// ------------------------------- grid barrier -------------------------------
DEV void grid_sync(unsigned* bar, unsigned target, unsigned long long* dbg = nullptr) {
    __syncthreads();
    if (threadIdx.x == 0) {
        if (dbg) dbg[0] = gtimer();
        fence_ar();
        atomicAdd(bar, 1u);
        unsigned v;
        long spins = 0;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
        while (v < target) {
            __nanosleep(200);
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
            if (++spins > (1L << 24)) __trap();
        }
        fence_ar();
        if (dbg) dbg[1] = gtimer();
    }
    __syncthreads();
}

// ------------------------------- phase plans -------------------------------
// Band-split stream-K (dense bf16 weights packed [NS][KS][512 B]): CTAs of band b are [b*nsm/nb, (b+1)*nsm/nb).
struct BSPlan { int band, wbeg, wend, nsl; };
DEV BSPlan bs_plan(int NS, int nb, int KSB, int nsm, int cta, int warp) {
    int band = 0;
    while (band + 1 < nb && ((band + 1) * nsm) / nb <= cta) band++;
    int c0 = (band * nsm) / nb, c1 = ((band + 1) * nsm) / nb;
    int ci = cta - c0, cn = c1 - c0;
    int UB = NS * KSB;
    int cb = (int)((long)UB * ci / cn), ce = (int)((long)UB * (ci + 1) / cn);
    int len = ce - cb;
    BSPlan pl;
    pl.band = band;
    pl.wbeg = cb + (int)((long)len * warp / MKW);
    pl.wend = cb + (int)((long)len * (warp + 1) / MKW);
    pl.nsl = (pl.wend - pl.wbeg + 3) >> 2;
    return pl;
}
// Slab-complete phases: CTA slab range [s0, s1); rounds of 16 slabs; in a round of nr slabs warp w takes
// slab i = w*nr/16, part p of np (K-split inside the CTA); per band, part p covers units [UPB*p/np, UPB*(p+1)/np).
struct SCItem { int slab, p, np, ub, ue, spb; };
DEV SCItem sc_item(int s0, int s1, int r, int w, int UPB) {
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
DEV int sc_nslots(int s0, int s1, int w, int NBSC, int UPB) {
    if (s1 <= s0) return 0;
    int nrounds = (s1 - s0 + 15) / 16;
    SCItem it = sc_item(s0, s1, nrounds - 1, w, UPB);
    return 16 * (nrounds - 1) + NBSC * it.spb;
}

struct Plans {
    BSPlan p0, p2, p5;        // qkv, pooler, unpooler
    int o_s0, o_s1;           // o
    int e_s0, e_s1, d_s0, d_s1;   // w13 (A*512 slabs), w2 (A*256 slabs)
    int n1, n3, n4;           // slot counts for the SC phases
};

// ------------------------------- per-warp issue state (lane 0) -------------------------------
struct Iss { int ph, k, seq; };

DEV void fill_bs(const uint8_t* wp, int KS, int KSB, const BSPlan& pl, int k, uint32_t dst, uint32_t bar) {
    int u0 = pl.wbeg + k * 4, u1 = min(pl.wend, u0 + 4);
    mbar_expect_tx(bar, (uint32_t)(u1 - u0) * 512u);
    int s = u0 / KSB, j = u0 % KSB;
    while (u0 < u1) {
        int n = min(u1 - u0, KSB - j);
        bulk_g2s(dst, wp + ((size_t)s * KS + (size_t)pl.band * KSB + j) * 512, (uint32_t)n * 512u, bar);
        dst += n * 512; u0 += n; ++s; j = 0;
    }
}

// ------------------------------- the megakernel -------------------------------
template <int NT>
__global__ void __launch_bounds__(512, 1) mk_kernel(const MKP P) {
    extern __shared__ __align__(1024) unsigned char smem[];
    __shared__ __align__(8) uint64_t mbar[MKW * RS];
    __shared__ __align__(8) uint64_t xbar;
    __shared__ __align__(16) Routes R;
    __shared__ float tokf[8][32];          // per-token scalars: 0 rb1, 1 rs1, 2 rs_pre, 3 rb2, 4 rs2
    __shared__ float sh_wts[MAXR];
    __shared__ int sh_ids[MAXR];
    __shared__ int boff[33];
    __shared__ int sh_misc[4];
    __shared__ int wcnt[8][NEXP];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int cta = blockIdx.x, nsm = P.nsm;
    const int T = P.T;
    const int TR = T < NT * 8 ? T : NT * 8;
    unsigned char* ring = smem + (size_t)warp * RS * SLOTB;
    unsigned char* scr = smem + RING_B;
    unsigned bar_target = 0;
    int xpar = 0;

    // ---- plans (static parts) ----
    Plans PL;
    const int KSB = P.KB / 16, KSBu = P.KBu / 16;
    PL.p0 = bs_plan(144, P.nb, KSB, nsm, cta, warp);
    PL.p2 = bs_plan(288, P.nb, KSB, nsm, cta, warp);
    PL.p5 = bs_plan(P.nf / 16, P.nbu, KSBu, nsm, cta, warp);
    PL.o_s0 = (512 * cta) / nsm; PL.o_s1 = (512 * (cta + 1)) / nsm;
    PL.n1 = sc_nslots(PL.o_s0, PL.o_s1, warp, 1, 64);
    PL.e_s0 = PL.e_s1 = PL.d_s0 = PL.d_s1 = 0; PL.n3 = PL.n4 = 0;
    bool routes_ready = false;

    auto nslots = [&](int ph) -> int {
        switch (ph) {
            case 0: return PL.p0.nsl;
            case 1: return PL.n1;
            case 2: return PL.p2.nsl;
            case 3: return PL.n3;
            case 4: return PL.n4;
            default: return PL.p5.nsl;
        }
    };
    // fill slot k of SC phase: o (1 band x 64 tiles) or expert phases (4 bands x 16 quads)
    auto fill_sc = [&](int ph, int k, uint32_t dst, uint32_t bar) {
        int s0, s1, NBSC, UPB;
        if (ph == 1) { s0 = PL.o_s0; s1 = PL.o_s1; NBSC = 1; UPB = 64; }
        else if (ph == 3) { s0 = PL.e_s0; s1 = PL.e_s1; NBSC = 4; UPB = 16; }
        else { s0 = PL.d_s0; s1 = PL.d_s1; NBSC = 4; UPB = 16; }
        int nrounds = (s1 - s0 + 15) / 16;
        int r = min(k >> 4, nrounds - 1);
        SCItem it = sc_item(s0, s1, r, warp, UPB);
        int kk = k - 16 * r;
        int band = kk / it.spb, m = kk % it.spb;
        int u0 = it.ub + 4 * m, u1 = min(it.ue, u0 + 4);
        if (ph == 1) {
            mbar_expect_tx(bar, (uint32_t)(u1 - u0) * 512u);
            bulk_g2s(dst, P.o_p + ((size_t)it.slab * 64 + u0) * 512, (uint32_t)(u1 - u0) * 512u, bar);
        } else {
            const int NSLE = ph == 3 ? 512 : 256;
            int a = it.slab / NSLE, sl = it.slab % NSLE;
            int e = R.active[a];
            const uint8_t* wb = ph == 3 ? P.w13p : P.w2p;
            mbar_expect_tx(bar, (uint32_t)(u1 - u0) * QB);
            bulk_g2s(dst, wb + ((((size_t)e * 4 + band) * NSLE + sl) * 16 + u0) * QB, (uint32_t)(u1 - u0) * QB, bar);
        }
    };
    Iss iss; iss.ph = 0; iss.k = 0; iss.seq = 0;
    int con = 0;   // slots consumed (all lanes track it)
    auto issue_one = [&]() -> bool {
        for (;;) {
            if (iss.ph >= 6) return false;
            if ((iss.ph == 3 || iss.ph == 4) && !routes_ready) return false;
            if (iss.k < nslots(iss.ph)) break;
            iss.ph++; iss.k = 0;
        }
        int slot = iss.seq % RS;
        uint32_t dst = smem_u32(ring + slot * SLOTB);
        uint32_t bar = smem_u32(&mbar[warp * RS + slot]);
        switch (iss.ph) {
            case 0: fill_bs(P.qkv_p, 512, KSB, PL.p0, iss.k, dst, bar); break;
            case 2: fill_bs(P.pr_p, 512, KSB, PL.p2, iss.k, dst, bar); break;
            case 5: fill_bs(P.un_p, 256, KSBu, PL.p5, iss.k, dst, bar); break;
            default: fill_sc(iss.ph, iss.k, dst, bar); break;
        }
        if (iss.ph == 1 && iss.k == 0 && P.dbg && (cta == 0 || cta == 100)) P.dbg[(size_t)P.nsm * 32 + 256 + (cta == 0 ? 0 : 1) * 16 + warp] = gtimer();
        iss.k++; iss.seq++;
        return true;
    };
    auto top_up = [&]() {
        if (lane == 0) {
            while (iss.seq < con + RS && issue_one()) {}
        }
        __syncwarp();
    };
    // wait for the next slot; returns its smem pointer
    auto slot_wait = [&]() -> const unsigned char* {
        int slot = con % RS;
        mbar_wait(smem_u32(&mbar[warp * RS + slot]), (uint32_t)((con / RS) & 1));
        return ring + slot * SLOTB;
    };
    auto slot_done = [&]() {
        __syncwarp();
        con++;
        if (lane == 0) {
            if (iss.seq < con + RS) issue_one();
        }
    };

    // ---- init ----
    if (lane == 0) {
        for (int i = 0; i < RS; i++) mbar_init(smem_u32(&mbar[warp * RS + i]), 1);
        if (warp == 0) mbar_init(smem_u32(&xbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncwarp();
    if (P.dbg && tid == 0) P.dbg[((size_t)cta * 16 + 15) * 2] = gtimer();
    top_up();
    // zero the accumulators used after the first barrier
    {
        float4* z = (float4*)P.zbuf;
        const int n4 = P.zcount >> 2;
        for (int i = cta * 512 + tid; i < n4; i += nsm * 512) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();

    // x staging: rows [0, TR) of src (row stride ld elements) columns [c0, c0 + KB) -> scr rows of stride KB*2+32
    auto stage_x = [&](const __nv_bfloat16* src, int ld, int c0, int KBx) {
        if (tid == 0) {
            uint32_t xb = smem_u32(&xbar);
            mbar_expect_tx(xb, (uint32_t)TR * KBx * 2);
            for (int n = 0; n < TR; n++)
                bulk_g2s(smem_u32(scr + (size_t)n * (KBx * 2 + 32)), src + (size_t)n * ld + c0, (uint32_t)KBx * 2, xb);
        }
        mbar_wait(smem_u32(&xbar), (uint32_t)xpar);
        xpar ^= 1;
    };

    // ---- band-split dense phase consumer ----
    // out0 rows < N0 (ld N0), rows >= N0 -> out1 at (row - N0) % 256 (ld 256). epi: 0 none, 1 pooler (pmom + pg), 2 unpooler (mom2)
    auto bs_consume = [&](const BSPlan& pl, int KSBx, int KBx, float* out0, int N0, float* out1, unsigned* sctr, int KStot, int epi) {
        const int rstride = KBx * 2 + 32;
        const int tok = lane >> 2;
        const unsigned char* xb = scr + (size_t)tok * rstride + (lane & 3) * 8;
        float acc[NT][4];
        #pragma unroll
        for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
        int cur = pl.wbeg / KSBx, j = pl.wbeg % KSBx, jstart = j;
        auto flush = [&](int slab, int nk) {
            const int r = lane >> 2, cc = (lane & 3) * 2;
            const int row = slab * 16 + r;
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                int n = t * 8 + cc;
                float* o; int ld, rr;
                if (row < N0) { o = out0; ld = N0; rr = row; } else { o = out1; ld = 256; rr = (row - N0) & 255; }
                if (n < T) { red_add(o + (size_t)n * ld + rr, acc[t][0]); red_add(o + (size_t)n * ld + rr + 8, acc[t][2]); }
                if (n + 1 < T) { red_add(o + (size_t)(n + 1) * ld + rr, acc[t][1]); red_add(o + (size_t)(n + 1) * ld + rr + 8, acc[t][3]); }
                acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            }
            if (epi == 0) return;
            fence_ar();
            __syncwarp();
            unsigned old = 0;
            if (lane == 0) old = atomicAdd(sctr + slab, (unsigned)nk);
            old = __shfl_sync(0xffffffffu, old, 0);
            if (old + nk != (unsigned)KStot) return;
            fence_ar();
            // last contributor: epilogue over the slab's 16 rows x T tokens
            const int rr16 = lane & 15;
            if (epi == 1) {
                if (slab * 16 >= 4096) return;    // router rows: logits only
                const int k = slab * 16 + rr16;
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
                const int k = slab * 16 + rr16;
                const float gf = P.g_postffn[k], al1 = P.a1[k], be1 = P.b1[k], al2 = P.a2[k], be2 = P.b2[k];
                for (int t0 = 0; t0 < T; t0 += 2) {
                    int t = t0 + (lane >> 4);
                    float m0 = 0.f, m2 = 0.f, m3 = 0.f;
                    if (t < T) {
                        float fv = ld_cg(P.f + (size_t)t * P.nf + k) * gf;
                        float s1 = al1 * P.s[(size_t)t * 8192 + k] + be1 * P.a[(size_t)t * 8192 + k] * tokf[0][t];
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
        };
        for (int i = 0; i < pl.nsl; i++) {
            const unsigned char* sp = slot_wait() + lane * 16;
            int nu = min(4, pl.wend - (pl.wbeg + i * 4));
            #pragma unroll 4
            for (int u = 0; u < nu; u++) {
                uint4 a = *(const uint4*)(sp + u * 512);
                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    uint32_t b0 = 0, b1 = 0;
                    if (t * 8 + tok < T) { uint2 bb = *(const uint2*)(xb + (size_t)t * 8 * rstride + j * 32); b0 = bb.x; b1 = bb.y; }
                    mma16816(acc[t], a, b0, b1);
                }
                if (++j == KSBx) { flush(cur, j - jstart); j = 0; jstart = 0; ++cur; }
            }
            slot_done();
        }
        if (j != jstart) flush(cur, j - jstart);
    };

    // ================= phase A: qkv =================
    stage_x(P.x, 8192, PL.p0.band * P.KB, P.KB);
    bs_consume(PL.p0, KSB, P.KB, P.qkv, 2304, nullptr, nullptr, 512, 0);
    if (P.dbg && lane == 0 && (cta == 0 || cta == 100)) {
        int bits = 0;
        for (int i = 0; i < RS; i++) bits |= mbar_test(smem_u32(&mbar[warp * RS + (con + i) % RS]), (uint32_t)(((con + i) / RS) & 1)) << i;
        P.dbg[(size_t)P.nsm * 32 + 288 + (cta == 0 ? 0 : 1) * 16 + warp] = bits;
    }
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 0) * 2 : nullptr);

    // ================= phase B: attention (L = 1), warps 0-3 =================
    const int G = P.G;
    if (warp < NWA && cta < G) {
        const int B = P.B;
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
                if (b < B) boff[b] = carry + inc - nb;
                carry += __shfl_sync(0xffffffffu, inc, 31);
            }
            if (lane == 0) boff[B] = carry;
        }
        named_sync(1, 128);
        const int N = boff[B];
        const int cbeg = (int)((long)N * cta / G), cend = (int)((long)N * (cta + 1) / G);
        unsigned char* ws = scr + (size_t)warp * WARP_SMEM;
        unsigned char* kst = ws;
        unsigned char* vst = ws + ASTG * BK * KROW;
        unsigned char* vh = ws + 2 * ASTG * BK * KROW;
        uint8_t* q8s = (uint8_t*)&R;         // 1 KB of q8 (Routes is unused until phase E)
        uint8_t* kvn = q8s + 1024;            // new K row (128 B) and V row (128 B)
        const int g = lane >> 2, q4 = lane & 3;
        const float kscale = P.k_scale[0], vscale = P.v_scale[0];
        const float sl2 = P.scale_log2 * kscale;
        int b = 0;
        while (b < B && boff[b + 1] <= cbeg) ++b;
        for (int pos = cbeg; pos < cend; ++b) {
            const int seg_end = min(cend, boff[b + 1]);
            const int seq = P.seq_lens[b];
            const int kv_end = seq + 1;
            const int kv0 = P.window ? max(0, seq - P.window + 1) : 0;
            const int blk0 = pos - boff[b];
            const int nseg = seg_end - pos;
            const bool has_new = seg_end == boff[b + 1];
            // q prep (16 heads over 4 warps) + new K/V
            {
                const float* row = P.qkv + (size_t)b * 2304;
                const float ang = (float)P.positions[b] * P.inv_freq[lane];
                float sn = 0.f, cs = 1.f;
                if (P.rope) sincosf(ang, &sn, &cs);
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    int hh = warp * 4 + i;
                    float2 v = *(const float2*)(row + hh * 64 + 2 * lane);
                    float rr = rsqrtf(warp_sum(v.x * v.x + v.y * v.y) * (1.f / 64.f) + 1e-5f);
                    v.x *= rr; v.y *= rr;
                    if (P.rope) { float e0 = v.x * cs - v.y * sn, o0 = v.x * sn + v.y * cs; v.x = e0; v.y = o0; }
                    __nv_fp8x2_e4m3 q2(v);
                    *(__nv_fp8x2_e4m3*)(q8s + hh * 64 + 2 * lane) = q2;
                }
                if (has_new && warp < 2) {
                    // warp 0: K heads 0,1 (norm + rope); warp 1: V heads 0,1
                    #pragma unroll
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
                        *(__nv_fp8x2_e4m3*)(kvn + warp * 128 + hk * 64 + 2 * lane) = c2;
                        uint8_t* dst = (warp == 0 ? P.kc : P.vc) + ((size_t)P.cache_loc[b] * 2 + hk) * 64 + 2 * lane;
                        *(__nv_fp8x2_e4m3*)dst = c2;
                    }
                }
            }
            named_sync(1, 128);
            DBGT(10, 0);
            uint32_t qb[2][2][2];
            #pragma unroll
            for (int hk = 0; hk < 2; hk++)
                #pragma unroll
                for (int kc = 0; kc < 2; kc++) {
                    const uint8_t* rq = q8s + (8 * hk + g) * 64 + kc * 32 + q4 * 4;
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
            int pgr0 = pt_load(0), pgr1 = pt_load(1), pgr2 = pt_load(2);
            if (0 < nblk) load_block(0, 0, pgr0);
            cp_commit();
            pgr0 = pt_load(3);
            auto block_body = [&](int blk, int pg_use, int& pg_slot) {
                int stage = blk % ASTG;
                if (blk + 1 < nblk) load_block(blk + 1, (blk + 1) % ASTG, pg_use);
                cp_commit();
                pg_slot = pt_load(blk + 4);
                cp_wait<ASTG - 1>();
                __syncwarp();
                unsigned char* ks_ = kst + stage * BK * KROW;
                unsigned char* vs_ = vst + stage * BK * KROW;
                const int kb0 = kv0 + (blk0 + blk * NWA + warp) * BK;
                const int nvalid = min(BK, kv_end - kb0);
                if (has_new && newkey >= kb0 && newkey < kb0 + BK) {
                    int i = newkey - kb0;
                    if (lane < 8) *(uint4*)(ks_ + i * KROW + lane * 16) = *(const uint4*)(kvn + lane * 16);
                    else if (lane < 16) *(uint4*)(vs_ + i * KROW + (lane - 8) * 16) = *(const uint4*)(kvn + 128 + (lane - 8) * 16);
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
                    // s[mt][e]: key mt*16 + g + (e >= 2 ? 8 : 0), q-head 2*q4 + (e & 1)
                    #pragma unroll
                    for (int mt = 0; mt < 2; mt++)
                        #pragma unroll
                        for (int e = 0; e < 4; e++) {
                            int key = mt * 16 + g + ((e >> 1) << 3);
                            s[mt][e] = key < nvalid ? s[mt][e] * sl2 : -INFINITY;
                        }
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        float mx = fmaxf(fmaxf(s[0][j], s[0][2 + j]), fmaxf(s[1][j], s[1][2 + j]));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
                        float m_new = fmaxf(m_run[hk][j], mx);
                        float alpha = exp2f(m_run[hk][j] - m_new);
                        float p0 = exp2f(s[0][j] - m_new), p1 = exp2f(s[0][2 + j] - m_new);
                        float p2 = exp2f(s[1][j] - m_new), p3 = exp2f(s[1][2 + j] - m_new);
                        s[0][j] = p0; s[0][2 + j] = p1; s[1][j] = p2; s[1][2 + j] = p3;
                        l_run[hk][j] = l_run[hk][j] * alpha + (p0 + p1 + p2 + p3);
                        m_run[hk][j] = m_new;
                        #pragma unroll
                        for (int md = 0; md < 4; md++) { o[hk][md][j] *= alpha; o[hk][md][2 + j] *= alpha; }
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
            };
            for (int blk = 0; blk < nblk; blk += 3) {
                block_body(blk, pgr1, pgr1);
                if (blk + 1 < nblk) block_body(blk + 1, pgr2, pgr2);
                if (blk + 2 < nblk) block_body(blk + 2, pgr0, pgr0);
            }
            cp_wait<0>();
            named_sync(1, 128);
            DBGT(10, 1);
            float* mo = (float*)scr;
            float* mml = (float*)(scr + NWA * 16 * 64 * 4);
            #pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    float lsum = l_run[hk][j];
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);
                    lsum += __shfl_xor_sync(0xffffffffu, lsum, 16);
                    int head = 8 * hk + 2 * q4 + j;
                    #pragma unroll
                    for (int md = 0; md < 4; md++) {
                        mo[(warp * 16 + head) * 64 + md * 16 + g] = o[hk][md][j];
                        mo[(warp * 16 + head) * 64 + md * 16 + 8 + g] = o[hk][md][2 + j];
                    }
                    if (g == 0) *(float2*)(mml + (warp * 16 + head) * 2) = make_float2(m_run[hk][j], lsum);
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
            fence_ar();
            named_sync(1, 128);
            if (tid == 0) {
                // contributors of batch b: nonempty CTAs in [vf, vl]
                long Nl = N;
                int vf = (int)(((long)G * (boff[b] + 1) + Nl - 1) / Nl) - 1;
                int vl = (int)(((long)G * boff[b + 1] + Nl - 1) / Nl) - 1;
                int cnt = 0;
                for (int v = vf; v <= vl; v++) cnt += (Nl * v) / G < (Nl * (v + 1)) / G;
                unsigned old = atomicAdd(P.batch_ctr + b, 1u);
                sh_misc[0] = (old + 1 == (unsigned)cnt) ? 1 : 0;
                sh_misc[1] = vf; sh_misc[2] = vl;
                fence_ar();
            }
            named_sync(1, 128);
            if (sh_misc[0]) {
                // combine batch b (token t = b): thread -> head tid/8, dims (tid%8)*8 .. +8
                const int vf = sh_misc[1], vl = sh_misc[2];
                const long Nl = N;
                const int head = tid >> 3, d0 = (tid & 7) * 8;
                float M = -INFINITY;
                for (int v = vf; v <= vl; v++)
                    if ((Nl * v) / G < (Nl * (v + 1)) / G) M = fmaxf(M, ld_cg(P.part_ml + (((size_t)b * G + v) * 16 + head) * 2));
                float l = 0.f, accv[8];
                #pragma unroll
                for (int k = 0; k < 8; k++) accv[k] = 0.f;
                for (int v = vf; v <= vl; v++) {
                    if (!((Nl * v) / G < (Nl * (v + 1)) / G)) continue;
                    size_t idx = ((size_t)b * G + v) * 16 + head;
                    float2 ml = ld_cg2(P.part_ml + idx * 2);
                    float w = ml.x == -INFINITY ? 0.f : exp2f(ml.x - M);
                    l += ml.y * w;
                    #pragma unroll
                    for (int k = 0; k < 8; k += 2) { float2 ov = ld_cg2(P.part_o + idx * 64 + d0 + k); accv[k] += ov.x * w; accv[k + 1] += ov.y * w; }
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
            named_sync(1, 128);
            pos = seg_end;
        }
    }
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 1) * 2 : nullptr);

    // ================= phase C: o (slab-complete), epilogue: a + boundary-1 moments =================
    {
        if (P.dbg && lane == 0 && (cta == 0 || cta == 100)) {
            int bits = 0;
            for (int i = 0; i < RS; i++) bits |= mbar_test(smem_u32(&mbar[warp * RS + (con + i) % RS]), (uint32_t)(((con + i) / RS) & 1)) << i;
            P.dbg[(size_t)P.nsm * 32 + 320 + (cta == 0 ? 0 : 1) * 16 + warp] = bits;
        }
        stage_x(P.og, 1024, 0, 1024);
        DBGT(9, 0);
        const int rstride = 1024 * 2 + 32;
        float* part = (float*)(scr + XSTAGE_B);              // [16 warps][16 rows][NT*8 tokens]
        float* mpart = part + MKW * 16 * NT * 8;              // [16 slab slots][32 tokens][4]
        for (int i = tid; i < 16 * 32 * 4; i += 512) mpart[i] = 0.f;
        __syncthreads();
        const int tok = lane >> 2;
        const unsigned char* xb = scr + (size_t)tok * rstride + (lane & 3) * 8;
        const int s0 = PL.o_s0, s1 = PL.o_s1;
        const int nrounds = (s1 - s0 + 15) / 16;
        for (int r = 0; r < nrounds; r++) {
            SCItem it = sc_item(s0, s1, r, warp, 64);
            float acc[NT][4];
            #pragma unroll
            for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            for (int m = 0; m < it.spb; m++) {
                const unsigned char* sp = slot_wait() + lane * 16;
                if (m < 4) DBGW(m);
                int u0 = it.ub + 4 * m, u1 = min(it.ue, u0 + 4);
                for (int u = u0; u < u1; u++) {
                    uint4 a = *(const uint4*)(sp + (u - u0) * 512);
                    #pragma unroll
                    for (int t = 0; t < NT; t++) {
                        uint32_t b0 = 0, b1 = 0;
                        if (t * 8 + tok < T) { uint2 bb = *(const uint2*)(xb + (size_t)t * 8 * rstride + u * 32); b0 = bb.x; b1 = bb.y; }
                        mma16816(acc[t], a, b0, b1);
                    }
                }
                slot_done();
            }
            // reduce K-split parts through smem
            const bool split = it.np > 1;
            if (split) {
                #pragma unroll
                for (int t = 0; t < NT; t++) *(float4*)(part + ((size_t)warp * NT + t) * 128 + lane * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            }
            int nr_ = min(16, s1 - (s0 + 16 * r));
            DBGW(4);
            if (nr_ < 16) named_sync(2, 512);
            DBGW(5);
            if (it.p == 0) {
                if (split) {
                    for (int q = 1; q < it.np; q++) {
                        #pragma unroll
                        for (int t = 0; t < NT; t++) {
                            float4 v = *(const float4*)(part + ((size_t)(warp + q) * NT + t) * 128 + lane * 4);
                            acc[t][0] += v.x; acc[t][1] += v.y; acc[t][2] += v.z; acc[t][3] += v.w;
                        }
                    }
                }
                // epilogue: a[t][slab*16 + r(+8)] and moments
                const int rr = lane >> 2, cc = (lane & 3) * 2;
                const int col0 = it.slab * 16 + rr, col1 = col0 + 8;
                const float al0 = P.a1[col0], al1 = P.a1[col1], be0 = P.b1[col0], be1 = P.b1[col1];
                const int sslot = it.slab - s0 - 16 * r;   // slab index within this round
                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        int n = t * 8 + cc + e;
                        float v0 = acc[t][e], v1 = acc[t][2 + e];
                        float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
                        if (n < T) {
                            P.a[(size_t)n * 8192 + col0] = v0; P.a[(size_t)n * 8192 + col1] = v1;
                            float s0v = al0 * P.s[(size_t)n * 8192 + col0], s1v = al1 * P.s[(size_t)n * 8192 + col1];
                            float b0v = be0 * v0, b1v = be1 * v1;
                            m0 = v0 * v0 + v1 * v1; m1 = s0v * s0v + s1v * s1v; m2 = s0v * b0v + s1v * b1v; m3 = b0v * b0v + b1v * b1v;
                        }
                        #pragma unroll
                        for (int o = 4; o < 32; o <<= 1) {
                            m0 += __shfl_xor_sync(0xffffffffu, m0, o); m1 += __shfl_xor_sync(0xffffffffu, m1, o);
                            m2 += __shfl_xor_sync(0xffffffffu, m2, o); m3 += __shfl_xor_sync(0xffffffffu, m3, o);
                        }
                        if (rr == 0 && n < T) {
                            float* mp = mpart + ((size_t)sslot * 32 + n) * 4;
                            mp[0] += m0; mp[1] += m1; mp[2] += m2; mp[3] += m3;
                        }
                    }
                }
            }
            DBGW(6);
            if (nr_ < 16) named_sync(2, 512);
            DBGW(7);
        }
        DBGT(9, 1);
        __syncthreads();
        // per-CTA moment sums -> global
        if (tid < T * 4) {
            int n = tid >> 2, c = tid & 3;
            float sacc = 0.f;
            for (int sl = 0; sl < 16; sl++) sacc += mpart[((size_t)sl * 32 + n) * 4 + c];
            red_add(P.mom1 + n * 4 + c, sacc);
        }
    }
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 2) * 2 : nullptr);

    // ================= phase C2: per-token boundary-1 scalars; h slices; boundary-2 m1 =================
    if (tid < T) {
        float m0 = ld_cg(P.mom1 + tid * 4 + 0), m1 = ld_cg(P.mom1 + tid * 4 + 1), m2 = ld_cg(P.mom1 + tid * 4 + 2), m3 = ld_cg(P.mom1 + tid * 4 + 3);
        float rb = rsqrtf(m0 * (1.f / 8192.f) + 1e-8f);
        float rs = rsqrtf((m1 + 2.f * rb * m2 + rb * rb * m3) * (1.f / 8192.f) + 1e-5f);
        tokf[0][tid] = rb; tokf[1][tid] = rs;
    }
    __syncthreads();
    for (int sl = cta; sl < 128; sl += nsm) {
        // 64 columns [64 sl, 64 sl + 64) x T tokens; warp w -> tokens w, w+16; lane -> 2 columns
        const int k = sl * 64 + 2 * lane;
        const float2 al = *(const float2*)(P.a1 + k), be = *(const float2*)(P.b1 + k), gg = *(const float2*)(P.g_preffn + k), al2 = *(const float2*)(P.a2 + k);
        for (int t = warp; t < T; t += MKW) {
            float2 sv = *(const float2*)(P.s + (size_t)t * 8192 + k), av = *(const float2*)(P.a + (size_t)t * 8192 + k);
            float rb = tokf[0][t], rs = tokf[1][t];
            float s1x = al.x * sv.x + be.x * av.x * rb, s1y = al.y * sv.y + be.y * av.y * rb;
            *(__nv_bfloat162*)(P.h + (size_t)t * 8192 + k) = __floats2bfloat162_rn(s1x * rs * gg.x, s1y * rs * gg.y);
            float q1 = al2.x * s1x, q2 = al2.y * s1y;
            float m1 = warp_sum(q1 * q1 + q2 * q2);
            if (lane == 0) red_add(P.mom2 + t * 4 + 1, m1);
        }
    }
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 3) * 2 : nullptr);

    // ================= phase D: pooler + router =================
    stage_x(P.h, 8192, PL.p2.band * P.KB, P.KB);
    DBGT(13, 0);
    bs_consume(PL.p2, KSB, P.KB, P.p, 4096, P.logits, P.slab_ctr, 512, 1);
    DBGT(13, 1);
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 4) * 2 : nullptr);

    // ================= phase E: routing, then w13 (slab-complete), epilogue: silu*up -> inter =================
    {
        // routing for all tokens (warp per token)
        for (int t = warp; t < T; t += MKW) {
            float scv[8], bs[8];
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                int e = k * 32 + lane;
                float l = ld_cg(P.logits + (size_t)t * 256 + e) * 0.1767766952966369f;
                scv[k] = 1.f / (1.f + expf(-l));
                bs[k] = scv[k] + P.router_bias[e];
            }
            float tot = 0.f, my_s = 0.f; int my_e = 0;
            #pragma unroll
            for (int rr = 0; rr < 8; rr++) {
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
                for (int k = 0; k < 8; k++) if (k * 32 + lane == be) { sv = scv[k]; bs[k] = -1e30f; }
                sv = __shfl_sync(0xffffffffu, sv, be & 31);
                if (lane == rr) { my_s = sv; my_e = be; }
                tot += sv;
            }
            if (lane < 8) {
                sh_ids[t * 8 + lane] = my_e;
                sh_wts[t * 8 + lane] = my_s / (tot + 1e-15f);
                if (cta == 0) P.ids[t * 8 + lane] = my_e;
            }
        }
        if (tid < T) tokf[2][tid] = rsqrtf(ld_cg(P.pmom + tid) * (1.f / 4096.f) + 1e-5f);
        __syncthreads();
        // build the route table (deterministic order: by expert, then route index)
        {
            const int n = T * 8;
            const int ls = P.local_start[0];
            for (int k = tid; k < 8 * NEXP; k += 512) (&wcnt[0][0])[k] = 0;
            __syncthreads();
            int e = 255, rank = 0;
            if (warp < 8) {
                if (tid < n) e = ((sh_ids[tid] - ls) % 256 + 256) % 256;
                unsigned mm = __match_any_sync(0xffffffffu, e);
                rank = __popc(mm & ((1u << lane) - 1));
                if (e < NEXP && rank == 0) wcnt[warp][e] = __popc(mm);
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
                unsigned act = __ballot_sync(0xffffffffu, cnt > 0);
                if (cnt > 0) R.active[__popc(act & ((1u << lane) - 1))] = lane;
                if (lane == 0) R.n_active = __popc(act);
                if (lane == 31) R.nr = inc;
            }
            for (int k = tid; k < MAXR; k += 512) R.inv[k] = -1;
            __syncthreads();
            if (warp < 8 && e < NEXP) {
                int pos = R.start[e] + rank;
                for (int w = 0; w < warp; w++) pos += wcnt[w][e];
                R.rt[pos] = tid;
                R.inv[tid] = pos;
            }
            __syncthreads();
        }
        const int A = R.n_active;
        PL.e_s0 = (A * 512 * cta) / nsm; PL.e_s1 = (A * 512 * (cta + 1)) / nsm;
        PL.d_s0 = (A * 256 * cta) / nsm; PL.d_s1 = (A * 256 * (cta + 1)) / nsm;
        PL.n3 = sc_nslots(PL.e_s0, PL.e_s1, warp, 4, 16);
        PL.n4 = sc_nslots(PL.d_s0, PL.d_s1, warp, 4, 16);
        routes_ready = true;
        top_up();
        DBGT(11, 0);
    }
    // expert phase consumer (UP: w13 -> inter; !UP: w2 -> y + ymom)
    auto moe_phase = [&](const bool UP) {
        float* part = (float*)scr;            // [16 warps][NT=4 max][128]
        const int NSLE = UP ? 512 : 256;
        const int s0 = UP ? PL.e_s0 : PL.d_s0, s1 = UP ? PL.e_s1 : PL.d_s1;
        const int nrounds = (s1 - s0 + 15) / 16;
        const int r_ = lane >> 2, q = lane & 3;
        const float* gsv = UP ? P.gs13 : P.gs2;
        for (int rd = 0; rd < nrounds; rd++) {
            SCItem it = sc_item(s0, s1, rd, warp, 16);
            const int a = it.slab / NSLE, sl = it.slab % NSLE;
            const int e = R.active[a];
            const int ne = R.count[e], st = R.start[e];
            const int nt = (ne + 7) >> 3;
            const __nv_bfloat16* brow[4];
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                int jj = t * 8 + r_;
                brow[t] = nullptr;
                if (jj < ne) {
                    int row = UP ? (R.rt[st + jj] >> 3) : (st + jj);
                    brow[t] = (UP ? P.pg : P.inter) + (size_t)row * 4096 + q * 16;
                }
            }
            float acc[4][4];
            #pragma unroll
            for (int t = 0; t < 4; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            for (int band = 0; band < 4; band++) {
                for (int m = 0; m < it.spb; m++) {
                    const unsigned char* sp = slot_wait();
                    int u0 = it.ub + 4 * m, u1 = min(it.ue, u0 + 4);
                    for (int u = u0; u < u1; u++) {
                        const unsigned char* pq = sp + (u - u0) * QB;
                        const int quad = band * 16 + u;
                        uint4 bc[4][2];
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            if (t < nt && brow[t]) { bc[t][0] = ld_ca_v4(brow[t] + quad * 64); bc[t][1] = ld_ca_v4(brow[t] + quad * 64 + 8); }
                            else { bc[t][0] = make_uint4(0, 0, 0, 0); bc[t][1] = make_uint4(0, 0, 0, 0); }
                        }
                        uint4 wv = *(const uint4*)(pq + lane * 16);
                        uint2 sv = *(const uint2*)(pq + 512 + r_ * 8);
                        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                        #pragma unroll
                        for (int jq = 0; jq < 4; jq++) {
                            uint32_t sw = jq < 2 ? sv.x : sv.y;
                            uint32_t b0sel = (jq & 1) * 2;
                            uint32_t s_lo = scale_b(sw, 0x4440u | b0sel);
                            uint32_t s_hi = scale_b(sw, 0x4440u | (b0sel + 1));
                            uint32_t a0, a1, a2, a3;
                            decode8(words[jq], s_lo, s_hi, a0, a1, a2, a3);
                            #pragma unroll
                            for (int t = 0; t < 4; t++) {
                                if (t < nt) {
                                    uint32_t b0 = jq == 0 ? bc[t][0].x : jq == 1 ? bc[t][0].z : jq == 2 ? bc[t][1].x : bc[t][1].z;
                                    uint32_t b1 = jq == 0 ? bc[t][0].y : jq == 1 ? bc[t][0].w : jq == 2 ? bc[t][1].y : bc[t][1].w;
                                    mma16816r(acc[t], a0, a1, a2, a3, b0, b1);
                                }
                            }
                        }
                    }
                    slot_done();
                }
            }
            const bool split = it.np > 1;
            if (split) {
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    if (t < nt) *(float4*)(part + ((size_t)warp * 4 + t) * 128 + lane * 4) = make_float4(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
            }
            int nr_ = min(16, s1 - (s0 + 16 * rd));
            if (nr_ < 16) named_sync(2, 512);
            if (it.p == 0) {
                if (split) {
                    for (int qq = 1; qq < it.np; qq++) {
                        #pragma unroll
                        for (int t = 0; t < 4; t++) {
                            if (t < nt) {
                                float4 v = *(const float4*)(part + ((size_t)(warp + qq) * 4 + t) * 128 + lane * 4);
                                acc[t][0] += v.x; acc[t][1] += v.y; acc[t][2] += v.z; acc[t][3] += v.w;
                            }
                        }
                    }
                }
                const float gsc = gsv[e];
                #pragma unroll
                for (int t = 0; t < 4; t++) {
                    if (t >= nt) continue;
                    #pragma unroll
                    for (int hh = 0; hh < 2; hh++) {
                        int jj = t * 8 + q * 2 + hh;
                        float v0 = acc[t][hh] * gsc, v1 = acc[t][2 + hh] * gsc;
                        float ym = 0.f;
                        if (jj < ne) {
                            int crow = st + jj;
                            if (UP) {
                                int token = R.rt[crow] >> 3;
                                float rsp = tokf[2][token];
                                float gt = v0 * rsp, up = v1 * rsp;
                                P.inter[(size_t)crow * 4096 + qperm(sl * 8 + r_)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
                            } else {
                                int c0 = sl * 16 + r_, c1 = c0 + 8;
                                P.y[(size_t)crow * 4096 + c0] = v0; P.y[(size_t)crow * 4096 + c1] = v1;
                                float z0 = v0 * P.post_w[c0], z1 = v1 * P.post_w[c1];
                                ym = z0 * z0 + z1 * z1;
                            }
                        }
                        if (!UP) {
                            ym += __shfl_xor_sync(0xffffffffu, ym, 4); ym += __shfl_xor_sync(0xffffffffu, ym, 8); ym += __shfl_xor_sync(0xffffffffu, ym, 16);
                            if (r_ == 0 && jj < ne) red_add(P.ymom + st + jj, ym);
                        }
                    }
                }
            }
            if (nr_ < 16) named_sync(2, 512);
        }
    };
    moe_phase(true);
    DBGT(11, 1);
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 5) * 2 : nullptr);
    // ================= phase F: w2 =================
    moe_phase(false);
    DBGT(12, 1);
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 6) * 2 : nullptr);

    // ================= phase F2: moe vector slices (64 columns of 4096 per CTA) =================
    for (int sl = cta; sl < 64; sl += nsm) {
        const int k = sl * 64 + 2 * lane;
        const float2 pw = *(const float2*)(P.post_w + k);
        for (int t = warp; t < T; t += MKW) {
            float ax = 0.f, ay = 0.f;
            for (int s8 = 0; s8 < 8; s8++) {
                int row = R.inv[t * 8 + s8];
                if (row < 0) continue;
                float sc = sh_wts[t * 8 + s8] * rsqrtf(ld_cg(P.ymom + row) * (1.f / 4096.f) + 1e-8f);
                float2 yv = ld_cg2(P.y + (size_t)row * 4096 + k);
                ax += yv.x * pw.x * sc; ay += yv.y * pw.y * sc;
            }
            *(__nv_bfloat162*)(P.moe + (size_t)t * 4096 + k) = __floats2bfloat162_rn(ax, ay);
        }
    }
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 7) * 2 : nullptr);

    // ================= phase G: unpooler =================
    stage_x(P.moe, 4096, PL.p5.band * P.KBu, P.KBu);
    bs_consume(PL.p5, KSBu, P.KBu, P.f, P.nf, nullptr, P.slab_ctr + 288, 256, 2);
    bar_target += nsm; grid_sync(P.bar, bar_target, P.dbg ? P.dbg + ((size_t)cta * 16 + 8) * 2 : nullptr);

    // ================= phase H: outputs =================
    if (tid < T) {
        float m0 = ld_cg(P.mom2 + tid * 4 + 0), m1 = ld_cg(P.mom2 + tid * 4 + 1), m2 = ld_cg(P.mom2 + tid * 4 + 2), m3 = ld_cg(P.mom2 + tid * 4 + 3);
        float rb = rsqrtf(m0 * (1.f / 8192.f) + 1e-8f);
        float rs = rsqrtf((m1 + 2.f * rb * m2 + rb * rb * m3) * (1.f / 8192.f) + 1e-5f);
        tokf[3][tid] = rb; tokf[4][tid] = rs;
    }
    __syncthreads();
    for (int sl = cta; sl < 128; sl += nsm) {
        const int k = sl * 64 + 2 * lane;
        const float2 al = *(const float2*)(P.a1 + k), be = *(const float2*)(P.b1 + k);
        const float2 al2 = *(const float2*)(P.a2 + k), be2 = *(const float2*)(P.b2 + k);
        const float2 gf = *(const float2*)(P.g_postffn + k), gn = *(const float2*)(P.g_next + k);
        for (int t = warp; t < T; t += MKW) {
            float2 sv = *(const float2*)(P.s + (size_t)t * 8192 + k), av = *(const float2*)(P.a + (size_t)t * 8192 + k);
            float rb1 = tokf[0][t];
            float s1x = al.x * sv.x + be.x * av.x * rb1, s1y = al.y * sv.y + be.y * av.y * rb1;
            float fx = 0.f, fy = 0.f;
            if (k < P.nf) { float2 fv = ld_cg2(P.f + (size_t)t * P.nf + k); fx = fv.x * gf.x; fy = fv.y * gf.y; }
            float rb2 = tokf[3][t], rs2 = tokf[4][t];
            float o0 = al2.x * s1x + be2.x * fx * rb2, o1 = al2.y * s1y + be2.y * fy * rb2;
            *(float2*)(P.s2 + (size_t)t * 8192 + k) = make_float2(o0, o1);
            *(__nv_bfloat162*)(P.hid + (size_t)t * 8192 + k) = __floats2bfloat162_rn(o0 * rs2 * gn.x, o1 * rs2 * gn.y);
        }
    }
    if (P.dbg) { __syncthreads(); if (tid == 0) P.dbg[((size_t)cta * 16 + 14) * 2] = gtimer(); }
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
    P.bar = w0; P.batch_ctr = w0 + 32; P.qkv = (float*)(w0 + 64);
    float* z = fp(31);
    const int T = P.T;
    P.slab_ctr = (unsigned*)z; P.mom1 = z + 800; P.mom2 = z + 928; P.pmom = z + 1056; P.ymom = z + 1088;
    P.p = z + 1344; P.logits = P.p + (size_t)T * 4096; P.f = P.logits + (size_t)T * 256;
    P.zbuf = z; P.zcount = 1344 + T * (4096 + 256 + P.nf);
    P.part_o = fp(32); P.part_ml = fp(33);
    P.og = bf(34); P.a = fp(35); P.h = bf(36); P.pg = bf(37); P.inter = bf(38); P.y = fp(39); P.moe = bf(40);
    P.hid = bf(41); P.s2 = fp(42); P.ids = (int*)t[43].data_ptr();
    P.dbg = t.size() > 44 ? (unsigned long long*)t[44].data_ptr() : nullptr;
    auto st = at::cuda::getCurrentCUDAStream();
    if (NT == 1) {
        auto k = mk_kernel<1>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MK_SMEM);
        k<<<P.nsm, 512, MK_SMEM, st>>>(P);
    } else if (NT == 2) {
        auto k = mk_kernel<2>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MK_SMEM);
        k<<<P.nsm, 512, MK_SMEM, st>>>(P);
    } else {
        auto k = mk_kernel<4>;
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, MK_SMEM);
        k<<<P.nsm, 512, MK_SMEM, st>>>(P);
    }
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "mk launch: ", cudaGetErrorString(e));
}
"""
MK_CPP = "void mk_run(std::vector<torch::Tensor> t, std::vector<int64_t> iv, double scale_log2, int64_t NT);"
