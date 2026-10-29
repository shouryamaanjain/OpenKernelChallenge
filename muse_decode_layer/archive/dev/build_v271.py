# v271 = v270 + early routing at T = 1 (knobs _ERT / _ECAP, default off for the A/B):
#  - wgemmc (the fused pooler + router GEMV, rsig != nullptr): every CTA takes its share of the router row blocks first,
#    then its share of the pooler row blocks; its side warp drains the router partial sums (after its escapes), fences
#    and bumps *rsig. Nothing waits for the pooler's end to route any more.
#  - moeprep (clear bit 3): the routing warps poll *rcnt == the pooler grid instead of the PDL wait, route, fence and
#    bump *rflag once per token; the normalization CTAs are unchanged (they wait for the whole pooler).
#  - moe8 (grid bit 45, pre-warm path): the table warp polls *rflag == T instead of the PDL wait (ids by ld.cg), the
#    producer issues up to ecap (grid bits 46-48) stages before the consumers' first token rows; the consumers still
#    wait for moeprep (normalized rows); dependents are released after that wait (as v251).
#  - flags: two int32 words after the attention counters in ws0 (zero at rest: the last boundary re-zeroes ws0).
# usage: python build_v271.py sub_v270.py sub_v271.py
import re, sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


def rep_after(anc, old, new):
    global s
    a = s.index(anc)
    k = s.index(old, a)
    s = s[:k] + new + s[k + len(old):]


# ---------------- fl_drain: phase offset (a CTA drains its segments in two calls)
rep('''template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,
                                    unsigned long long cmask = ~0ull) {''',
    '''template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,
                                    unsigned long long cmask = ~0ull, int f0 = 0) {''')
rep('''    for (int f = 0; f < nseg; f++) {
        mbar_wait(smem_u32(flf), f & 1);''', '''    for (int f = 0; f < nseg; f++) {
        mbar_wait(smem_u32(flf), (f + f0) & 1);''')

# ---------------- wgemmc: router-first unit order + router-done signal
rep('''              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;''',
    '''              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
              int* __restrict__ rsig) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;''')
rep_after('wgemmc_kernel(const __grid_constant__', '''    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    const int pcap = (prew >> 8) & 0xff;   // > 0: at most pcap pre-wait weight tiles in flight
    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);''',
    '''    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    // v271 router-first (rsig != nullptr): this CTA's share of the router row blocks (rows >= N0) comes first, then its
    // share of the pooler row blocks; unit(i) is the i-th unit this CTA streams / consumes
    const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
    const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
    const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);
    const int nr = r1 - r0, nu = nr + u1 - u0;
    auto unit = [&](int i) -> int { return i < nr ? UP + r0 + i : u0 + i - nr; };
    const int pcap = (prew >> 8) & 0xff;   // > 0: at most pcap pre-wait weight tiles in flight
    const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);''')
rep('''                    const uint32_t wb = smem_u32(&wfull[i]);
                    mbar_expect_tx(wb, CT_BYTES);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, wb);
                } else {
                    const uint32_t fb = smem_u32(&full[i]);
                    mbar_expect_tx(fb, CT_BYTES + TN * 128);
                    bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                }
            }
            PDL_WAIT();
            PDL_TRIGGER();
            if (pcap)
                for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);   // the activation tile only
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
                const int u = u0 + i, kc = u % KC;''',
    '''                    const uint32_t wb = smem_u32(&wfull[i]);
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
                const int u = unit(i), kc = u % KC;''')
rep_after('wgemmc_kernel(const __grid_constant__', """    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int e = e0 + lane; e < e1; e += 32) {""", """    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
    if (n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);   // v271: router segments first (staged early)
    for (int e = e0 + lane; e < e1; e += 32) {""")
rep('''    if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);
    return;
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];''', '''    {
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
    float d[TN / 2];''')
rep('''    int i = 0;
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
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {''',
    '''    int i = 0;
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
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {''')
rep('''    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();''',
    '''    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);
}
void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig) {
    const int* eo = esc_off.data_ptr<int>(); const int4* es = (const int4*)esc.data_ptr<int>();
    int* rs = rsig.numel() ? rsig.data_ptr<int>() : nullptr;   // v271 router-first + signal (fused pooler + router only)
    TORCH_CHECK(rs == nullptr || (N0 % 128 == 0 && N > N0), "wgemmc rsig: router rows after the pooler rows");''')
k = s.index('    const int ssel = (int)((prew >> 16) & 3);   // ring depth variant (T <= 8 only)')
e = s.index('\n}\n', k)
blk = s[k:e]
assert blk.count('eo, es, xr);') == 6, blk.count('eo, es, xr);')
s = s[:k] + blk.replace('eo, es, xr);', 'eo, es, xr, rs);') + s[e:]
rep('''void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);''',
    '''void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);''')

# ---------------- moeprep: early routing from the router counter
rep('''__global__ void __launch_bounds__(512, 3) moeprep_kernel(float* p, int ldp, float* logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead, int clear) {''',
    '''__global__ void __launch_bounds__(512, 3) moeprep_kernel(float* p, int ldp, float* logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead, int clear,
        const int* __restrict__ rcnt, int* __restrict__ rflag, int rtarget) {''')
rep('''        if (pass == 0 && (clear & 2)) PDL_TRIGGER();
        if (pass == 1) { PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); }''',
    '''        if (pass == 0 && (clear & 2)) PDL_TRIGGER();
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
        } else if (pass == 1) { PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); }''')
rep('''        if (pass == 1 && lane < 8) {
            ids[gw * 8 + lane] = e;
            wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
        }
    }
}''', '''        if (pass == 1 && lane < 8) {
            ids[gw * 8 + lane] = e;
            wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
        }
        if (pass == 1 && (clear & 8)) {   // v271: this token is routed (moe8's table warp counts tokens)
            __threadfence();
            __syncwarp();
            if (lane == 0) atomicAdd(rflag, 1);
        }
    }
}''')
rep('''             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear) {
    launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),
        (int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
        hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)clear);
}''', '''             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
             torch::Tensor rfl, int64_t rtarget) {
    TORCH_CHECK(!(clear & 8) || (route && rfl.numel() >= 2), "moeprep early routing: flags");
    int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;   // v271: [0] router counter, [1] routed tokens
    launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),
        (int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
        hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)clear,
        (const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget);
}''')
rep('''             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear);''',
    '''             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
             torch::Tensor rfl, int64_t rtarget);''')

# ---------------- moe8: early tables + early first stages
rep('''  int prew2;  // grid bit 44: T <= 8 pre-warm path (v252)
};''', '''  int prew2;  // grid bit 44: T <= 8 pre-warm path (v252)
  const int* rflag;   // grid bit 45 (v271): routed-token count from moeprep's early routing (nullptr: the PDL wait)
  int ecap;           // grid bits 46-48 (v271): stages issued before the consumers' first token rows (early routing)
};''')
rep('''      const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);
      asm volatile("griddepcontrol.wait;" ::: "memory");   // the routing ids from moeprep
      if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      {   // the T <= 8 tables (the default path's warp-0 code)
        const int npairs = p.T * TOPK;
        int v0 = lane < npairs ? __ldg(p.ids + lane) - ls : -1;
        int v1 = lane + 32 < npairs ? __ldg(p.ids + lane + 32) - ls : -1;''',
    '''      const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);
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
        int v1 = lane + 32 < npairs ? (p.rflag ? __ldcg(p.ids + lane + 32) : __ldg(p.ids + lane + 32)) - ls : -1;''')
rep('''        uint64_t pol = pol_first;
        int n = 0;
        auto issue = [&](const uint8_t* src, bool dry) {
          const int slot = n % NSLOT;
          if (!dry && p.cap > 0 && n >= p.cap) {''', '''        uint64_t pol = pol_first;
        int n = 0;
        bool bwait = false;   // v271: the consumers' first token rows not yet waited for (early stages go first)
        auto issue = [&](const uint8_t* src, bool dry) {
          const int slot = n % NSLOT;
          if (!dry && bwait && n >= p.ecap) { mbar_wait(bars_s + BLDB * 8, 0); bwait = false; }
          if (!dry && p.cap > 0 && n >= p.cap) {''')
rep('''          if (k == 0) {
            n = 0;
            mbar_wait(bars_s + TABB * 8, 0);   // tables
            mbar_wait(bars_s + BLDB * 8, 0);   // every consumer's first token-row loads are out (they precede any TMA)
            M8T(54);
          }''', '''          if (k == 0) {
            n = 0;
            mbar_wait(bars_s + TABB * 8, 0);   // tables
            if (p.rflag && p.ecap > 0) bwait = true;   // v271: ecap stages before the token rows (moeprep normalizes)
            else mbar_wait(bars_s + BLDB * 8, 0);   // every consumer's first token-row loads are out (they precede any TMA)
            M8T(54);
          }''')
rep('''          if (k == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows from moeprep
            mbar_wait(bars_s + TABB * 8, 0);''', '''          if (k == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows from moeprep
            if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v271: moeprep done
            mbar_wait(bars_s + TABB * 8, 0);''')
rep('''  p.prew2 = (int)((grid >> 44) & 0x1);    // grid bit 44: pre-warm path (v252)
  grid &= 0xFFFF;''', '''  p.prew2 = (int)((grid >> 44) & 0x1);    // grid bit 44: pre-warm path (v252)
  if ((grid >> 45) & 1) {   // v271 early routing: lg carries the int32 flags ([1] = routed tokens), ecap in bits 46-48
    TORCH_CHECK(pp.numel() == 0 && lg.numel() >= 2 && lg.scalar_type() == at::kInt, "moe8 early routing: flags");
    p.rflag = lg.data_ptr<int>() + 1;
    p.ecap = (int)((grid >> 46) & 0x7);
    TORCH_CHECK(p.prew2 && p.amax == 0 && p.dynpct == 0, "moe8 early routing: the pre-warm path only");
  }
  grid &= 0xFFFF;''')

# ---------------- python: knobs, flags, calls
rep('''_MPETRIGS = 0   # T <= 8 on the moe session's kernel (_MOE8 0): moeprep releases its dependents at entry too (1)''',
    '''_MPETRIGS = 0   # T <= 8 on the moe session's kernel (_MOE8 0): moeprep releases its dependents at entry too (1)
_ERT = int(os.environ.get("MUSE_ERT", "0"))   # v271: T = 1 early routing (router rows first in the pooler, moeprep routes from a counter)
_ECAP = int(os.environ.get("MUSE_ECAP", "2"))   # v271: moe8 stages issued before the consumers' first token rows (0..7)''')
rep('''    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)''',
    '''    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)
    st["nozi"] = torch.zeros(0, device=dev, dtype=torch.int32)''')
rep('''        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)
        assert _BND4_SMALL   # boundary_mc's moment buffers are not zeroed any more''',
    '''        nz = nctr + (-nctr) % 4
        assert nz + 4 <= st["ws0"].numel()
        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]
        counter = ws0[:nctr].view(torch.int32)
        assert _BND4_SMALL   # boundary_mc's moment buffers are not zeroed any more''')
rep('''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''',
    '''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''')
# the pr call's argument list ends at its prew expression: add rsig after it
k = s.index('''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''')
e = s.index('\n', s.index(')', s.index('<< 16))', k)))
line_end = s[k:e]
assert line_end.rstrip().endswith(')'), line_end[-80:]
s = s[:k] + line_end.rstrip()[:-1] + ', rfl[:1] if ert else st["nozi"])' + s[e:]
rep('''            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW)''',
    '''            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0], _QWC_PREW, st["nozi"])''')
rep('''            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPREW | (_OPCAP << 8) | (_OPS << 16))''',
    '''            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPREW | (_OPCAP << 8) | (_OPS << 16), st["nozi"])''')
rep('''        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''',
    '''        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["nozi"])''')
rep('''          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1))''',
    '''          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)''')
rep('''        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1)''',
    '''        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1, st["nozi"], 0)''')
rep('''        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4)''',
    '''        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4, st["nozi"], 0)''')
# moe8 at T = 1 (the moeprep path): flags + early bits
rep('''            m8 = _moe8_mod(_M8FIXV if _m8_fixed_ok() else False)
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])''',
    '''            m8 = _moe8_mod(_M8FIXV if _m8_fixed_ok() else False)
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44)
                        | (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0),
                        _NOZERO[0], rfl if ert else _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])''')
# T > GEMV_MAX_T has no ert / rfl: define them there too (the moeprep / moe8 calls above are T <= 32 only)
rep('''        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        counter = ws0[:nctr].view(torch.int32)
        mom1 = mom2 = mbar = None''', '''        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        ert, rfl = False, st["nozi"]
        counter = ws0[:nctr].view(torch.int32)
        mom1 = mom2 = mbar = None''')

# module names
s = s.replace('"muse_layer_v270"', '"muse_layer_v271"').replace('"muse_layer_v270_attn"', '"muse_layer_v271_attn"')
s = s.replace('"muse_layer_v270_px"', '"muse_layer_v271_px"')
rep('load_inline("muse_layer_v232_m8"', 'load_inline("muse_layer_v271_m8"')
assert '"muse_layer_v271"' in s and 'muse_layer_v271_attn' in s
open(DST, "w").write(s)
print("wrote", DST, len(s))
