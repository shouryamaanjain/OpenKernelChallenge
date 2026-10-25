"""sub_v70 = sub_v68 with the routing (T <= 32) moved from the moe kernel's prologue into the pooler+router GEMV:
every CTA does its share of the router rows first; once a CTA's router partials are drained its side warp releases
a counter; CTAs b < T then wait for all G arrivals and route token b (top-8 of sigmoid(0.177 l) + bias) and write ids /
weights. The moe kernel (rik = 2) reads them before its PDL wait (written two kernels back): its prologue loses the
routing (1.3 us at T=1, 4.4 us at T=32 on H100)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v68.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v70.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


# ---------------- main module: routing helper + route mode in wgemmc
ROUTE = r'''
// Router mode of wgemmc (pooler + router): the last nrb row blocks are the router rows (logits in out1, hi + lo).
struct RouteArgs {
    int nrb;            // 0: plain GEMV
    int* ctr;           // arrivals of CTAs whose router partials are all in (zero at rest)
    const float* bias;  // router bias [256]
    int* ids;           // [T, 8] top-8 expert ids (output)
    float* wts;         // [T, 8] routing weights (output)
};
#define RT8_CAS(a, b) { const uint32_t hi_ = max(a, b), lo_ = min(a, b); a = hi_; b = lo_; }
DEV uint32_t rt8_ord(float f) { uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
// one warp: top-8 of sigmoid(logit * 0.1768) + bias of one token (the moe kernel's routing): lane r < 8 gets pick r
DEV void route8_warp(const float* __restrict__ lg, const float* __restrict__ bias, int lane, int& e_out, float& w_out) {
    float sc[8];
    uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
    #pragma unroll
    for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(lg + k * 32 + lane) * 0.1767766952966369f));
    k0 = (rt8_ord(sc[0] + __ldg(bias + 0 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
    k1 = (rt8_ord(sc[1] + __ldg(bias + 1 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
    k2 = (rt8_ord(sc[2] + __ldg(bias + 2 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
    k3 = (rt8_ord(sc[3] + __ldg(bias + 3 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
    k4 = (rt8_ord(sc[4] + __ldg(bias + 4 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
    k5 = (rt8_ord(sc[5] + __ldg(bias + 5 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
    k6 = (rt8_ord(sc[6] + __ldg(bias + 6 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
    k7 = (rt8_ord(sc[7] + __ldg(bias + 7 * 32 + lane)) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
    RT8_CAS(k0, k1) RT8_CAS(k2, k3) RT8_CAS(k4, k5) RT8_CAS(k6, k7)
    RT8_CAS(k0, k2) RT8_CAS(k1, k3) RT8_CAS(k4, k6) RT8_CAS(k5, k7)
    RT8_CAS(k1, k2) RT8_CAS(k5, k6)
    RT8_CAS(k0, k4) RT8_CAS(k1, k5) RT8_CAS(k2, k6) RT8_CAS(k3, k7)
    RT8_CAS(k2, k4) RT8_CAS(k3, k5)
    RT8_CAS(k1, k2) RT8_CAS(k3, k4) RT8_CAS(k5, k6)
    #pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, k7, st), o1 = __shfl_xor_sync(0xffffffffu, k6, st);
        const uint32_t o2 = __shfl_xor_sync(0xffffffffu, k5, st), o3 = __shfl_xor_sync(0xffffffffu, k4, st);
        const uint32_t o4 = __shfl_xor_sync(0xffffffffu, k3, st), o5 = __shfl_xor_sync(0xffffffffu, k2, st);
        const uint32_t o6 = __shfl_xor_sync(0xffffffffu, k1, st), o7 = __shfl_xor_sync(0xffffffffu, k0, st);
        k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
        k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
        RT8_CAS(k0, k4) RT8_CAS(k1, k5) RT8_CAS(k2, k6) RT8_CAS(k3, k7)
        RT8_CAS(k0, k2) RT8_CAS(k1, k3) RT8_CAS(k4, k6) RT8_CAS(k5, k7)
        RT8_CAS(k0, k1) RT8_CAS(k2, k3) RT8_CAS(k4, k5) RT8_CAS(k6, k7)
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
    e_out = e;
    w_out = __fdividef(sv, tot + 1e-15f);
}
'''
anchor = "constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;"
rep(anchor, anchor + "\n" + ROUTE)
# fl_drain: segment index range [f0, f1)
rep("""template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane) {""",
    """template <int TN> DEV void fl_drain(unsigned char* fl, int f0, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane) {""")
rep("""    for (int f = 0; f < nseg; f++) {
        mbar_wait(smem_u32(flf), f & 1);""", """    for (int f = f0; f < nseg; f++) {
        mbar_wait(smem_u32(flf), f & 1);""")
rep("""        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);""",
    """        if (nu > 0) fl_drain<TN>(fl, 0, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);""")
# wgemmc kernel: route args, two unit ranges
rep("""              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;""", """              const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x, RouteArgs ra) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + BBYTES;""")
a = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
b = s.index("template <int TN, int S>\nstatic void wgemmc_launch(")
k = s[a:b]
k0 = k
def kr(old, new, cnt=1):
    global k
    assert k.count(old) == cnt, (k.count(old), old[:70])
    k = k.replace(old, new)
kr("""    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;""", """    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    // units: this CTA's share of the router rows first (route mode: the last nrb row blocks), then of the rest
    const int R = ra.nrb * KC, P = U - R;
    const int r0 = P + (int)((long)R * blockIdx.x / gridDim.x), r1 = P + (int)((long)R * (blockIdx.x + 1) / gridDim.x);
    const int u0 = (int)((long)P * blockIdx.x / gridDim.x), u1 = (int)((long)P * (blockIdx.x + 1) / gridDim.x);
    const int nr = r1 - r0, nu = nr + u1 - u0;
    auto uof = [&](int i) { return i < nr ? r0 + i : u0 + (i - nr); };""")
kr("""                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            PDL_WAIT();""", """                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)uof(i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            PDL_WAIT();""")
kr("""                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, kc = u % KC;""", """                bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)uof(i) * CT_GSTRIDE, CT_BYTES, fb);
            }
            for (int i = 0; i < npre; i++) {
                const int u = uof(i), kc = u % KC;""")
kr("""                const int u = u0 + i, kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);""", """                const int u = uof(i), kc = u % KC;
                const uint32_t fb = smem_u32(&full[slot]);""")
kr("""    if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane);
    return;
    }""", """    const int nsr = nr > 0 ? (r1 - 1) / KC - r0 / KC + 1 : 0;
    const int nsp = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
    fl_drain<TN>(fl, 0, nsr, out0, out1, T, N0, N1, lane);
    if (ra.nrb > 0) {
        // this CTA's router partials (and its escapes) are in L2: publish; CTAs b < T route token b once all are in
        __syncwarp();
        if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(ra.ctr) : "memory");
        if ((int)blockIdx.x < T) {
            if (lane == 0) {
                int v;
                for (;;) {
                    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ra.ctr) : "memory");
                    if (v >= (int)gridDim.x) break;
                    __nanosleep(32);
                }
            }
            __syncwarp();
            int e; float w;
            route8_warp(out1 + (size_t)blockIdx.x * N1, ra.bias, lane, e, w);
            if (lane < 8) { ra.ids[blockIdx.x * 8 + lane] = e; ra.wts[blockIdx.x * 8 + lane] = w; }
        }
    }
    fl_drain<TN>(fl, nsr, nsr + nsp, out0, out1, T, N0, N1, lane);
    return;
    }""")
kr("""    int i = 0;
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
}""", """    int i = 0;
    for (int pass = 0; pass < 2; pass++) {   // router rows (route mode), then the rest
        const int ua = pass == 0 ? r0 : u0, ub = pass == 0 ? r1 : u1;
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
    }
}""")
s = s[:a] + k + s[b:]
rep("""static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x) {""",
    """static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, RouteArgs ra) {""")
rep("""    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x);""",
    """    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, ra);""")
old_host = s[s.index("void wgemmc(torch::Tensor wpk, torch::Tensor esc_off"):]
old_host = old_host[:old_host.index("\n}\n") + 3]
new_host = old_host.replace("""void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {""", """static void wgemmc_any(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1,
                       int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, RouteArgs ra) {""")
new_host = new_host.replace(", eo, es, xr);", ", eo, es, xr, ra);")
assert new_host.count(", eo, es, xr, ra);") == 4, new_host.count(", eo, es, xr, ra);")
new_host += """void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,
            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {
    RouteArgs ra = {0, nullptr, nullptr, nullptr, nullptr};
    wgemmc_any(wpk, esc_off, esc, x, out0, out1, N, N0, N1, zbuf, prew, ra);
}
// pooler + router with the routing done by the GEMV (nrb router row blocks at the end; ctr: zero-at-rest int)
void wgemmc_route(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1,
                  int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, int64_t nrb, torch::Tensor ctr, torch::Tensor bias,
                  torch::Tensor ids, torch::Tensor wts) {
    RouteArgs ra = {(int)nrb, ctr.data_ptr<int>(), bias.data_ptr<float>(), ids.data_ptr<int>(), wts.data_ptr<float>()};
    wgemmc_any(wpk, esc_off, esc, x, out0, out1, N, N0, N1, zbuf, prew, ra);
}
"""
s = s.replace(old_host, new_host)
rep("""void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route);
void wgemm(""", """void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route);
void wgemmc_route(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1,
                  int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, int64_t nrb, torch::Tensor ctr, torch::Tensor bias,
                  torch::Tensor ids, torch::Tensor wts);
void wgemm(""")
rep('''functions=["wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"],''',
    '''functions=["wgemmc", "wgemmc_route", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"],''')

# ---------------- moe kernel: pre-routed mode (rik = 2)
rep("""  if (p.rik) {
    // M <= 32: route here, before the PDL wait (the logits were written two kernels back); CTA 0 writes the outputs""",
    """  if (p.rik == 2) {
    // M <= 32, routed by the pooler GEMV (two kernels back): ids and weights are readable before the PDL wait
    for (int i = tid; i < npairs; i += NTHREADS) {
      const int le = __ldcg(p.ids + i) - lstart;
      const float w = __ldcg(p.topw + i);
      S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
      S.rtopw[i] = w;
      if (i / TOPK == (int)blockIdx.x) S.ctopw[i % TOPK] = w;  // the combine's weights (<= one token per CTA)
    }
  } else if (p.rik) {
    // M <= 32: route here, before the PDL wait (the logits were written two kernels back); CTA 0 writes the outputs""")

# ---------------- kernel_fn
rep("""        nz = T * QKV_N + nctr
        nz += (-nz) % 4""", """        nz = T * QKV_N + nctr + 1                 # + the router-arrival counter of the pooler GEMV
        nz += (-nz) % 4""")
rep("""        qkv = ws0[:T * QKV_N].view(T, QKV_N)
        counter = ws0[T * QKV_N:].view(torch.int32)""", """        qkv = ws0[:T * QKV_N].view(T, QKV_N)
        counter = ws0[T * QKV_N:].view(torch.int32)
        rctr = counter[nctr:nctr + 1]""")
rep("""        if T <= 128:
            ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)""" if False else
    """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)""",
    """        ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
        wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
        if T <= RIK_MAX_T and _PRERT:
            # the GEMV routes: router rows first, then CTAs b < T route token b (ids / weights two kernels before the moe)
            ext.wgemmc_route(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW,
                             2 * N_EXPERTS // 128, rctr, st["router_bias"], ids, wts)
        else:
            ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW)""")
rep("""    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)""", """    if T > GEMV_MAX_T:
        ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
        wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)""")
rep("""                               logits, st["router_bias"], 1, st["mss"])""", """                               logits, st["router_bias"], 2 if _PRERT else 1, st["mss"])""")
rep("_NOZERO = [None]\n", "_NOZERO = [None]\n_PRERT = int(os.environ.get(\"MUSE_PRERT\", \"1\"))\n", 1)
for a2, b2 in (('"muse_layer_v68"', '"muse_layer_v70"'), ('"muse_layer_v68_attn"', '"muse_layer_v70_attn"'),
               ('"muse_layer_v68_moe"', '"muse_layer_v70_moe"')):
    rep(a2, b2)
open(OUT, "w").write(s)
print("wrote", OUT)
