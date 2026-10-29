# v262 = v261 + the absorbed o-proj at T > 32 (knob _ABSBIG): the pooler / router GEMM over B1 = bf16(gA s) runs on a
# forked graph branch (side stream) concurrently with the attention; the main stream runs the attention and one cuBLAS
# GEMM og x [M; R_hi; R_lo; W_o]^T -> [T, 12800] (P_a | L_a hi | L_a lo | a); moeprep_abs combines (strided inputs,
# separate hi / lo logit rows); bnd5 #1 is gone and bnd5 #2 rebuilds s1 in shared memory.
import sys

SRC, DST = sys.argv[1] if len(sys.argv) > 1 else "sub_v261.py", sys.argv[2] if len(sys.argv) > 2 else "sub_v262.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# ---- moeprep_abs: strided a / ps / pa, optional separate lo logit rows, optional clearing (bit 0 of flags)
rep('''__global__ void __launch_bounds__(512) moeprep_abs_kernel(const float* __restrict__ a, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, float* __restrict__ ps, float* __restrict__ pa,
        const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn, int* __restrict__ ids,
        float* __restrict__ wts, float* __restrict__ rr, int T, int flags) {''',
    '''__global__ void __launch_bounds__(512) moeprep_abs_kernel(const float* __restrict__ a, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, float* __restrict__ ps, float* __restrict__ pa,
        const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn, int* __restrict__ ids,
        float* __restrict__ wts, float* __restrict__ rr, int T, int flags, int lda, int ldps, int ldpa, int lo_off) {
    // v262: a row t at a + t lda; ps / pa rows at t ldps / t ldpa (P in [0, 4096), logits at 4096 (+ lo rows at
    // 4096 + lo_off when lo_off > 0, cuBLAS outputs)); flags bit 0: ps / pa are zero-at-rest accumulators (opk) -> cleared''')
rep('''    for (int q = 0; q < 4; q++) *(float4*)&av[4 * q] = __ldcg((const float4*)(a + (size_t)t * 8192 + f0 + 4 * q));''',
    '''    for (int q = 0; q < 4; q++) *(float4*)&av[4 * q] = __ldcg((const float4*)(a + (size_t)t * lda + f0 + 4 * q));''')
rep('''    float* psr = ps + (size_t)t * 4352;
    float* par = pa + (size_t)t * 4352;''', '''    float* psr = ps + (size_t)t * ldps;
    float* par = pa + (size_t)t * ldpa;''')
rep('''        lgs[k] = warp == 0 ? __ldcg(psr + 4096 + k * 32 + lane) : 0.f;
        lga[k] = warp == 0 ? __ldcg(par + 4096 + k * 32 + lane) : 0.f;''',
    '''        lgs[k] = warp == 0 ? __ldcg(psr + 4096 + k * 32 + lane) + (lo_off ? __ldcg(psr + 4096 + lo_off + k * 32 + lane) : 0.f) : 0.f;
        lga[k] = warp == 0 ? __ldcg(par + 4096 + k * 32 + lane) + (lo_off ? __ldcg(par + 4096 + lo_off + k * 32 + lane) : 0.f) : 0.f;''')
rep('''    reinterpret_cast<float4*>(psr + i0)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(psr + i0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(par + i0)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(par + i0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);''',
    '''    if (flags & 1) {
        reinterpret_cast<float4*>(psr + i0)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(psr + i0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
        reinterpret_cast<float4*>(par + i0)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(par + i0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    }''')
rep('''    for (int k = 0; k < 8; k++) { lg[k] = r2 * (lgs[k] + r1 * lga[k]); psr[4096 + k * 32 + lane] = 0.f; par[4096 + k * 32 + lane] = 0.f; }''',
    '''    for (int k = 0; k < 8; k++) {
        lg[k] = r2 * (lgs[k] + r1 * lga[k]);
        if (flags & 1) { psr[4096 + k * 32 + lane] = 0.f; par[4096 + k * 32 + lane] = 0.f; }
    }''')
rep('''void moeprep_abs(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor ps, torch::Tensor pa,
                 torch::Tensor bias, torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor rr,
                 int64_t T, int64_t flags) {
    launch_pdl(moeprep_abs_kernel,''', '''void moeprep_abs(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor ps, torch::Tensor pa,
                 torch::Tensor bias, torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor rr,
                 int64_t T, int64_t flags) {
    const int lda = (int)a.stride(0), ldps = (int)ps.stride(0), ldpa = (int)pa.stride(0);
    const int lo_off = (flags & 4) ? 256 : 0;   // flags bit 2: separate lo logit rows (cuBLAS outputs)
    if (flags & 8) g_lc_pending = 1;              // flags bit 3: no PDL attribute (after a graph join)
    launch_pdl(moeprep_abs_kernel,''')
rep('''               (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), rr.data_ptr<float>(), (int)T, (int)flags);
}''', '''               (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), rr.data_ptr<float>(), (int)T, (int)(flags & 3),
               lda, ldps, ldpa, lo_off);
}
// v262: B1 = bf16(gA s) for the T > 32 pooler / router GEMM (side stream, plain launch)
__global__ void __launch_bounds__(256) b1conv_kernel(const float* __restrict__ s, const float* __restrict__ gA, __nv_bfloat16* __restrict__ out, int n8) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n8) return;
    const int k = (i * 8) & 8191;
    const float4 s0 = __ldg((const float4*)(s + (size_t)i * 8)), s1 = __ldg((const float4*)(s + (size_t)i * 8 + 4));
    const float4 g0 = __ldg((const float4*)(gA + k)), g1 = __ldg((const float4*)(gA + k + 4));
    __align__(16) __nv_bfloat162 hv[4];
    hv[0] = __floats2bfloat162_rn(s0.x * g0.x, s0.y * g0.y); hv[1] = __floats2bfloat162_rn(s0.z * g0.z, s0.w * g0.w);
    hv[2] = __floats2bfloat162_rn(s1.x * g1.x, s1.y * g1.y); hv[3] = __floats2bfloat162_rn(s1.z * g1.z, s1.w * g1.w);
    *(uint4*)(out + (size_t)i * 8) = *(uint4*)hv;
}
void b1conv(torch::Tensor s, torch::Tensor gA, torch::Tensor out) {
    const int n8 = (int)(s.numel() / 8);
    b1conv_kernel<<<(n8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(s.data_ptr<float>(), gA.data_ptr<float>(),
                                                                                    (__nv_bfloat16*)out.data_ptr(), n8);
}''')
# bnd4_s1: a row stride for bnd5 (the oabs GEMM output); bnd4 keeps stride 8192
rep('''static const float* g_s1_s; static float* g_s1_a; static const float* g_s1_r; static const float* g_s1_al; static const float* g_s1_be;
void bnd4z(''', '''static const float* g_s1_s; static float* g_s1_a; static const float* g_s1_r; static const float* g_s1_al; static const float* g_s1_be;
static int g_s1_lda = 8192;
void bnd4z(''')
rep('''void bnd4_s1(torch::Tensor s_in, torch::Tensor a, torch::Tensor rr, torch::Tensor al1, torch::Tensor be1) {
    g_s1_s = s_in.data_ptr<float>(); g_s1_a = a.data_ptr<float>(); g_s1_r = rr.data_ptr<float>();''',
    '''void bnd4_s1(torch::Tensor s_in, torch::Tensor a, torch::Tensor rr, torch::Tensor al1, torch::Tensor be1) {
    g_s1_lda = (int)a.stride(0);
    g_s1_s = s_in.data_ptr<float>(); g_s1_a = a.data_ptr<float>(); g_s1_r = rr.data_ptr<float>();''')
# the static g_s1_* definitions sit after bnd5 in the file: move the declaration line before bnd5_kernel
decl = '''static const float* g_s1_s; static float* g_s1_a; static const float* g_s1_r; static const float* g_s1_al; static const float* g_s1_be;
static int g_s1_lda = 8192;
'''
rep(decl, '')
rep('''template <int TPC, bool BF>
__global__ void __launch_bounds__(512, TPC == 1 ? 2 : 1) bnd5_kernel(''', decl + '''template <int TPC, bool BF>
__global__ void __launch_bounds__(512, TPC == 1 ? 2 : 1) bnd5_kernel(''')
# bnd5 kernel: s1 rebuild in shared memory
rep('''        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4, int disc) {
    extern __shared__ __align__(128) float rows[];   // [TPC][2][8192]: stream row, b row (BF: bf16 in the first half)''',
    '''        float* __restrict__ s_out, __nv_bfloat16* __restrict__ h_out, int T, float eps_b, float eps_s,
        float4* __restrict__ zp, int zn4, int disc, const float* __restrict__ s1a, int s1lda, const float* __restrict__ s1r,
        const float* __restrict__ s1al, const float* __restrict__ s1be) {
    // s1a != nullptr (v262, absorbed o-proj): each thread turns its features of the landed stream row into
    // s1 = alpha1 s + beta1 r1 a (a: the oabs GEMM output, row stride s1lda; r1 from moeprep_abs) before using them
    extern __shared__ __align__(128) float rows[];   // [TPC][2][8192]: stream row, b row (BF: bf16 in the first half)''')
rep('''            mbar_wait(smem_u32(&bars[2 * j]), 0);
            mbar_wait(smem_u32(&bars[2 * j + 1]), 0);
            const float* sr = rows + (size_t)j * 16384 + e;''', '''            mbar_wait(smem_u32(&bars[2 * j]), 0);
            if (s1a) {
                const float r1 = __ldcg(s1r + t);
                float* sw = rows + (size_t)j * 16384 + e;
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float4 a1 = __ldg((const float4*)(s1al + e + 2048 * q)), b1 = __ldg((const float4*)(s1be + e + 2048 * q));
                    const float4 av = __ldcg((const float4*)(s1a + (size_t)t * s1lda + e + 2048 * q));
                    float4 v = *(float4*)(sw + 2048 * q);
                    v.x = a1.x * v.x + b1.x * (r1 * av.x); v.y = a1.y * v.y + b1.y * (r1 * av.y);
                    v.z = a1.z * v.z + b1.z * (r1 * av.z); v.w = a1.w * v.w + b1.w * (r1 * av.w);
                    *(float4*)(sw + 2048 * q) = v;
                }
            }
            mbar_wait(smem_u32(&bars[2 * j + 1]), 0);
            const float* sr = rows + (size_t)j * 16384 + e;''')
rep('''                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc); }
    if (tpc == 1) BND5_LAUNCH(1)
    else if (tpc == 2) BND5_LAUNCH(2)
    else if (tpc == 3) BND5_LAUNCH(3)
    else BND5_LAUNCH(4)
#undef BND5_LAUNCH''', '''                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc, \\
                   (const float*)g_s1_a, g_s1_lda, g_s1_r, g_s1_al, g_s1_be); }
    if (tpc == 1) BND5_LAUNCH(1)
    else if (tpc == 2) BND5_LAUNCH(2)
    else if (tpc == 3) BND5_LAUNCH(3)
    else BND5_LAUNCH(4)
#undef BND5_LAUNCH
    g_s1_s = nullptr; g_s1_a = nullptr; g_s1_r = nullptr; g_s1_al = nullptr; g_s1_be = nullptr;''')
# g_lc_pending is declared extern inside launch_pdl; moeprep_abs needs it at file scope
rep('''// v260 (absorbed o-proj): MoE input prep. CTA t (512 threads''', '''extern int g_lc_pending;
// v260 (absorbed o-proj): MoE input prep. CTA t (512 threads''')
rep('''void bnd4_s1(torch::Tensor s_in, torch::Tensor a, torch::Tensor rr, torch::Tensor al1, torch::Tensor be1);
void bnd5(''', '''void bnd4_s1(torch::Tensor s_in, torch::Tensor a, torch::Tensor rr, torch::Tensor al1, torch::Tensor be1);
void b1conv(torch::Tensor s, torch::Tensor gA, torch::Tensor out);
void bnd5(''')
rep('''"opk", "moeprep_abs", "bnd4_s1"],''', '''"opk", "moeprep_abs", "bnd4_s1", "b1conv"],''')
rep('_ext = load_inline("muse_layer_v261"', '_ext = load_inline("muse_layer_v262"')

# ---- python: opk path flags (bit 0 = clear), prepare (uncompressed oabs + side stream), kernel_fn T > 32
rep('''            ext.moeprep_abs(a, data["stream"], st["a1"], st["b1"], ps, pa, st["router_bias"], st["g_preexp"], pn, ids, wts, st["rr"], T,
                            (_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1)''',
    '''            ext.moeprep_abs(a, data["stream"], st["a1"], st["b1"], ps, pa, st["router_bias"], st["g_preexp"], pn, ids, wts, st["rr"], T,
                            1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1))''')
rep('''        st["rr"] = torch.zeros(GEMV_MAX_T, dtype=torch.float32, device=dev)''',
    '''        st["rr"] = torch.zeros(SIB_MAX_M, dtype=torch.float32, device=dev)
        if _ABSBIG:   # v262: T > 32: the same rows uncompressed for cuBLAS, and the side stream of the pooler / router GEMM
            st["oabs"] = torch.cat([mabs_k, rhi, rlo, weights["o"]], 0).contiguous()
            st["abs_side"] = torch.cuda.Stream(device=dev)''')
rep('''        del wo32, mabs, rabs''', '''        mabs_k = mabs
        del wo32, rabs''')
rep('''_LT_W = {"qkv": "qkv", "o": "o", "unp": "unpooler", "pr": "pr"}''', '''_LT_W = {"qkv": "qkv", "o": "o", "unp": "unpooler", "pr": "pr", "oabs": "oabs"}''')
rep('''_LT_ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16 if _BF16OUT else torch.float32, "unp": torch.bfloat16 if _BF16OUT else torch.float32, "pr": torch.float32}''',
    '''_LT_ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16 if _BF16OUT else torch.float32, "unp": torch.bfloat16 if _BF16OUT else torch.float32, "pr": torch.float32,
           "oabs": torch.float32}''')
# kernel_fn: fork after the qkv GEMM (T > 32)
rep('''        qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))''',
    '''        qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))
        if _ABS and _ABSBIG and T <= SIB_MAX_M:   # v262: the pooler / router GEMM over B1 on a forked branch
            absb = True
            b1t = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
            prs = torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32)
            cur = torch.cuda.current_stream()
            side = st["abs_side"]
            ev0 = torch.cuda.Event()
            ev0.record(cur)
            side.wait_event(ev0)
            with torch.cuda.stream(side):
                ext.b1conv(data["stream"], st["gA"], b1t)
                _gemm(st, "pr", b1t, prs)
                ev1 = torch.cuda.Event()
                ev1.record(side)''')
rep('''    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))
''', '''    elif absb:
        oo = _gemm(st, "oabs", og, torch.empty((T, 12800), device=dev, dtype=torch.float32))   # P_a | L_a hi | L_a lo | a
        a = oo[:, 4608:]
    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))
''')
rep('''    abs_ = bool(_ABS and T <= _ABSMAXT)''', '''    abs_ = bool(_ABS and T <= _ABSMAXT)
    absb = absb if T > GEMV_MAX_T else False''')
rep('''    occ8, headf, oneh = 0, False, False''', '''    occ8, headf, oneh = 0, False, False
    absb = False''')
rep('''    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM
        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))''',
    '''    elif absb:
        s1 = data["stream"]   # bnd5 #2 rebuilds s1
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM
        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))''')
rep('''    else:
        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))  # [T, 4096 + 256 hi + 256 lo]''',
    '''    elif absb:
        torch.cuda.current_stream().wait_event(ev1)   # join the pooler / router branch
        pr = prs   # (the moe kernel's in-kernel routing input, unused: moeprep_abs routes)
    else:
        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))  # [T, 4096 + 256 hi + 256 lo]''')
rep('''        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4)''',
    '''        ldp = D_EXPERT + 2 * N_EXPERTS
        if absb:   # strided inputs, separate lo logit rows, no PDL attribute after the join
            ext.moeprep_abs(a, data["stream"], st["a1"], st["b1"], prs, oo, st["router_bias"], st["g_preexp"], pn, ids, wts, st["rr"], T, 4 | 8)
        else:
            ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4)''')
rep('''    if abs_:
        ext.bnd4_s1(data["stream"], a, st["rr"], st["a1"], st["b1"])   # armed for the next bnd4 / bnd4z launch''',
    '''    if abs_ or absb:
        ext.bnd4_s1(data["stream"], a, st["rr"], st["a1"], st["b1"])   # armed for the next bnd4 / bnd4z / bnd5 launch''')
rep('''_ABSMAXT = int(os.environ.get("MUSE_ABSMAXT", "8"))   # v261: the absorbed o-proj up to this many tokens (<= 32)''',
    '''_ABSMAXT = int(os.environ.get("MUSE_ABSMAXT", "8"))   # v261: the absorbed o-proj up to this many tokens (<= 32)
_ABSBIG = int(os.environ.get("MUSE_ABSBIG", "1"))   # v262: T > 32: the pooler / router GEMM over B1 on a forked branch''')
open(DST, "w").write(s)
print("wrote", DST, len(s))
