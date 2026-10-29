# v260 = v241 + the absorbed o-proj (T <= 8, knob _ABS): one kernel (opk) streams the pooler / router over
# B1 = bf16((1 + w_ffn) alpha1 s) from launch (no dependency on the attention) and the o-proj with the pooler / router
# folded in ([M; R_hi; R_lo; W_o] x og, M = pooler diag((1 + w_ffn) beta1) W_o) once og lands; moeprep_abs combines
# p = r2 (P_s + r1 P_a), logits = r2 (L_s + r1 L_a) from the boundary moments; bnd4 #1 and the pooler kernel go away;
# bnd4 #2 rebuilds s1 = alpha1 s + beta1 r1 a before its wait.
import sys

SRC, DST = sys.argv[1] if len(sys.argv) > 1 else "sub_v241.py", sys.argv[2] if len(sys.argv) > 2 else "sub_v260.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# ---------------------------------------------------------------------------------------------------------------
# CUDA: opk + moeprep_abs, after wgemmc's host function
OPK = r'''
// ---------------------------------------------------------------------------------------------
// opk (v260, T <= 8): the o-proj with the pooler and the router absorbed. One kernel, two 12-bit weight streams:
//   P: [pooler; router_hi; router_lo] (4608 x 8192) x B1, B1 = bf16(gA s), gA = (1 + w_ffn) alpha1 -> ps [T][4352] (P_s | L_s)
//   O: [M; R_hi; R_lo; W_o] (12800 x 1024) x og, M = pooler diag(gB) W_o, R = router diag(gB) W_o, gB = (1 + w_ffn) beta1
//      -> pa [T][4352] (P_a | L_a) and a [T][8192]
// h = r2 (1 + w_ffn)(alpha1 s + beta1 r1 a) with the per-token scalars r1 = 1/rms(a), r2 = 1/rms(s1), so pooler h =
// r2 (P_s + r1 P_a) and router h = r2 (L_s + r1 L_a): moeprep_abs combines them once a is known. The P stream needs
// nothing from the attention and streams from launch (the pooler's 58 MB move into the attention / o-proj time); the
// O tiles are prefetched into their own ring and run as soon as og lands (each consumer warpgroup checks the O ring
// between P units). Warps 0-7: consumers (WG0 rows 0-63, WG1 rows 64-127 of each 128-row tile). Warp 8: P producer.
// Warp 9: O producer (the PDL wait, then the og tiles). Warp 10: the escapes of both streams. Split-K partial sums go
// out by red.add from the consumer registers at each row-block change (the three outputs are zero at rest:
// moeprep_abs clears ps / pa, bnd4 #2 clears a).
// ---------------------------------------------------------------------------------------------
DEV bool mbar_test(uint32_t bar, uint32_t phase) {
    uint32_t ok;
    asm volatile("{\n.reg .pred P;\nmbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}"
                 : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
    return ok != 0;
}
// stream row r, token t: P rows < 4096 -> ps[t][r], router rows (hi then lo) -> ps[t][4096 + (r - 4096) % 256];
// O rows likewise into pa, W_o rows (>= 4608) -> a[t][r - 4608]
DEV float* opk_dst(bool o, int r, int t, float* ps, float* pa, float* a) {
    if (o && r >= 4608) return a + (size_t)t * 8192 + (r - 4608);
    return (o ? pa : ps) + (size_t)t * 4352 + (r < 4096 ? r : 4096 + ((r - 4096) & 255));
}
template <int TN> DEV void opk_flush(float* d, bool o, int rb, int wg, int wi, int lane, int T, float* ps, float* pa, float* a) {
    const int rowb = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
    #pragma unroll
    for (int j = 0; j < TN / 8; j++) {
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int t = j * 8 + (lane & 3) * 2 + c;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                if (t < T) red_add(opk_dst(o, rowb + h * 8, t, ps, pa, a), d[j * 4 + h * 2 + c]);
                d[j * 4 + h * 2 + c] = 0.f;
            }
        }
    }
}
template <int TN, int SP, int SO>
__global__ void __launch_bounds__(352, 1)
opk_kernel(const __grid_constant__ CUtensorMap pmap, const __grid_constant__ CUtensorMap omap,
           const unsigned char* __restrict__ wP, const int* __restrict__ eoP, const int4* __restrict__ esP,
           const unsigned char* __restrict__ wO, const int* __restrict__ eoO, const int4* __restrict__ esO,
           const float* __restrict__ s, const float* __restrict__ gA, __nv_bfloat16* __restrict__ b1,
           const __nv_bfloat16* __restrict__ og, float* __restrict__ ps, float* __restrict__ pa, float* __restrict__ a, int T) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    __shared__ int dec[2][2];   // per warpgroup, per parity: 1 = the next unit is an O unit
    constexpr int XB = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + XB;
    constexpr int KCP = 128, UP = 36 * KCP, KCO = 16, UO = 100 * KCO;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    unsigned char* sP = smem;
    unsigned char* sO = smem + SP * STG;
    uint64_t* pfull = (uint64_t*)(smem + (SP + SO) * STG);
    uint64_t* pempty = pfull + SP;
    uint64_t* ofull = pempty + SP;
    uint64_t* oempty = ofull + SO;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = gridDim.x, bx = blockIdx.x;
    const int p0 = (int)((long)UP * bx / G), nP = (int)((long)UP * (bx + 1) / G) - p0;
    const int o0 = (int)((long)UO * bx / G), nO = (int)((long)UO * (bx + 1) / G) - o0;
    const int npreP = nP < SP ? nP : SP, npreO = nO < SO ? nO : SO;
    if (tid == 0) {
        for (int i = 0; i < SP; i++) { mbar_init(smem_u32(&pfull[i]), 1); mbar_init(smem_u32(&pempty[i]), 2); }
        for (int i = 0; i < SO; i++) { mbar_init(smem_u32(&ofull[i]), 1); mbar_init(smem_u32(&oempty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 9 && lane == 0) {   // the O tiles first: they are on the critical path once the attention ends
        for (int i = 0; i < npreO; i++) {
            const uint32_t fb = smem_u32(&ofull[i]);
            mbar_expect_tx(fb, CT_BYTES + TN * 128);
            bulk_g2s(smem_u32(sO + i * STG), wO + (size_t)(o0 + i) * CT_GSTRIDE, CT_BYTES, fb);
        }
    }
    if (warp == 8 && lane == 0) {
        for (int i = 0; i < npreP; i++) {
            const uint32_t fb = smem_u32(&pfull[i]);
            mbar_expect_tx(fb, CT_BYTES + TN * 128);
            bulk_g2s(smem_u32(sP + i * STG), wP + (size_t)(p0 + i) * CT_GSTRIDE, CT_BYTES, fb);
        }
    }
    // B1 = bf16(gA s) for this CTA's P k chunks (nP consecutive chunks mod 128; CTAs sharing a chunk write equal values)
    {
        const int nch = nP < KCP ? nP : KCP, kc0 = p0 % KCP;
        for (int w = tid; w < nch * T * 8; w += blockDim.x) {
            const int q = w & 7, t = (w >> 3) % T, c = (w >> 3) / T;
            const int k = ((kc0 + c) % KCP) * 64 + q * 8;
            const float4 s0 = __ldg((const float4*)(s + (size_t)t * 8192 + k)), s1 = __ldg((const float4*)(s + (size_t)t * 8192 + k + 4));
            const float4 g0 = __ldg((const float4*)(gA + k)), g1 = __ldg((const float4*)(gA + k + 4));
            __align__(16) __nv_bfloat162 hv[4];
            hv[0] = __floats2bfloat162_rn(s0.x * g0.x, s0.y * g0.y); hv[1] = __floats2bfloat162_rn(s0.z * g0.z, s0.w * g0.w);
            hv[2] = __floats2bfloat162_rn(s1.x * g1.x, s1.y * g1.y); hv[3] = __floats2bfloat162_rn(s1.z * g1.z, s1.w * g1.w);
            *(uint4*)(b1 + (size_t)t * 8192 + k) = *(uint4*)hv;
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");   // generic writes -> this CTA's TMA reads
    }
    __syncthreads();
    if (warp == 8) {   // P producer
        if (lane == 0) {
            for (int i = 0; i < npreP; i++) tma_2d(smem_u32(sP + i * STG + CT_SLOT), &pmap, ((p0 + i) % KCP) * 64, 0, smem_u32(&pfull[i]));
            for (int i = npreP; i < nP; i++) {
                const int slot = i % SP;
                mbar_wait(smem_u32(&pempty[slot]), ((i / SP) - 1) & 1);
                const uint32_t fb = smem_u32(&pfull[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(sP + slot * STG), wP + (size_t)(p0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(sP + slot * STG + CT_SLOT), &pmap, ((p0 + i) % KCP) * 64, 0, fb);
            }
        }
        return;
    }
    if (warp == 9) {   // O producer: after the attention, the og tiles of the prefetched stages, then the rest
        if (lane == 0) {
            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = 0; i < npreO; i++) tma_2d(smem_u32(sO + i * STG + CT_SLOT), &omap, ((o0 + i) % KCO) * 64, 0, smem_u32(&ofull[i]));
            for (int i = npreO; i < nO; i++) {
                const int slot = i % SO;
                mbar_wait(smem_u32(&oempty[slot]), ((i / SO) - 1) & 1);
                const uint32_t fb = smem_u32(&ofull[slot]);
                mbar_expect_tx(fb, CT_BYTES + TN * 128);
                bulk_g2s(smem_u32(sO + slot * STG), wO + (size_t)(o0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                tma_2d(smem_u32(sO + slot * STG + CT_SLOT), &omap, ((o0 + i) % KCO) * 64, 0, fb);
            }
        }
        return;
    }
    if (warp == 10) {   // escapes: out[t][row] += (w - v) x[t][k] (v = the decoded stand-in), split evenly over the grid
        {
            const int etot = eoP[UP], e0 = (int)((long)etot * bx / G), e1 = (int)((long)etot * (bx + 1) / G);
            for (int e = e0 + lane; e < e1; e += 32) {
                const int4 r = esP[e];
                const float dv = __int_as_float(r.z) - __int_as_float(r.w), g = __ldg(gA + r.y);
                for (int t = 0; t < T; t++) {   // B1 exactly as the tiles saw it
                    const float xv = __bfloat162float(__float2bfloat16_rn(__ldg(s + (size_t)t * 8192 + r.y) * g));
                    red_add(opk_dst(false, r.x, t, ps, pa, a), dv * xv);
                }
            }
        }
        PDL_WAIT();
        {
            const int etot = eoO[UO], e0 = (int)((long)etot * bx / G), e1 = (int)((long)etot * (bx + 1) / G);
            for (int e = e0 + lane; e < e1; e += 32) {
                const int4 r = esO[e];
                const float dv = __int_as_float(r.z) - __int_as_float(r.w);
                for (int t = 0; t < T; t++) red_add(opk_dst(true, r.x, t, ps, pa, a), dv * __bfloat162float(og[(size_t)t * 1024 + r.y]));
            }
        }
        return;
    }
    // consumers (warps 0-7)
    const int wg = warp >> 2, wi = warp & 3;
    float dP[TN / 2], dO[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) { dP[j] = 0.f; dO[j] = 0.f; }
    uint32_t A[4][4];
    int iP = 0, iO = 0, rbP = -1, rbO = -1, it = 0;
    while (iP < nP || iO < nO) {
        // warpgroup-uniform choice (wgmma is warpgroup-collective): an O unit if its stage has landed (or no P is left)
        if (wi == 0 && lane == 0)
            dec[wg][it & 1] = (iO < nO && (iP >= nP || mbar_test(smem_u32(&ofull[iO % SO]), (iO / SO) & 1))) ? 1 : 0;
        asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
        const bool o = dec[wg][it & 1] != 0;
        ++it;
        if (o) {
            const int u = o0 + iO, rb = u / KCO, slot = iO % SO;
            if (rb != rbO) { if (rbO >= 0) opk_flush<TN>(dO, true, rbO, wg, wi, lane, T, ps, pa, a); rbO = rb; }
            mbar_wait(smem_u32(&ofull[slot]), (iO / SO) & 1);
            const unsigned char* tp = sO + slot * STG;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = smem_u32(tp + CT_SLOT);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) wgmma_rs<TN>(dO, A[k], make_desc_k(b0 + k * 32));
            wg_commit();
            wg_wait<0>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&oempty[slot]));
            ++iO;
        } else {
            const int u = p0 + iP, rb = u / KCP, slot = iP % SP;
            if (rb != rbP) { if (rbP >= 0) opk_flush<TN>(dP, false, rbP, wg, wi, lane, T, ps, pa, a); rbP = rb; }
            mbar_wait(smem_u32(&pfull[slot]), (iP / SP) & 1);
            const unsigned char* tp = sP + slot * STG;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = smem_u32(tp + CT_SLOT);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) wgmma_rs<TN>(dP, A[k], make_desc_k(b0 + k * 32));
            wg_commit();
            wg_wait<0>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&pempty[slot]));
            ++iP;
        }
    }
    if (rbP >= 0) opk_flush<TN>(dP, false, rbP, wg, wi, lane, T, ps, pa, a);
    if (rbO >= 0) opk_flush<TN>(dO, true, rbO, wg, wi, lane, T, ps, pa, a);
}
void opk(torch::Tensor wP, torch::Tensor eoP, torch::Tensor esP, torch::Tensor wO, torch::Tensor eoO, torch::Tensor esO,
         torch::Tensor s, torch::Tensor gA, torch::Tensor b1, torch::Tensor og, torch::Tensor ps, torch::Tensor pa, torch::Tensor a,
         int64_t grid) {
    const int T = og.size(0);
    TORCH_CHECK(T <= 8 && wP.size(0) == 36 * 128 && wO.size(0) == 100 * 16, "opk: T <= 8, pr_c / oa_c tiles");
    CUtensorMap pm, om;
    make_map_rows(&pm, b1.data_ptr(), T, 8192, 8);
    make_map_rows(&om, og.data_ptr(), T, 1024, 8);
    constexpr int SP = 6, SO = 8, STG = CT_SLOT + 1024;
    const size_t sm = (size_t)(SP + SO) * STG + 2 * (SP + SO) * 8 + 1024;
    auto k = opk_kernel<8, SP, SO>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    launch_pdl(k, dim3((int)grid), dim3(352), sm, at::cuda::getCurrentCUDAStream(), pm, om,
               (const unsigned char*)wP.data_ptr(), (const int*)eoP.data_ptr<int>(), (const int4*)esP.data_ptr<int>(),
               (const unsigned char*)wO.data_ptr(), (const int*)eoO.data_ptr<int>(), (const int4*)esO.data_ptr<int>(),
               (const float*)s.data_ptr<float>(), (const float*)gA.data_ptr<float>(), (__nv_bfloat16*)b1.data_ptr(),
               (const __nv_bfloat16*)og.data_ptr(), ps.data_ptr<float>(), pa.data_ptr<float>(), a.data_ptr<float>(), T);
}
'''
anchor = "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N,\n            int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew) {"
i = s.index(anchor)
j = s.index("\n}\n", i) + 3
s = s[:j] + OPK + s[j:]

# ---------------------------------------------------------------------------------------------------------------
# moeprep_abs after moeprep's host function
MPA = r'''
// v260 (absorbed o-proj): MoE input prep. CTA t (512 threads, 16 boundary features each): the boundary moments of
// token t (m0 = |a|^2, m1 = |alpha1 s|^2, m2 = <alpha1 s, beta1 a>, m3 = |beta1 a|^2; s and the weights load before the
// wait), r1 = rsqrt(m0 / 8192 + 1e-8), r2 = rsqrt((m1 + 2 r1 m2 + r1^2 m3) / 8192 + 1e-5); p = r2 (P_s + r1 P_a) ->
// pn = bf16(rms(p) gain); warp 0 routes logits = r2 (L_s + r1 L_a) (moeprep's top 8). ps / pa are cleared (zero at
// rest); r1 -> rr[t] (bnd4 #2 rebuilds s1 from it).
DEV void block_sum4(float* v, float* sh) {   // sh: 4 x 32 floats; every thread gets the four block sums
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = warp_sum(v[i]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < 4; i++) sh[i * 32 + warp] = v[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; i++) v[i] = warp_sum(lane < nw ? sh[i * 32 + lane] : 0.f);
}
__global__ void __launch_bounds__(512) moeprep_abs_kernel(const float* __restrict__ a, const float* __restrict__ s,
        const float* __restrict__ alpha, const float* __restrict__ beta, float* __restrict__ ps, float* __restrict__ pa,
        const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn, int* __restrict__ ids,
        float* __restrict__ wts, float* __restrict__ rr, int T, int flags) {
    __shared__ float sh[4 * 32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int f0 = tid * 16, i0 = tid * 8;
    float al[16], be[16], sv[16];
    #pragma unroll
    for (int q = 0; q < 4; q++) {
        *(float4*)&al[4 * q] = __ldg((const float4*)(alpha + f0 + 4 * q));
        *(float4*)&be[4 * q] = __ldg((const float4*)(beta + f0 + 4 * q));
        *(float4*)&sv[4 * q] = __ldg((const float4*)(s + (size_t)t * 8192 + f0 + 4 * q));
    }
    const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
    float bi[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) bi[k] = warp == 0 ? __ldg(bias + k * 32 + lane) : 0.f;
    float m[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 16; k++) { sv[k] *= al[k]; m[1] += sv[k] * sv[k]; }   // sv = alpha1 s
    if (flags & 2) PDL_TRIGGER();   // release the moe kernel at entry (it reads nothing of ours before its own wait)
    PDL_WAIT(); if (!(flags & 2)) PDL_TRIGGER();
    float* psr = ps + (size_t)t * 4352;
    float* par = pa + (size_t)t * 4352;
    float av[16], vs[8], va[8], lgs[8], lga[8];
    #pragma unroll
    for (int q = 0; q < 4; q++) *(float4*)&av[4 * q] = __ldcg((const float4*)(a + (size_t)t * 8192 + f0 + 4 * q));
    *(float4*)&vs[0] = __ldcg((const float4*)(psr + i0)); *(float4*)&vs[4] = __ldcg((const float4*)(psr + i0 + 4));
    *(float4*)&va[0] = __ldcg((const float4*)(par + i0)); *(float4*)&va[4] = __ldcg((const float4*)(par + i0 + 4));
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        lgs[k] = warp == 0 ? __ldcg(psr + 4096 + k * 32 + lane) : 0.f;
        lga[k] = warp == 0 ? __ldcg(par + 4096 + k * 32 + lane) : 0.f;
    }
    #pragma unroll
    for (int k = 0; k < 16; k++) { const float b = be[k] * av[k]; m[0] += av[k] * av[k]; m[2] += sv[k] * b; m[3] += b * b; }
    block_sum4(m, sh);
    const float r1 = rsqrtf(m[0] * (1.f / 8192.f) + 1e-8f);
    const float r2 = rsqrtf((m[1] + 2.f * r1 * m[2] + r1 * r1 * m[3]) * (1.f / 8192.f) + 1e-5f);
    float v[8], ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) { v[k] = r2 * (vs[k] + r1 * va[k]); ss += v[k] * v[k]; }
    reinterpret_cast<float4*>(psr + i0)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(psr + i0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    reinterpret_cast<float4*>(par + i0)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(par + i0)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
    const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
    __align__(16) __nv_bfloat162 hv[4];
    hv[0] = __floats2bfloat162_rn(v[0] * r * g0.x, v[1] * r * g0.y);
    hv[1] = __floats2bfloat162_rn(v[2] * r * g0.z, v[3] * r * g0.w);
    hv[2] = __floats2bfloat162_rn(v[4] * r * g1.x, v[5] * r * g1.y);
    hv[3] = __floats2bfloat162_rn(v[6] * r * g1.z, v[7] * r * g1.w);
    *(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
    if (tid == 0) rr[t] = r1;
    if (warp != 0) return;
    float lg[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) { lg[k] = r2 * (lgs[k] + r1 * lga[k]); psr[4096 + k * 32 + lane] = 0.f; par[4096 + k * 32 + lane] = 0.f; }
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
    MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
    MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
    MP_CAS(k1, k2) MP_CAS(k5, k6)
    MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
    MP_CAS(k2, k4) MP_CAS(k3, k5)
    MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
    #pragma unroll
    for (int sft = 1; sft < 32; sft <<= 1) {
        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, k7, sft), o1 = __shfl_xor_sync(0xffffffffu, k6, sft);
        const uint32_t o2 = __shfl_xor_sync(0xffffffffu, k5, sft), o3 = __shfl_xor_sync(0xffffffffu, k4, sft);
        const uint32_t o4 = __shfl_xor_sync(0xffffffffu, k3, sft), o5 = __shfl_xor_sync(0xffffffffu, k2, sft);
        const uint32_t o6 = __shfl_xor_sync(0xffffffffu, k1, sft), o7 = __shfl_xor_sync(0xffffffffu, k0, sft);
        k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
        k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
        MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
        MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
        MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
    }
    uint32_t mine = k0;
    mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
    mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
    mine = lane == 7 ? k7 : mine;
    const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
    float svv = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const float x = __shfl_sync(0xffffffffu, sc[k], owner);
        svv = slot == k ? x : svv;
    }
    float tot = lane < 8 ? svv : 0.f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    if (lane < 8) {
        ids[t * 8 + lane] = e;
        wts[t * 8 + lane] = __fdividef(svv, tot + 1e-15f);
    }
}
void moeprep_abs(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor ps, torch::Tensor pa,
                 torch::Tensor bias, torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor rr,
                 int64_t T, int64_t flags) {
    launch_pdl(moeprep_abs_kernel, dim3((int)T), dim3(512), 0, at::cuda::getCurrentCUDAStream(), (const float*)a.data_ptr<float>(),
               (const float*)s.data_ptr<float>(), (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(),
               ps.data_ptr<float>(), pa.data_ptr<float>(), (const float*)bias.data_ptr<float>(), (const float*)gain.data_ptr<float>(),
               (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), rr.data_ptr<float>(), (int)T, (int)flags);
}
// bnd4 #2's s1 source for the next bnd4 / bnd4z launch (v260): s1 = alpha1 s_in + beta1 rr[t] a, a cleared
static const float* g_s1_s = nullptr; static float* g_s1_a = nullptr;
static const float* g_s1_r = nullptr; static const float* g_s1_al = nullptr; static const float* g_s1_be = nullptr;
void bnd4_s1(torch::Tensor s_in, torch::Tensor a, torch::Tensor rr, torch::Tensor al1, torch::Tensor be1) {
    g_s1_s = s_in.data_ptr<float>(); g_s1_a = a.data_ptr<float>(); g_s1_r = rr.data_ptr<float>();
    g_s1_al = al1.data_ptr<float>(); g_s1_be = be1.data_ptr<float>();
}
'''
anchor = "void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,\n             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear) {"
i = s.index(anchor)
j = s.index("\n}\n", i) + 3
s = s[:j] + MPA + s[j:]

# ---------------------------------------------------------------------------------------------------------------
# bnd4_kernel: optional s1 rebuild (v260)
rep("""        const float* __restrict__ zwts, const int* __restrict__ zids, const int* __restrict__ zls,
        float* __restrict__ zr) {
    // zY != nullptr (z-mode, build_v179.py)""",
    """        const float* __restrict__ zwts, const int* __restrict__ zids, const int* __restrict__ zls,
        float* __restrict__ zr, const float* __restrict__ s_in, float* a_in, const float* __restrict__ rr,
        const float* __restrict__ al1, const float* __restrict__ be1) {
    // s_in != nullptr (v260, absorbed o-proj): s1 = alpha1 s_in + beta1 rr[t] a_in, rebuilt before the wait (a_in and rr are
    // three and four kernels back: complete at launch); a_in is the o-proj's zero-at-rest accumulator, cleared here
    // zY != nullptr (z-mode, build_v179.py)""")
rep("""    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T) ld8cg(sv[j], s + (size_t)(t0 + j) * 8192 + e);
        else {
            #pragma unroll
            for (int k = 0; k < 8; k++) sv[j][k] = 0.f;
        }
    }
    // z-mode: the slots' ids""", """    if (s_in) {
        float a1v[8], b1v[8];
        ld8(a1v, al1 + e); ld8(b1v, be1 + e);
        #pragma unroll
        for (int j = 0; j < TPC; j++) {
            if (t0 + j < T) {
                float si[8], ai[8];
                ld8cg(si, s_in + (size_t)(t0 + j) * 8192 + e); ld8cg(ai, a_in + (size_t)(t0 + j) * 8192 + e);
                const float r1 = __ldcg(rr + t0 + j);
                #pragma unroll
                for (int k = 0; k < 8; k++) sv[j][k] = a1v[k] * si[k] + b1v[k] * (r1 * ai[k]);
                float4* ap = reinterpret_cast<float4*>(a_in + (size_t)(t0 + j) * 8192 + e);
                ap[0] = make_float4(0.f, 0.f, 0.f, 0.f); ap[1] = make_float4(0.f, 0.f, 0.f, 0.f);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; k++) sv[j][k] = 0.f;
            }
        }
    } else {
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T) ld8cg(sv[j], s + (size_t)(t0 + j) * 8192 + e);
        else {
            #pragma unroll
            for (int k = 0; k < 8; k++) sv[j][k] = 0.f;
        }
    }
    }
    // z-mode: the slots' ids""")
# launch sites: pass the armed s1 source, then disarm (bnd4_s1 must precede its kernel in the source: declare)
rep("""void bnd4z(torch::Tensor Y, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
           torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, torch::Tensor ss, torch::Tensor wts,
           torch::Tensor ids, torch::Tensor ls, torch::Tensor z) {""",
    """static const float* g_s1_s; static float* g_s1_a; static const float* g_s1_r; static const float* g_s1_al; static const float* g_s1_be;
void bnd4z(torch::Tensor Y, torch::Tensor gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext,
           torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, torch::Tensor ss, torch::Tensor wts,
           torch::Tensor ids, torch::Tensor ls, torch::Tensor z) {""")
rep("""               (const int*)ids.data_ptr<int>(), (const int*)ls.data_ptr<int>(), z.data_ptr<float>());
}""", """               (const int*)ids.data_ptr<int>(), (const int*)ls.data_ptr<int>(), z.data_ptr<float>(), g_s1_s, g_s1_a, g_s1_r, g_s1_al, g_s1_be);
    g_s1_s = nullptr; g_s1_a = nullptr; g_s1_r = nullptr; g_s1_al = nullptr; g_s1_be = nullptr;
}""")
rep("""                   (float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr);""",
    """                   (float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr,
                   g_s1_s, g_s1_a, g_s1_r, g_s1_al, g_s1_be);""", cnt=3)
rep("""        launch_pdl(bfb ? bnd4_kernel<1, true> : bnd4_kernel<1, false>, grid, dim3(256), 0, st, bp, nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc,
                   (float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr,
                   g_s1_s, g_s1_a, g_s1_r, g_s1_al, g_s1_be);
}""", """        launch_pdl(bfb ? bnd4_kernel<1, true> : bnd4_kernel<1, false>, grid, dim3(256), 0, st, bp, nb, gbp, s.data_ptr<float>(), alpha.data_ptr<float>(),
                   beta.data_ptr<float>(), gnext.data_ptr<float>(), s_out.data_ptr<float>(), hp, T, (float)eps_b, (float)eps_s, zp, zn4, (int)disc,
                   (float*)nullptr, (float*)nullptr, (const float*)nullptr, (const int*)nullptr, (const int*)nullptr, (float*)nullptr,
                   g_s1_s, g_s1_a, g_s1_r, g_s1_al, g_s1_be);
    g_s1_s = nullptr; g_s1_a = nullptr; g_s1_r = nullptr; g_s1_al = nullptr; g_s1_be = nullptr;
}""")
# the static definitions come later in the file (after moeprep): the forward declarations above must not be definitions
# twice -> turn the later ones into plain assignments-free definitions of the same objects
rep("""static const float* g_s1_s = nullptr; static float* g_s1_a = nullptr;
static const float* g_s1_r = nullptr; static const float* g_s1_al = nullptr; static const float* g_s1_be = nullptr;
void bnd4_s1(""", """void bnd4_s1(""")

# C++ declarations + module function list
rep("""void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void bnd5(""", """void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void opk(torch::Tensor wP, torch::Tensor eoP, torch::Tensor esP, torch::Tensor wO, torch::Tensor eoO, torch::Tensor esO,
         torch::Tensor s, torch::Tensor gA, torch::Tensor b1, torch::Tensor og, torch::Tensor ps, torch::Tensor pa, torch::Tensor a,
         int64_t grid);
void moeprep_abs(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor ps, torch::Tensor pa,
                 torch::Tensor bias, torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, torch::Tensor rr,
                 int64_t T, int64_t flags);
void bnd4_s1(torch::Tensor s_in, torch::Tensor a, torch::Tensor rr, torch::Tensor al1, torch::Tensor be1);
void bnd5(""")
rep('''"lts_run", "lc_edge", "wgemmz", "bnd4z"],''', '''"lts_run", "lc_edge", "wgemmz", "bnd4z", "opk", "moeprep_abs", "bnd4_s1"],''')
rep('_ext = load_inline("muse_layer_v232"', '_ext = load_inline("muse_layer_v260"')

# ---------------------------------------------------------------------------------------------------------------
# prepare: the absorbed weights
rep('''    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
''', '''    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
    if _ABS:   # v260: [M; R_hi; R_lo; W_o] for opk (M = pooler diag(gB) W_o, R = router diag(gB) W_o, gB = (1 + w_ffn) beta1)
        gB = st["g_preffn"] * st["b1"]
        wo32 = weights["o"].float()
        mabs = ((weights["pooler"].float() * gB[None, :]) @ wo32).to(torch.bfloat16)
        rabs = (weights["router"].double() * gB.double()[None, :]) @ wo32.double()
        rhi = rabs.float().to(torch.bfloat16)
        rlo = (rabs - rhi.double()).float().to(torch.bfloat16)
        st["oa_c"] = _ct_compress(torch.cat([mabs, rhi, rlo, weights["o"]], 0).contiguous())
        del wo32, mabs, rabs
        st["gA"] = (st["g_preffn"] * st["a1"]).contiguous()
        st["absB1"] = torch.zeros((8, HIDDEN), dtype=torch.bfloat16, device=dev)
        st["abs_acc"] = torch.zeros(8 * HIDDEN + 2 * 8 * 4352, dtype=torch.float32, device=dev)   # a | ps | pa: zero at rest
        st["rr"] = torch.zeros(8, dtype=torch.float32, device=dev)
''')

# ---------------------------------------------------------------------------------------------------------------
# kernel_fn
rep('''    if T <= GEMV_MAX_T:
        # T <= 8 sliding: the o-proj's weight prefetch starts 3 us into the short, latency-bound attention (after its
''', '''    abs_ = bool(_ABS and T <= 8)
    if abs_:   # v260: the absorbed o-proj (opk): o-proj + pooler + router in one kernel; no bnd4 #1, no pooler kernel
        acc = st["abs_acc"]
        a = acc[:T * HIDDEN].view(T, HIDDEN)
        ps = acc[8 * HIDDEN:8 * HIDDEN + T * 4352].view(T, 4352)
        pa = acc[8 * HIDDEN + 8 * 4352:8 * HIDDEN + 8 * 4352 + T * 4352].view(T, 4352)
        ext.opk(*st["pr_c"], *st["oa_c"], data["stream"], st["gA"], st["absB1"], og, ps, pa, a,
                (_ABSG if window else _ABSGF))
    elif T <= GEMV_MAX_T:
        # T <= 8 sliding: the o-proj's weight prefetch starts 3 us into the short, latency-bound attention (after its
''')
rep('''    if T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])
    elif T <= GEMV_MAX_T:''', '''    if abs_:
        s1 = data["stream"]   # bnd4 #2 rebuilds s1 (bnd4_s1)
    elif T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])
    elif T <= GEMV_MAX_T:''')
rep('''    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''',
    '''    if abs_:
        pass
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''')
rep('''        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1))''',
    '''        elif True:
          if abs_:
            ext.moeprep_abs(a, data["stream"], st["a1"], st["b1"], ps, pa, st["router_bias"], st["g_preexp"], pn, ids, wts, st["rr"], T,
                            (_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1)
          else:
            ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1))''')
rep('''    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
''', '''    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if abs_:
        ext.bnd4_s1(data["stream"], a, st["rr"], st["a1"], st["b1"])   # armed for the next bnd4 / bnd4z launch
''')
# knobs
rep('''_UCZ = int(os.environ.get("MUSE_UCZ", "1"))''', '''_UCZ = int(os.environ.get("MUSE_UCZ", "1"))
_ABS = int(os.environ.get("MUSE_ABS", "1"))     # v260: T <= 8: the absorbed o-proj (opk + moeprep_abs; no bnd4 #1 / pooler)
_ABSG = int(os.environ.get("MUSE_ABSG", "116"))   # opk grid, sliding layers (the attention keeps 16-24 SMs)
_ABSGF = int(os.environ.get("MUSE_ABSGF", "132"))   # opk grid, full layers''')
open(DST, "w").write(s)
print("wrote", DST, len(s))
