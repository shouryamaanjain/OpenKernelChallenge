# v263 = v262 + opk consumers pipelined like wgemmc (the next unit's decode overlaps the previous unit's wgmma:
# wg_wait<1>, A0 / A1 alternating, a stage released after the next unit's wait) + deeper P ring (SP 8) +
# moeprep_abs with one 7-value block reduction (the p norm folds into the boundary moments)
import sys

SRC, DST = sys.argv[1] if len(sys.argv) > 1 else "sub_v262.py", sys.argv[2] if len(sys.argv) > 2 else "sub_v263.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep('''    // consumers (warps 0-7)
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
}''', '''    // consumers (warps 0-7), pipelined as wgemmc: a unit's decode overlaps the previous unit's wgmma (wg_wait<1>,
    // A0 / A1 alternating); a stage is released once the next unit's wait has passed (its wgmma read the stage)
    const int wg = warp >> 2, wi = warp & 3;
    float dP[TN / 2], dO[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) { dP[j] = 0.f; dO[j] = 0.f; }
    uint32_t A0[4][4], A1[4][4];
    int iP = 0, iO = 0, rbP = -1, rbO = -1, it = 0, prev = -1;   // prev: the in-flight unit's stage (256 = O ring) | slot
    auto release = [&]() {
        if (prev >= 0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32((prev & 256) ? &oempty[prev & 255] : &pempty[prev & 255]));
        prev = -1;
    };
    auto step = [&](uint32_t (&A)[4][4]) {
        // warpgroup-uniform choice (wgmma is warpgroup-collective): an O unit if its stage has landed (or no P is left)
        if (wi == 0 && lane == 0)
            dec[wg][it & 1] = (iO < nO && (iP >= nP || mbar_test(smem_u32(&ofull[iO % SO]), (iO / SO) & 1))) ? 1 : 0;
        asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
        const bool o = dec[wg][it & 1] != 0;
        ++it;
        if (o) {
            const int u = o0 + iO, rb = u / KCO, slot = iO % SO;
            if (rb != rbO) {
                if (rbO >= 0) { wg_wait<0>(); release(); opk_flush<TN>(dO, true, rbO, wg, wi, lane, T, ps, pa, a); }
                rbO = rb;
            }
            mbar_wait(smem_u32(&ofull[slot]), (iO / SO) & 1);
            const unsigned char* tp = sO + slot * STG;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = smem_u32(tp + CT_SLOT);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) wgmma_rs<TN>(dO, A[k], make_desc_k(b0 + k * 32));
            wg_commit();
            wg_wait<1>();
            release();
            prev = 256 | slot;
            ++iO;
        } else {
            const int u = p0 + iP, rb = u / KCP, slot = iP % SP;
            if (rb != rbP) {
                if (rbP >= 0) { wg_wait<0>(); release(); opk_flush<TN>(dP, false, rbP, wg, wi, lane, T, ps, pa, a); }
                rbP = rb;
            }
            mbar_wait(smem_u32(&pfull[slot]), (iP / SP) & 1);
            const unsigned char* tp = sP + slot * STG;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = smem_u32(tp + CT_SLOT);
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) wgmma_rs<TN>(dP, A[k], make_desc_k(b0 + k * 32));
            wg_commit();
            wg_wait<1>();
            release();
            prev = slot;
            ++iP;
        }
    };
    while (iP < nP || iO < nO) {
        step(A0);
        if (iP < nP || iO < nO) step(A1);
    }
    wg_wait<0>();
    release();
    if (rbP >= 0) opk_flush<TN>(dP, false, rbP, wg, wi, lane, T, ps, pa, a);
    if (rbO >= 0) opk_flush<TN>(dO, true, rbO, wg, wi, lane, T, ps, pa, a);
}''')
rep('''    if (TN == 8) OPK_LAUNCH(8, 6, 8)
    else if (TN == 16) OPK_LAUNCH(16, 6, 7)
    else OPK_LAUNCH(32, 5, 6)''', '''    if (TN == 8) OPK_LAUNCH(8, 8, 6)
    else if (TN == 16) OPK_LAUNCH(16, 8, 6)
    else OPK_LAUNCH(32, 7, 5)''')

# moeprep_abs: one block reduction (the p norm from the same pass: |r2 (P_s + r1 P_a)|^2 = r2^2 (q0 + 2 r1 q1 + r1^2 q2))
rep('''DEV void block_sum4(float* v, float* sh) {   // sh: 4 x 32 floats; every thread gets the four block sums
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
}''', '''template <int N> DEV void block_sumn(float* v, float* sh) {   // sh: N x 32 floats; every thread gets the N block sums
    #pragma unroll
    for (int i = 0; i < N; i++) v[i] = warp_sum(v[i]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < N; i++) sh[i * 32 + warp] = v[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < N; i++) v[i] = warp_sum(lane < nw ? sh[i * 32 + lane] : 0.f);
}''')
rep('''    __shared__ float sh[4 * 32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int f0 = tid * 16, i0 = tid * 8;''', '''    __shared__ float sh[7 * 32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int f0 = tid * 16, i0 = tid * 8;''')
rep('''    float m[4] = {0.f, 0.f, 0.f, 0.f};''', '''    float m[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};''')
rep('''    for (int k = 0; k < 16; k++) { const float b = be[k] * av[k]; m[0] += av[k] * av[k]; m[2] += sv[k] * b; m[3] += b * b; }
    block_sum4(m, sh);
    const float r1 = rsqrtf(m[0] * (1.f / 8192.f) + 1e-8f);
    const float r2 = rsqrtf((m[1] + 2.f * r1 * m[2] + r1 * r1 * m[3]) * (1.f / 8192.f) + 1e-5f);
    float v[8], ss = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; k++) { v[k] = r2 * (vs[k] + r1 * va[k]); ss += v[k] * v[k]; }''',
    '''    for (int k = 0; k < 16; k++) { const float b = be[k] * av[k]; m[0] += av[k] * av[k]; m[2] += sv[k] * b; m[3] += b * b; }
    #pragma unroll
    for (int k = 0; k < 8; k++) { m[4] += vs[k] * vs[k]; m[5] += vs[k] * va[k]; m[6] += va[k] * va[k]; }
    block_sumn<7>(m, sh);
    const float r1 = rsqrtf(m[0] * (1.f / 8192.f) + 1e-8f);
    const float r2 = rsqrtf((m[1] + 2.f * r1 * m[2] + r1 * r1 * m[3]) * (1.f / 8192.f) + 1e-5f);
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) v[k] = r2 * (vs[k] + r1 * va[k]);
    const float ss = r2 * r2 * (m[4] + 2.f * r1 * m[5] + r1 * r1 * m[6]);''')
rep('''    const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
    __align__(16) __nv_bfloat162 hv[4];
    hv[0] = __floats2bfloat162_rn(v[0] * r * g0.x, v[1] * r * g0.y);''', '''    const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-5f);
    __align__(16) __nv_bfloat162 hv[4];
    hv[0] = __floats2bfloat162_rn(v[0] * r * g0.x, v[1] * r * g0.y);''')
rep('_ext = load_inline("muse_layer_v262"', '_ext = load_inline("muse_layer_v263"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
