# v265 = v264 + opk PX mode (TN 8): B1 is built once per CTA straight into a persistent swizzled shared-memory region
# (one 1 KB wgmma B tile per k chunk of the CTA's P range) -> no global B1 round trip, no per-unit x TMA on the P
# stream; P ring of bare weight tiles (SP 5), O ring SO 7
import sys

SRC, DST = sys.argv[1] if len(sys.argv) > 1 else "sub_v264.py", sys.argv[2] if len(sys.argv) > 2 else "sub_v265.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep('''template <int TN, int SP, int SO>
__global__ void __launch_bounds__(352, 1)
opk_kernel(''', '''template <int TN, int SP, int SO, bool PX = false>
__global__ void __launch_bounds__(352, 1)
opk_kernel(''')
rep('''    constexpr int XB = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + XB;
    constexpr int KCP = 128, UP = 36 * KCP, KCO = 16, UO = 100 * KCO;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    unsigned char* sP = smem;
    unsigned char* sO = smem + SP * STG;
    uint64_t* pfull = (uint64_t*)(smem + (SP + SO) * STG);''', '''    constexpr int XB = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = CT_SLOT + XB;
    constexpr int STGP = PX ? CT_SLOT : STG;   // PX: P stages are bare weight tiles (x from the persistent region)
    constexpr int XR = PX ? 48 * 1024 : 0;      // PX: B1 tiles of up to 48 k chunks (TN 8: 1 KB each)
    constexpr int KCP = 128, UP = 36 * KCP, KCO = 16, UO = 100 * KCO;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    unsigned char* xr = smem;
    unsigned char* sP = smem + XR;
    unsigned char* sO = sP + SP * STGP;
    uint64_t* pfull = (uint64_t*)(sO + SO * STG);''')
rep('''    if (warp == 8 && lane == 0) {
        for (int i = 0; i < npreP; i++) {
            const uint32_t fb = smem_u32(&pfull[i]);
            mbar_expect_tx(fb, CT_BYTES + ((dbg & 4) ? 0 : TN * 128));
            bulk_g2s(smem_u32(sP + i * STG), wP + (size_t)(p0 + i) * CT_GSTRIDE, CT_BYTES, fb);
        }
    }''', '''    if (warp == 8 && lane == 0) {
        for (int i = 0; i < npreP; i++) {
            const uint32_t fb = smem_u32(&pfull[i]);
            mbar_expect_tx(fb, CT_BYTES + ((PX || (dbg & 4)) ? 0 : TN * 128));
            bulk_g2s(smem_u32(sP + i * STGP), wP + (size_t)(p0 + i) * CT_GSTRIDE, CT_BYTES, fb);
        }
    }''')
rep('''    // B1 = bf16(gA s) for this CTA's P k chunks (nP consecutive chunks mod 128; CTAs sharing a chunk write equal values)
    {''', '''    if constexpr (PX) {   // B1 tiles of this CTA's P chunks (chunk c = P unit c) in the x TMA's 128B swizzle, rows >= T zero
        if (nP > 48) __trap();
        const int kc0 = p0 % KCP;
        for (int w = tid; w < nP * 64; w += blockDim.x) {
            const int j = w & 7, r = (w >> 3) & 7, c = w >> 6;
            const int k = ((kc0 + c) % KCP) * 64 + j * 8;
            uint4 hv4 = make_uint4(0u, 0u, 0u, 0u);
            if (r < T) {
                const float4 s0 = __ldg((const float4*)(s + (size_t)r * 8192 + k)), s1 = __ldg((const float4*)(s + (size_t)r * 8192 + k + 4));
                const float4 g0 = __ldg((const float4*)(gA + k)), g1 = __ldg((const float4*)(gA + k + 4));
                __align__(16) __nv_bfloat162 hv[4];
                hv[0] = __floats2bfloat162_rn(s0.x * g0.x, s0.y * g0.y); hv[1] = __floats2bfloat162_rn(s0.z * g0.z, s0.w * g0.w);
                hv[2] = __floats2bfloat162_rn(s1.x * g1.x, s1.y * g1.y); hv[3] = __floats2bfloat162_rn(s1.z * g1.z, s1.w * g1.w);
                hv4 = *(uint4*)hv;
            }
            *(uint4*)(xr + c * 1024 + r * 128 + ((j ^ r) << 4)) = hv4;
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    } else {
    // B1 = bf16(gA s) for this CTA's P k chunks (nP consecutive chunks mod 128; CTAs sharing a chunk write equal values)''')
rep('''        asm volatile("fence.proxy.async.global;" ::: "memory");   // generic writes -> this CTA's TMA reads
    }
    __syncthreads();''', '''        asm volatile("fence.proxy.async.global;" ::: "memory");   // generic writes -> this CTA's TMA reads
    }
    __syncthreads();''')
rep('''            if (!(dbg & 4)) for (int i = 0; i < npreP; i++) tma_2d(smem_u32(sP + i * STG + CT_SLOT), &pmap, ((p0 + i) % KCP) * 64, 0, smem_u32(&pfull[i]));
            for (int i = npreP; i < nP; i++) {
                const int slot = i % SP;
                mbar_wait(smem_u32(&pempty[slot]), ((i / SP) - 1) & 1);
                const uint32_t fb = smem_u32(&pfull[slot]);
                mbar_expect_tx(fb, CT_BYTES + ((dbg & 4) ? 0 : TN * 128));
                bulk_g2s(smem_u32(sP + slot * STG), wP + (size_t)(p0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                if (!(dbg & 4)) tma_2d(smem_u32(sP + slot * STG + CT_SLOT), &pmap, ((p0 + i) % KCP) * 64, 0, fb);''',
    '''            if (!PX && !(dbg & 4)) for (int i = 0; i < npreP; i++) tma_2d(smem_u32(sP + i * STGP + CT_SLOT), &pmap, ((p0 + i) % KCP) * 64, 0, smem_u32(&pfull[i]));
            for (int i = npreP; i < nP; i++) {
                const int slot = i % SP;
                mbar_wait(smem_u32(&pempty[slot]), ((i / SP) - 1) & 1);
                const uint32_t fb = smem_u32(&pfull[slot]);
                mbar_expect_tx(fb, CT_BYTES + ((PX || (dbg & 4)) ? 0 : TN * 128));
                bulk_g2s(smem_u32(sP + slot * STGP), wP + (size_t)(p0 + i) * CT_GSTRIDE, CT_BYTES, fb);
                if (!PX && !(dbg & 4)) tma_2d(smem_u32(sP + slot * STGP + CT_SLOT), &pmap, ((p0 + i) % KCP) * 64, 0, fb);''')
rep('''            mbar_wait(smem_u32(&pfull[slot]), (iP / SP) & 1);
            const unsigned char* tp = sP + slot * STG;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = smem_u32(tp + CT_SLOT);''', '''            mbar_wait(smem_u32(&pfull[slot]), (iP / SP) & 1);
            const unsigned char* tp = sP + slot * STGP;
            ct_decode(tp, warp, lane, A);
            const uint32_t b0 = PX ? smem_u32(xr + iP * 1024) : smem_u32(tp + CT_SLOT);''')
rep('''#define OPK_LAUNCH(TN_, SP_, SO_) { \\
        constexpr int STG = CT_SLOT + ((TN_ * 128 + 1023) / 1024) * 1024; \\
        const size_t sm = (size_t)(SP_ + SO_) * STG + 2 * (SP_ + SO_) * 8 + 1024; \\
        auto k = opk_kernel<TN_, SP_, SO_>; \\''', '''#define OPK_LAUNCH(TN_, SP_, SO_, PX_) { \\
        constexpr int STG = CT_SLOT + ((TN_ * 128 + 1023) / 1024) * 1024; \\
        const size_t sm = (size_t)(PX_ ? 48 * 1024 : 0) + (size_t)SP_ * (PX_ ? CT_SLOT : STG) + (size_t)SO_ * STG + 2 * (SP_ + SO_) * 8 + 1024; \\
        auto k = opk_kernel<TN_, SP_, SO_, PX_>; \\''')
rep('''    if (TN == 8) OPK_LAUNCH(8, 8, 6)
    else if (TN == 16) OPK_LAUNCH(16, 8, 6)
    else OPK_LAUNCH(32, 7, 5)''', '''    if (TN == 8) OPK_LAUNCH(8, 5, 7, true)
    else if (TN == 16) OPK_LAUNCH(16, 8, 6, false)
    else OPK_LAUNCH(32, 7, 5, false)''')
import re
s = re.sub(r'_ext = load_inline\("muse_layer_v264\w*"', '_ext = load_inline("muse_layer_v265"', s)
open(DST, "w").write(s)
print("wrote", DST, len(s))
