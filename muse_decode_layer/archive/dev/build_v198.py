"""v198 = base + bnd5 (T > 32 residual boundaries) with the per-feature vectors (alpha, beta, the norm gains) loaded
into registers once per CTA, before the PDL wait (template flag HV): every CTA re-read them from L2 for each token and
for both passes (~4x the useful bytes per SM). HV for every T > 32 (one CTA per SM: tpc = ceil(T / 132), 128
registers); knob _BND5_HV (env MUSE_BND5_HV, default 1; 0 = the old path with _BND5_TPC1).
python build_v198.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""template <int TPC, bool BF>
__global__ void __launch_bounds__(512, TPC == 1 ? 2 : 1) bnd5_kernel(""", """template <int TPC, bool BF, bool HV>
__global__ void __launch_bounds__(512, (TPC == 1 && !HV) ? 2 : 1) bnd5_kernel(""")
# hoisted vectors (static weights: before the PDL wait)
rep("""    PDL_WAIT(); PDL_TRIGGER();
    if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < TPC; j++) {
            const int t = blockIdx.x + j * gridDim.x;
            if (t < T) {
                const uint32_t bb = smem_u32(&bars[2 * j + 1]);""", """    float4 alv[4], bev[4], gnv[4], gbv[4];   // HV: this thread's features of the per-feature vectors, loaded once
    if constexpr (HV) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            alv[q] = __ldg((const float4*)(alpha + e + 2048 * q));
            bev[q] = __ldg((const float4*)(beta + e + 2048 * q));
            gnv[q] = __ldg((const float4*)(gnext + e + 2048 * q));
            gbv[q] = gb ? __ldg((const float4*)(gb + e + 2048 * q)) : make_float4(1.f, 1.f, 1.f, 1.f);
        }
    }
    PDL_WAIT(); PDL_TRIGGER();
    if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < TPC; j++) {
            const int t = blockIdx.x + j * gridDim.x;
            if (t < T) {
                const uint32_t bb = smem_u32(&bars[2 * j + 1]);""")
# pass 1
rep("""            for (int q = 0; q < 4; q++) {
                const float4 al = __ldg((const float4*)(alpha + e + 2048 * q)), be = __ldg((const float4*)(beta + e + 2048 * q));
                const float4 sv = *(const float4*)(sr + 2048 * q);
                float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
                if (gb) {
                    const float4 g = __ldg((const float4*)(gb + e + 2048 * q));
                    bv.x *= g.x; bv.y *= g.y; bv.z *= g.z; bv.w *= g.w;
                }
                const float as[4]""", """            for (int q = 0; q < 4; q++) {
                const float4 al = HV ? alv[q] : __ldg((const float4*)(alpha + e + 2048 * q));
                const float4 be = HV ? bev[q] : __ldg((const float4*)(beta + e + 2048 * q));
                const float4 sv = *(const float4*)(sr + 2048 * q);
                float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
                if (gb) {
                    const float4 g = HV ? gbv[q] : __ldg((const float4*)(gb + e + 2048 * q));
                    bv.x *= g.x; bv.y *= g.y; bv.z *= g.z; bv.w *= g.w;
                }
                const float as[4]""")
# pass 2
rep("""        for (int q = 0; q < 4; q++) {
            const float4 al = __ldg((const float4*)(alpha + e + 2048 * q)), be = __ldg((const float4*)(beta + e + 2048 * q));
            const float4 gn = __ldg((const float4*)(gnext + e + 2048 * q));
            const float4 sv = *(const float4*)(sr + 2048 * q);
            float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
            if (gb) {
                const float4 g = __ldg((const float4*)(gb + e + 2048 * q));
                bv.x *= g.x; bv.y *= g.y; bv.z *= g.z; bv.w *= g.w;
            }""", """        for (int q = 0; q < 4; q++) {
            const float4 al = HV ? alv[q] : __ldg((const float4*)(alpha + e + 2048 * q));
            const float4 be = HV ? bev[q] : __ldg((const float4*)(beta + e + 2048 * q));
            const float4 gn = HV ? gnv[q] : __ldg((const float4*)(gnext + e + 2048 * q));
            const float4 sv = *(const float4*)(sr + 2048 * q);
            float4 bv = (e + 2048 * q < nb) ? ldb<BF>(br, e + 2048 * q) : make_float4(0.f, 0.f, 0.f, 0.f);
            if (gb) {
                const float4 g = HV ? gbv[q] : __ldg((const float4*)(gb + e + 2048 * q));
                bv.x *= g.x; bv.y *= g.y; bv.z *= g.z; bv.w *= g.w;
            }""")
# host: disc bit 2 = HV (one CTA per SM, tpc = ceil(T / 132))
rep("""    const int tpc = (disc & 2) ? 1 : (T + 131) / 132;   // disc bit 1: one token per CTA (several CTAs per SM)
    disc &= 1;""", """    const bool hv = (disc & 4) != 0;   // disc bit 2: vectors in registers (one CTA per SM)
    const int tpc = (disc & 2) && !hv ? 1 : (T + 131) / 132;   // disc bit 1: one token per CTA (several CTAs per SM)
    disc &= 1;""")
rep("""#define BND5_LAUNCH(P) { auto k = bfb ? bnd5_kernel<P, true> : bnd5_kernel<P, false>; cudaFuncSetAttribute""",
    """#define BND5_LAUNCH(P) { auto k = hv ? (bfb ? bnd5_kernel<P, true, true> : bnd5_kernel<P, false, true>) : (bfb ? bnd5_kernel<P, true, false> : bnd5_kernel<P, false, false>); cudaFuncSetAttribute""")
# python: disc bit 2 from the knob
rep("""        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))""",
    """        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1) | (4 * _BND5_HV))""")
rep("""        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)""",
    """        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, (2 * _BND5_TPC1) | (4 * _BND5_HV))""")
rep("""_BND5_TPC1 = int(os.environ.get("MUSE_BND5_TPC1", "1"))""", """_BND5_TPC1 = int(os.environ.get("MUSE_BND5_TPC1", "1"))
_BND5_HV = int(os.environ.get("MUSE_BND5_HV", "1"))   # bnd5: per-feature vectors in registers, one CTA per SM (v198)""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
