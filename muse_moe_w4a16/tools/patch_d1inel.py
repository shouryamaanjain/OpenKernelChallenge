"""D1_INEL (D1K): the reducer's inter (phase-1 B rows, polled by the aux warp), zbuf and ssp stores (polled by the
combine) carry an L2::evict_last cache hint, so the evict_first weight stream does not push them out of L2 before
their readers poll them (the A path's analogous INAEL was -0.5..-1% on the H200 A shapes, alab9 Nov 4).
Default off = unchanged. usage: python tools/patch_d1inel.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
K0 = src.index('_D1K_CUDA = r"""')
K1 = src.index('"""', K0 + 20)


def rep(a, b):
    global src, K1
    k = src.find(a, K0)
    assert K0 <= k < K1, (a[:80], k)
    assert src.find(a, k + 1, K1) < 0, ("not unique", a[:80])
    src = src[:k] + b + src[k + len(a):]
    K1 = src.index('"""', K0 + 20)


rep("""__device__ __forceinline__ uint64_t l2_evict_first() {""",
    """#ifdef D1_INEL
__device__ __forceinline__ uint64_t l2_evict_last_pol() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void st_el16(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(a), "h"(__bfloat16_as_ushort(v)), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_el32f(float* a, float v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(a), "f"(v), "l"(pol) : "memory");
}
#endif
__device__ __forceinline__ uint64_t l2_evict_first() {""")
rep("""          p.inter[(size_t)(par * 8 + sl) * HD + 8 * mt + hl] = to_bf16(ga / (1.f + __expf(-ga)) * ua);""",
    """#ifdef D1_INEL
          st_el16(p.inter + (size_t)(par * 8 + sl) * HD + 8 * mt + hl, to_bf16(ga / (1.f + __expf(-ga)) * ua), l2_evict_last_pol());
#else
          p.inter[(size_t)(par * 8 + sl) * HD + 8 * mt + hl] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
#endif""")
rep("""          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + hl] = zb;
#ifndef D1_REDLEAN""", """#ifdef D1_INEL
          st_el16(p.zbuf + (size_t)(par * 8 + sl) * HD + 16 * mt + hl, zb, l2_evict_last_pol());
#else
          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + hl] = zb;
#endif
#ifndef D1_REDLEAN""")
rep("""        if (hl < D1_SSPR) p.ssp[(size_t)hl * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (each half's 16 lanes hold its sum)""",
    """#ifdef D1_INEL
        if (hl < D1_SSPR) st_el32f(p.ssp + (size_t)hl * 4096 + (size_t)(par * 8 + sl) * 256 + mt, u, l2_evict_last_pol());
#else
        if (hl < D1_SSPR) p.ssp[(size_t)hl * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (each half's 16 lanes hold its sum)
#endif""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
