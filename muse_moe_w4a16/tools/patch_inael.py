"""INAEL (A path): the W13 epilogue's inter-row stores (and with ZEL the W2 epilogue's zbuf stores) carry an
L2::evict_last cache hint. Hypothesis from the parked phase-1 B mystery (inter rows arrive in ~1 us by any path,
reloads included): the rows, written early in phase 0 with normal priority, are evicted from L2 by the ~200+ MB weight
stream before phase 1 reads them. Default off = unchanged.
usage: python tools/patch_inael.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (a[:80], src.count(a))
    src = src.replace(a, b)


rep("""__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}""", """__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
// INAEL / ZEL: an L2::evict_last store (the phase-1 B rows / the combine's z rows must survive the weight stream)
__device__ __forceinline__ void st_el_b16(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(a), "h"(__bfloat16_as_ushort(v)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}""")
rep("""#else
    inter[(size_t)pa * HD + f] = to_bf16(swiglu_a(ga, ua));
    inter[(size_t)pb * HD + f] = to_bf16(swiglu_a(gb, ub));
#endif""", """#elif defined(INAEL)
    {
      const uint64_t pol = pol_evict_last();
      st_el_b16(inter + (size_t)pa * HD + f, to_bf16(swiglu_a(ga, ua)), pol);
      st_el_b16(inter + (size_t)pb * HD + f, to_bf16(swiglu_a(gb, ub)), pol);
    }
#else
    inter[(size_t)pa * HD + f] = to_bf16(swiglu_a(ga, ua));
    inter[(size_t)pb * HD + f] = to_bf16(swiglu_a(gb, ub));
#endif""")
rep("""#else
    zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
#endif""", """#elif defined(ZEL)
    {
      const uint64_t pol = pol_evict_last();
      st_el_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0), pol);
      st_el_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1), pol);
      st_el_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0), pol);
      st_el_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1), pol);
    }
#else
    zbuf[(size_t)pa * HD + f0] = to_bf16(v[0] * w0);
    zbuf[(size_t)pa * HD + f1] = to_bf16(v[2] * w1);
    zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
    zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
#endif""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
