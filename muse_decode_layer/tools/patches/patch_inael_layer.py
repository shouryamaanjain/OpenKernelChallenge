"""INAEL / ZEL port into the layer's sibling MoE copy (muse_layer_v287_moe*): the A path's W13 epilogue inter-row stores
(INAEL) and W2 epilogue zbuf stores (ZEL) carry an L2::evict_last cache hint, so phase 1 / the combine read them from L2
instead of DRAM after the weight stream passed (MoE session v337: H200 alab9 / alab11 ~-0.5..-1% at T = 8 / 16).
The hinted rows are produced and consumed inside the same call (fresh every call; no cross-replay data reuse).
Knobs: _MOEX bit 64 -> -DINAEL, bit 128 -> -DZEL (default off = unchanged code).
usage: python3 dev/patch_inael_layer.py IN OUT"""
import sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("""__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
__device__ __forceinline__ void epilogue(""", """__device__ __forceinline__ void st_na_b16(__nv_bfloat16* a, __nv_bfloat16 v) {
asm volatile("st.global.L1::no_allocate.b16 [%0], %1;" ::"l"(a), "h"(__bfloat16_as_ushort(v)) : "memory");
}
#if defined(INAEL) || defined(ZEL)
__device__ __forceinline__ void st_el_b16(__nv_bfloat16* a, __nv_bfloat16 v, uint64_t pol) {
asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(a), "h"(__bfloat16_as_ushort(v)), "l"(pol) : "memory");
}
__device__ __forceinline__ uint64_t pol_evict_last() {
uint64_t pol;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
return pol;
}
#endif
__device__ __forceinline__ void epilogue(""")
rep("""#ifdef INA
st_na_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua));
st_na_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub));
#else
inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);""", """#ifdef INA
st_na_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua));
st_na_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub));
#elif defined(INAEL)
{
const uint64_t pol = pol_evict_last();
st_el_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua), pol);
st_el_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub), pol);
}
#else
inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);""")
rep("""#ifdef ZNA
st_na_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0));
st_na_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1));
st_na_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0));
st_na_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1));
#else""", """#ifdef ZNA
st_na_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0));
st_na_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1));
st_na_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0));
st_na_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1));
#elif defined(ZEL)
{
const uint64_t pol = pol_evict_last();
st_el_b16(zbuf + (size_t)pa * HD + f0, to_bf16(v[0] * w0), pol);
st_el_b16(zbuf + (size_t)pa * HD + f1, to_bf16(v[2] * w1), pol);
st_el_b16(zbuf + (size_t)pb * HD + f0, to_bf16(v[1] * w0), pol);
st_el_b16(zbuf + (size_t)pb * HD + f1, to_bf16(v[3] * w1), pol);
}
#else""")
rep("""    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    return f
""", """    if (x & 16) and "-DDBG_NOW" not in f:
        f = f + ["-DWSTEP8"]
    if x & 64:
        f = f + ["-DINAEL"]   # INAEL port (MoE session v337): inter stores L2::evict_last
    if x & 128:
        f = f + ["-DZEL"]     # ZEL: zbuf stores L2::evict_last
    return f
""")
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
