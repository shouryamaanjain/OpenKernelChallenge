"""ATANH (A path): the W13 unit epilogue's SwiGLU (reducer warp, 2 values per lane per unit) as
silu(g) * u = (g/2) (1 + tanh.approx(g/2)) * u: one MUFU.TANH + 3 FMA-pipe ops instead of MUFU.EX2 + division
(MUFU.RCP + fixups). The reducer shares an SM sub-partition with two consumer warps (it paces A units ~5%), so its
per-unit instruction count matters. Same numerics class as the W path's EPITANH (abs err <= 1e-5, measured).
usage: python tools/patch_atanh.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (a[:70], src.count(a))
    src = src.replace(a, b)


rep("__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {",
    """__device__ __forceinline__ float swiglu_a(float g, float u) {
#ifdef ATANH
  const float h = 0.5f * g;  // ATANH: one MUFU (tanh.approx) instead of ex2 + rcp
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(h));
  return fmaf(h, t, h) * u;
#else
  return g / (1.f + __expf(-g)) * u;
#endif
}
__device__ __forceinline__ void epilogue(const Params& p, const Sched& S, const Desc& d, int lane, const float (&v)[4]) {""")
rep("    st_na_b16(inter + (size_t)pa * HD + f, to_bf16(ga / (1.f + __expf(-ga)) * ua));",
    "    st_na_b16(inter + (size_t)pa * HD + f, to_bf16(swiglu_a(ga, ua)));")
rep("    st_na_b16(inter + (size_t)pb * HD + f, to_bf16(gb / (1.f + __expf(-gb)) * ub));",
    "    st_na_b16(inter + (size_t)pb * HD + f, to_bf16(swiglu_a(gb, ub)));")
rep("    inter[(size_t)pa * HD + f] = to_bf16(ga / (1.f + __expf(-ga)) * ua);",
    "    inter[(size_t)pa * HD + f] = to_bf16(swiglu_a(ga, ua));")
rep("    inter[(size_t)pb * HD + f] = to_bf16(gb / (1.f + __expf(-gb)) * ub);",
    "    inter[(size_t)pb * HD + f] = to_bf16(swiglu_a(gb, ub));")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
