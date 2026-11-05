"""ONESTAGE: the external WGS kernel's segment loop instantiated its stage body twice (a FIRST copy whose first wgmma
zeroes the accumulators with an immediate scale-d = 0 and which runs the deferred flush, then the loop copy): ~2x the
stage code per (phase, NTT) variant in a 370 KB kernel. ONESTAGE runs every stage through ONE body: the first wgmma's
scale-d comes from a predicate (0 only on the segment's first stage, first k16 step) and the deferred flush is a
run-time branch. Same arithmetic. Hybrid file, _X_CUDA_SRC only; -DOKC_ONESTAGE=1 (default 0; 1 spills: STACK 24). ONESTAGE=2: one
body, the deferred flush before the first stage (STACK 0, -20.6% SASS); ONESTAGE=3 (control): two copies, flush first.
usage: python tools/patch_onestage.py in.py out.py"""
import re, sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_ONESTAGE\n#define OKC_ONESTAGE 0  // tools/patch_onestage.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
# a predicated-scale-d wgmma for every WGSMMA<N>: same instruction as mma() with "p" in place of the immediate 1
for n in range(1, 9):
    hdr = "template <> struct WGSMMA<%d> {" % n
    i = src.index(hdr)
    j = src.index("\n};\n", i)
    body = src[i:j]
    m = re.search(r'  static __device__ __forceinline__ void mma\(float \(&d\)\[WGS_NT\]\[4\], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc\) \{\n    asm volatile\("(wgmma[^"]*?)%(\d+), 1, 1, 1, 0;\\n"\n(.*?)\);\n  \}', body, re.S)
    assert m, n
    instr, descidx, rest = m.group(1), int(m.group(2)), m.group(3)
    # operands: rest = ': "+f"(...)... : "r"(a0), ... "l"(desc)' -> append the scale operand
    newfn = ('  static __device__ __forceinline__ void mmap(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, uint32_t sc) {\n'
             '    asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, %' + str(descidx + 1) + ', 0;\\n ' + instr + '%' + str(descidx) + ', p, 1, 1, 0;\\n}\\n"\n'
             + rest + ', "r"(sc));\n  }')
    src = src[:j] + "\n" + newfn + src[j:]
# the stage body: run-time "first"
rep("""  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;""", """#if OKC_ONESTAGE == 1 || OKC_ONESTAGE == 2
  auto stage = [&](bool FIRST) {
#else
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
#endif""")
rep("""          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else""", """#if OKC_ONESTAGE == 1 || OKC_ONESTAGE == 2
          // (ONESTAGE) only every stage's first wgmma takes a run-time scale-d (0 on the segment's first stage: zeroes
          // the accumulators); the other 15 keep the immediate 1 (no per-wgmma predicate set-up in the stage loop)
          if (ci == 0 && jj == 0)
            WGSMMA<NTT>::mmap(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd, FIRST ? 0u : 1u);
          else
#else
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
#endif""")
rep("""        if (FIRST && ci == OKC_WGSFCI && pd.kind) {""", """        if (FIRST && ci == OKC_WGSFCI && pd.kind && OKC_ONESTAGE < 2) {""")
rep("""  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});""", """#if OKC_ONESTAGE == 1 || OKC_ONESTAGE == 2
  if (OKC_ONESTAGE == 2 && pd.kind) wgs_flush<PB>(p, S, pd);  // (ONESTAGE 2: the deferred flush before the first stage)
#pragma unroll 1
  for (int st = s0; st < s1; ++st) stage(st == s0);
#else
  if (OKC_ONESTAGE == 3 && pd.kind) wgs_flush<PB>(p, S, pd);  // (ONESTAGE 3, control: flush first, two stage copies)
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
