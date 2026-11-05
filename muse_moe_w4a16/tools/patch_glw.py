"""GLW: the external WGS kernel's weight producer starts right after this CTA's gather LOADS are issued, not after the
whole gather (stores, CTA sync, xready release). The gather's x-row loads are then ahead of the weight TMAs in the SM's
response FIFO (EARLYW alone issued the weight TMAs as soon as the ranges were ready, often before the gather loads,
which then returned behind 36-108 KB of weights: H200 xlab43 +0.4%). H200 xlab76 stamps (bs32 / 128 / 256): pre-gather
2.3 / 2.8 / 3.6 us, w-tma0 4.6 / 5.4 / 6.7 us.
Needs -DOKC_EARLYW=k (k early stages, then the usual CTA join); -DOKC_GLW=1 adds the gather-loads barrier (named
barrier 11: the NT consumer threads arrive after their first gather batch's loads, the weight producer warp syncs).
Hybrid file, _X_CUDA_SRC only; default 0: the code compiles as before.
usage: python tools/patch_glw.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_GLW\n#define OKC_GLW 0  // tools/patch_glw.py (needs OKC_EARLYW)\n#endif\n"
    "#if OKC_GLW && !OKC_EARLYW\n#error \"OKC_GLW needs OKC_EARLYW\"\n#endif")
# weight producer: ranges ready (x producer, barrier 10), then this CTA's gather loads issued (barrier 11)
rep("""#if OKC_EARLYW
  asm volatile("bar.sync 10, 64;\\n" ::: "memory");  // this CTA's stage ranges (the x producer; the gather may still run)
#else""", """#if OKC_EARLYW
  asm volatile("bar.sync 10, 64;\\n" ::: "memory");  // this CTA's stage ranges (the x producer; the gather may still run)
#if OKC_GLW
  asm volatile("bar.sync 11, %0;\\n" ::"n"(NT + 32) : "memory");  // GLW: the consumers' gather loads are issued
#endif
#else""")
# gather: the consumers arrive once, right after the first batch's loads (before any of its stores)
rep("""  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {""", """  constexpr int GB = OKC_GATHB;
#if OKC_GLW
  bool glw_arr = false;  // GLW: arrive on barrier 11 once, after this thread's first loads (or at once without rows)
  if (q0 >= q1) { asm volatile("bar.arrive 11, %0;\\n" ::"n"(NT + 32) : "memory"); glw_arr = true; }
#endif
  for (int qb = q0; qb < q1; qb += GB) {""")
rep("""#if OKC_GATHV
    {  // KPERM3 through this warp's 512-B scratch""", """#if OKC_GLW
    if (!glw_arr) { asm volatile("bar.arrive 11, %0;\\n" ::"n"(NT + 32) : "memory"); glw_arr = true; }
#endif
#if OKC_GATHV
    {  // KPERM3 through this warp's 512-B scratch""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
