"""Patch an A-path submission (sub_v180f-style) with AWARM=<K>: CTAs with no combine token (blockIdx.x >= M) that are
not among the last K such CTAs to finish their units run the combine once dry (token 0, no sentinel polling, stores
off) before exiting, so the combine's code (run once per call, cold after the judge's L2 flush) is in L2 by the time
the combining CTAs (0 .. M-1) execute it. The same idea as the external kernel's FWARM, with the warm-up on CTAs that
would otherwise be idle. Arrival order comes from the unused per-call counter C_EXIT. Without -DAWARM the build is
unchanged. usage: python tools/patch_awarm.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep_src(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:120])
    src = src.replace(old, new)


rep_src("""  float cred[2][NCW][TOPK];  // combine: per-warp partial sums of squares, per local slot
""", """  float cred[2][NCW][TOPK];  // combine: per-warp partial sums of squares, per local slot
#ifdef AWARM
  int awarm;                 // AWARM: this token-less CTA runs the dry combine
#endif
""")
sig = "__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {"
i0 = src.rindex(sig)
i1 = src.index("#endif  // NCW16", i0)
body = src[i0:i1]


def rep(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:120])
    body = body.replace(old, new)


rep("""  if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int it = 0;
  for (int t = blockIdx.x; t < p.M; t += gridDim.x, it++) {""", """  if ((int)blockIdx.x < p.M) asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#ifdef AWARM
  bool cdry = false;
  if ((int)blockIdx.x >= p.M) {
    if (warp == 0 && lane == 0)
      S.awarm = atomicAdd(p.ctrl + S.cbase + C_EXIT, 1) < (int)gridDim.x - p.M - AWARM;
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    cdry = *reinterpret_cast<volatile int*>(&S.awarm) != 0;
    if (!cdry) return;
  }
  const int t_beg = cdry ? 0 : (int)blockIdx.x, t_end = cdry ? 1 : p.M;
#else
  constexpr bool cdry = false;
  const int t_beg = blockIdx.x, t_end = p.M;
#endif
  int it = 0;
  for (int t = t_beg; t < t_end; t += gridDim.x, it++) {""")
rep("""      for (int ns = 32; __any_sync(FULL, has_sent4(z0) | has_sent4(z1)); ns = min(ns * 2, 128)) {  // not written yet""",
    """      for (int ns = 32; !cdry && __any_sync(FULL, has_sent4(z0) | has_sent4(z1)); ns = min(ns * 2, 128)) {  // not written yet""")
rep("""    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];""", """    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    if (!cdry) {
      op[0] = ov[0];
      op[1] = ov[1];
    }""")
src = src[:i0] + body + src[i1:]
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
