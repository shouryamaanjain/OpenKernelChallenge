"""RWARM: the external WGS kernel's x producer runs a dry wgs_ranges (no jobs) right at kernel entry, while the routing
waits for topk_ids: the ranges' code and the cost tables' constants are then cached when the real call follows the
routing (cold, that call took ~2.3 us of instruction / constant misses on the path to the first weight TMA, with the
DRAM idle: grid-80 stamps). The dry call writes only S.wcp / S.wcpB / S.wtot / S.wgr, which the real call overwrites
before anything reads them. -DOKC_RWARM=1 (default off).
usage: python tools/patch_rwarm.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:120])
    src = src.replace(old, new)


rep("#define OKC_WGSFINSS 1", "#ifndef OKC_RWARM\n#define OKC_RWARM 0  // tools/patch_rwarm.py: dry wgs_ranges at kernel entry\n#endif\n#define OKC_WGSFINSS 1")
rep("__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)",
    "__device__ void wgs_ranges(const Params& p, Smem& S, int njo = -1);  // below (needs the cost tables)")
rep("""__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;""", """__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S, int njo) {
  const int nj = njo >= 0 ? njo : S.njF + S.njS;""")
rep("""  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");""", """#if OKC_RWARM
  // RWARM: a dry call (no jobs) while the routing waits for topk_ids: code and cost-table constants cached
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S, 0);
  __syncwarp();
#endif
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
