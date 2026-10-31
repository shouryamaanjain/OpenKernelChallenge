"""Add start-up trace stamps (slots 30-41, -DSTSTAMP) to an A-path submission. usage: patch_ststamp.py in.py out.py"""
import sys
full = open(sys.argv[1]).read()
a = full.index('\nCUDA_SRC = r"""') + 1
b = full.index('\n"""', a + 20) + 1
src = full[a:b]
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:120])
    src = src.replace(old, new)
S = lambda slot, cond: f"\n#ifdef STSTAMP\n    if ({cond}) TRACE({slot});\n#endif\n"
# warp0_schedule: entry / after build_order
rep("""                                               int lane) {
    build_order(S, lane, p, ring_s, bars_s, false);
    __syncwarp();""", """                                               int lane) {""" + S(30, "lane == 0") + """    build_order(S, lane, p, ring_s, bars_s, false);
    __syncwarp();""" + S(31, "lane == 0"))
# end of warp0_schedule (non-W0FIRST call site)
rep("""#ifndef W0FIRST
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
#endif
  __syncthreads();""", """#ifndef W0FIRST
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
#endif""" + S(32, "warp == 0 && lane == 0") + """  __syncthreads();""")
# warp 1 before build_pairs7 (non-EDISP path)
rep("""    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);
      if (warp == 1 && lane == 0) TRACE(112);
#ifdef PACK7""", """    if (warp < NCW) {""" + S(33, "warp == 1 && lane == 0") + """      build_pairs7(S, p, warp, lane);
      if (warp == 1 && lane == 0) TRACE(112);
#ifdef PACK7""")
# consumer: after cp.async.wait_all
rep("""    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (warp == 0 && lane == 0) TRACE(113);""", """    asm volatile("cp.async.wait_all;" ::: "memory");""" + S(37, "warp == 0 && lane == 0") + """    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (warp == 0 && lane == 0) TRACE(113);""")
# consumer loop: after the first full-barrier wait, after the descriptor
rep("""#if defined(CSC) && CSCL
    mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // CSCL: data, expanded scales, descriptor
#else
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
#endif
#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    d = descs[slot];""", """#if defined(CSC) && CSCL
    mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // CSCL: data, expanded scales, descriptor
#else
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
#endif""" + S(38, "warp == 0 && lane == 0 && n == 0") + """#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    d = descs[slot];""")
# producer entry
rep("""                         const CUtensorMap* tm2) {
  int n = 0;
  const uint64_t pol = l2_evict_first();""", """                         const CUtensorMap* tm2) {
  int n = 0;""" + S(41, "true") + """  const uint64_t pol = l2_evict_first();""")
open(sys.argv[2], 'w').write(full[:a] + src + full[b:])
print('ok')
