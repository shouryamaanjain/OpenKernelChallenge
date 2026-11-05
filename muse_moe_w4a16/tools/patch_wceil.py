"""TIMING-ONLY ceiling probes (wrong results, never submit) for a hybrid submission's external WGS kernel: makes the
authors' dev knob OKC_WGSX overridable and adds removal bits, so an H200 lab can measure what each piece of the W path
costs end to end (instrumentation perturbs; removal does not):
  8  (existing) no epilogue stores / split-K partials / deferred flushes, no xready / doneAs dependency waits
  16 no start-up gather (and no xready wait): phase A reads whatever xA holds
  32 no final pass after the grid barrier
  64 no phases at all (producers and consumers skip their stage loops): routing + gather + barrier + final only
usage: python tools/patch_wceil.py in.py out.py"""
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


rep("#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped",
    "#ifndef OKC_WGSX\n#define OKC_WGSX 0  // dev / TIMING ONLY (tools/patch_wceil.py): 8 no epilogues + dependency waits, "
    "16 no gather, 32 no final, 64 no phases\n#endif")
rep("        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered",
    "        if (!pb && !(OKC_WGSX & 24)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered")
rep("  wgs_gather(p, S);\n  DBG(7);", "  if (!(OKC_WGSX & 16)) wgs_gather(p, S);\n  DBG(7);")
rep("""    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);""", """    if (!(OKC_WGSX & 64)) wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    if (!(OKC_WGSX & 64)) wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);""")
# producers: no stage loops under bit 64
rep("""  run(0x7fffffff);
}""", """  if (!(OKC_WGSX & 64)) run(0x7fffffff);
}""")
rep("""  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;""", """  if (OKC_WGSX & 64) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;""")
# the final pass under bit 32
rep("""  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS""", """  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
  if (!(OKC_WGSX & 32))""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
