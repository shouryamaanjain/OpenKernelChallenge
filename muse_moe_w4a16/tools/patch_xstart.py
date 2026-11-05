"""XSTART: the external WGS kernel's first consumer stage waited for its x slice to come back through the x producer's
TMA, which goes out only after the gather is released (WS_JOIN) and after a GPU-scope xready poll queued behind the
first weight stages (H200 bs32: w-tma0 4.4, x-tma0 6.1, first consumer stage 8.2 us; the weights had landed at ~6.2).
With -DOKC_XSTART=1 the consumers build the x slots of the CTA's first min(3, stages) phase-A stages themselves,
straight from x (XFAST's wgs_xlocal, before the gather, while nothing streams), so the first stages need only their
weights. Unlike XFAST, the weight producer still starts after the gather is released (WS_JOIN): the gather's x reads
and the xready release never queue behind weight bytes. The x producer skips the locally built stages and polls a new
job's xready before it waits for a free x slot (the poll's round trip overlaps the slot wait instead of following it).
With MERGEF the local slots arrive on the merged full barrier (the weight producer's expect_tx is the other arrival).
Hybrid file, _X_CUDA_SRC only; -DOKC_XSTART=1 (default 0: the code compiles as before).
usage: python tools/patch_xstart.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_XSTART\n#define OKC_XSTART 0  // tools/patch_xstart.py\n#endif\n"
    "#if OKC_XSTART && OKC_XFAST\n#error \"XSTART and XFAST\"\n#endif")
# the local build of the first stages' x slots: compiled for XSTART too; with MERGEF its arrival goes to the merged
# full barrier (BW_F + slot), which counts the weight producer's expect_tx and this arrival
rep("#if OKC_XFAST\n// XFAST: this CTA", "#if OKC_XFAST || OKC_XSTART\n// XFAST: this CTA")
rep("for (int i = 0; i < nb; ++i) asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%0];\\n\" ::\"r\"(smem_u32(S.bars + BX_F + i))",
    "for (int i = 0; i < nb; ++i) asm volatile(\"mbarrier.arrive.shared::cta.b64 _, [%0];\\n\" ::\"r\"(smem_u32(S.bars + (OKC_MERGEF ? BW_F : BX_F) + i))")
# x producer: ranges ready -> the consumers (barrier 8 without the weight producer)
rep("""#if OKC_XFAST
  asm volatile("bar.arrive 8, %0;\\n" ::"n"(NT + 64) : "memory");  // ranges ready: weight producer + consumers
#endif""", """#if OKC_XFAST
  asm volatile("bar.arrive 8, %0;\\n" ::"n"(NT + 64) : "memory");  // ranges ready: weight producer + consumers
#elif OKC_XSTART
  asm volatile("bar.arrive 8, %0;\\n" ::"n"(NT + 32) : "memory");  // ranges ready: the consumers' local x slots
#endif""")
# x producer: skip the locally built slots
rep("#if OKC_XFAST\n      if (pb == 0 && i < min(WGS_NX, g1 - g0))", "#if OKC_XFAST || OKC_XSTART\n      if (pb == 0 && i < min(WGS_NX, g1 - g0))")
# x producer: a new job's xready poll before the free-slot wait
rep("""      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {""", """#if OKC_XSTART
      if (j != curj && !pb) {  // (phase A: the poll does not need the slot; its round trip overlaps the slot wait)
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
      }
#endif
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {""")
# consumers: wait for the ranges, build the first slots, then the gather as before
rep("""#if OKC_XFAST
  asm volatile("bar.sync 8, %0;\\n" ::"n"(NT + 64) : "memory");  // this CTA's stage ranges (x producer)
  wgs_xlocal""", """#if OKC_XSTART
  asm volatile("bar.sync 8, %0;\\n" ::"n"(NT + 32) : "memory");  // this CTA's stage ranges (x producer)
  wgs_xlocal(p, S, reinterpret_cast<unsigned char*>(xbuf));
#endif
#if OKC_XFAST
  asm volatile("bar.sync 8, %0;\\n" ::"n"(NT + 64) : "memory");  // this CTA's stage ranges (x producer)
  wgs_xlocal""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
