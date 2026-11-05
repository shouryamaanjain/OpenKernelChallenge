"""XORD: the external WGS kernel's two producer warps start together after the gather: the weight producer requests the
CTA's first three 36 KB stages at once, and the x producer's first slices (after its xready poll) then return behind
those 108 KB in the SM's response FIFO (H200 xlab76 stamps, bs32: w-tma0 4.6, x-tma0 5.6, first consumer stage 10.0
us; seg-0 wait1 5.06 us median at bs32, 2.7-3.0 at bs128 / 256). With -DOKC_XORD=k (k >= 1) the weight producer
requests its first k stages, then waits until the x producer has requested the x slices of its first min(3, stages)
phase-A stages (a shared-memory flag, at most OKC_XORDT ns), then requests the rest: the first slices queue behind
k stages only. Producer warps only (no consumer code). The flag is Smem::fseq (the fat ring's, unused by WGS builds).
Hybrid file, _X_CUDA_SRC only; -DOKC_XORD=k (default 0: the code compiles as before), -DOKC_XORDT=ns (default 3000).
usage: python tools/patch_xord.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_XORD\n#define OKC_XORD 0  // tools/patch_xord.py\n#endif\n"
    "#ifndef OKC_XORDT\n#define OKC_XORDT 3000\n#endif")
# weight producer: the first XORD stages, then wait (bounded) for the x producer's first slices
rep("""#if OKC_EARLYW
  if ((threadIdx.x & 31) == 0) run(OKC_EARLYW);
  __syncwarp();
  WS_JOIN();  // (this warp's part of the CTA-wide join, after its early stages)
  if ((threadIdx.x & 31) != 0) return;
#endif
  run(0x7fffffff);
}""", """#if OKC_EARLYW
  if ((threadIdx.x & 31) == 0) run(OKC_EARLYW);
  __syncwarp();
  WS_JOIN();  // (this warp's part of the CTA-wide join, after its early stages)
  if ((threadIdx.x & 31) != 0) return;
#endif
#if OKC_XORD
  // XORD: the first XORD stages, then the x producer's first slices (they must not queue behind the whole ring's
  // weight bytes in the SM's response FIFO), then the rest; bounded wait
  run(OKC_XORD);
  {
    const unsigned long long t0 = gtimer();
    while (*reinterpret_cast<volatile int*>(&S.fseq) == 0 && gtimer() - t0 < (unsigned long long)OKC_XORDT) __nanosleep(32);
  }
#endif
  run(0x7fffffff);
}""")
# x producer: flag after the first min(NX, phase-A stages) slices (or at once when phase A is empty)
rep("""  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;""", """  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    if (OKC_XORD && pb == 0 && g1 == g0) *reinterpret_cast<volatile int*>(&S.fseq) = 1;  // (XORD: nothing to wait for)""")
rep("""      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }""", """      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (OKC_XORD && pb == 0 && i == min(WGS_NX, g1 - g0) - 1) *reinterpret_cast<volatile int*>(&S.fseq) = 1;  // XORD
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
