"""FXPF2 (WGS W path): FXPF's L2 pre-fill (evict_last) of this CTA's fixup-slot partial-sum lines and count line for
the split units it owns (the unit holding its range's last stage started inside its range: fixup slot = this CTA),
plus (CTA 0) the doneAs counters -- issued by the 512 consumer threads right after the CTA's join, while they wait
for their first weight stage, instead of by the x producer (FXPF delayed the x producer's first TMA and lost
locally). These lines were zeroed by the previous call and pushed to DRAM by the judge's flush, so the first
red.adds into them (and the releases ordered after them) wait for DRAM fills queued behind the weight stream: H200
useg flush kind 2 costs 1.8-2.2 us in phase A vs 0.7 us in phase B, which reuses the same (by then L2-resident)
slots. Default 0 = unchanged. usage: python tools/patch_fxpf2.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
ALT = src.index('_X_ALT_SRCS["helper0"]') if '_X_ALT_SRCS["helper0"]' in src else len(src)


def rep(a, b):
    global src
    k = src.find(a)
    assert 0 <= k < ALT, (a[:80], k)
    assert src.find(a, k + 1, ALT) < 0, ("not unique", a[:80])
    src = src[:k] + b + src[k + len(a):]


rep("#ifndef OKC_EPITANH\n", "#ifndef OKC_FXPF2\n#define OKC_FXPF2 0  // tools/patch_fxpf2.py: consumer-side L2 pre-fill of fixup slot / doneAs lines\n#endif\n#ifndef OKC_EPITANH\n")
rep("""  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);""", """  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
#if OKC_FXPF2
  {
#pragma unroll 1
    for (int pb = 0; pb < (OKC_FXPF2 == 2 ? 1 : 2); ++pb) {  // (OKC_FXPF2 2: phase A's slots only)
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
      if (g1 > g0 && (g1 & 15) != 0 && ue >= g0) {  // this CTA holds that split unit's first stage: slot = this CTA
        const int j = (ue >> 4) >> (pb ? 4 : 5), ntt = (S.jC[j] + 7) >> 3;
        const int nl = ntt * 16;  // 128-B lines per warpgroup (ntt x 512 floats)
        for (int i = tid; i < (OKC_FXPF2 == 3 ? 0 : 4 * nl); i += NT) {  // (OKC_FXPF2 3: count / doneAs lines only)
          const float* a = wgs_fix(p, pb) + (size_t)(blockIdx.x * 4 + i / nl) * WGS_FIXW + (size_t)(i % nl) * 32;
          asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
        }
        if (tid == NT - 1) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(wgs_cnt(p, pb) + blockIdx.x * 4));
      }
    }
    if (blockIdx.x == 0)
      for (int i = tid; i < (EMAX / 8 + 8) * 16 / 32 + 1; i += NT)  // doneAs: 16 ints per job
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p.doneAs + i * 32));
  }
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
