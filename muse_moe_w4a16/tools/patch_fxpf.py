"""FXPF (WGS W path): right after wgs_ranges, the x-producer warp prefetches into L2 (evict_last) the lines its CTA's
split-unit fixups will touch in this call: for each phase whose range ends mid-unit and holds that unit's first stage
(fixup slot = this CTA), the slot's partial-sum region for the unit's n-tiles (4 warpgroups x ntt x 2 KB) and its
count line; CTA 0 also prefetches the doneAs counters. These lines were zeroed by the previous call and pushed to
DRAM by the judge's flush, so the shares' red.adds (and the release ordered after them) otherwise wait for DRAM
fills queued behind the weight stream. Default 0 = unchanged. usage: python tools/patch_fxpf.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
ALT = src.index('_X_ALT_SRCS["helper0"]') if '_X_ALT_SRCS["helper0"]' in src else len(src)


def rep(a, b):
    global src
    k = src.find(a)
    assert 0 <= k < ALT, (a[:80], k)
    assert src.find(a, k + 1, ALT) < 0, ("not unique", a[:80])
    src = src[:k] + b + src[k + len(a):]


rep("#ifndef OKC_EPITANH\n", "#ifndef OKC_FXPF\n#define OKC_FXPF 0  // tools/patch_fxpf.py: L2 pre-fill of this CTA's fixup slot / doneAs lines\n#endif\n#ifndef OKC_EPITANH\n")
rep("""  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();""", """  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#if OKC_FXPF
  {
    const int fl = threadIdx.x & 31;
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
      if (g1 > g0 && (g1 & 15) != 0 && ue >= g0) {  // this CTA holds that split unit's first stage: slot = this CTA
        const int j = (ue >> 4) >> (pb ? 4 : 5), ntt = (S.jC[j] + 7) >> 3;
        const int nl = ntt * 16;  // 128-B lines per warpgroup (ntt x 512 floats)
        for (int i = fl; i < 4 * nl; i += 32) {
          const float* a = wgs_fix(p, pb) + (size_t)(blockIdx.x * 4 + i / nl) * WGS_FIXW + (size_t)(i % nl) * 32;
          asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
        }
        if (fl == 0) asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(wgs_cnt(p, pb) + blockIdx.x * 4));
      }
    }
    if (blockIdx.x == 0)
      for (int i = fl; i < (EMAX / 8 + 8) * 16 / 32 + 1; i += 32)  // doneAs: 16 ints per job
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p.doneAs + i * 32));
  }
#endif""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
