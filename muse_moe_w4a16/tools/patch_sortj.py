"""SORTJ: the external WGS kernel's fat jobs ordered by n-tile count (descending, stable) instead of expert order.

The stream-K ranges walk the job list; a CTA whose range crosses a job boundary usually switches token variant (NTT)
in expert order, so it runs a second cold first segment (H200 first-NTT stages +10-25%, wait1 p90 x4) and ends its
phase late (phase-A end spread 15-18 us at bs256, corr(end, stage sum) 0.9+). With the fat jobs grouped by NTT only
the CTAs at the few NTT-group edges switch variant. Skinny jobs (NTT 1) stay after the fat ones, unchanged. Every user
of the job arrays (ranges, gather rows, x / weight producers, epilogues, final pass) reads the permuted jE / jS / jC.
Hybrid file, _X_CUDA_SRC only; -DOKC_SORTJ=1 (default 0: as before).
usage: python tools/patch_sortj.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_SORTJ\n#define OKC_SORTJ 0  // tools/patch_sortj.py\n#endif")
rep("""    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)""", """    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if OKC_WGS && OKC_SORTJ
    if (nfTot <= 96) {  // SORTJ: fat jobs by n-tile count, descending and stable (counting sort, 3 jobs per lane)
      int je[3], js[3], jc[3], dst[3];
#pragma unroll
      for (int r = 0; r < 3; ++r) {
        const int f = r * 32 + lane;
        je[r] = f < nfTot ? S.jE[f] : 0; js[r] = f < nfTot ? S.jS[f] : 0; jc[r] = f < nfTot ? S.jC[f] : 0; dst[r] = f;
      }
      int base = 0;
#pragma unroll 1
      for (int key = FT_T / 8; key >= 1; --key) {
#pragma unroll
        for (int r = 0; r < 3; ++r) {
          const bool m = r * 32 + lane < nfTot && ((jc[r] + 7) >> 3) == key;
          const unsigned bal = __ballot_sync(0xffffffffu, m);
          if (m) dst[r] = base + __popc(bal & ((1u << lane) - 1u));
          base += __popc(bal);
        }
      }
      __syncwarp();
#pragma unroll
      for (int r = 0; r < 3; ++r)
        if (r * 32 + lane < nfTot) { S.jE[dst[r]] = je[r]; S.jS[dst[r]] = js[r]; S.jC[dst[r]] = jc[r]; }
      __syncwarp();
    }
#endif
#if !OKC_WGS  // (the WGS build has no fat queue)""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
