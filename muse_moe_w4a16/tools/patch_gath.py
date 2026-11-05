"""Patch (after patch_xrel / patch_xl2) the external WGS kernel with OKC_GATHV (off unless -DOKC_GATHV=1): the phase-A
x gather loads each row's 512-B stage slice with one coalesced 16-B load per lane (warp w = stage w) and applies the
KPERM3 permutation through a 512-B shared-memory scratch per warp, instead of four scattered 4-B loads per thread
(each pulling a 32-B sector: ~8x the L2 traffic of the row). The gather gates every CTA's first x stage (xready counts
every CTA's rows of a job), so its latency is the kernel's start-up.

usage: python tools/patch_gath.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


old = """          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }"""
new = """#if OKC_GATHV
          // GATHV: the stage's 512 B, one coalesced 16-B load per lane (permuted below through shared memory)
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256) + (tid & 31));
#else
          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
#endif"""
rep(old, new)
old = """#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  CTA_SYNC();"""
new = """#if OKC_GATHV
    {  // KPERM3 through this warp's 512-B scratch (the weight ring: no producer has started yet): lane G takes the
       // bf16 pairs B(G) + 32 t, t = 0..3, of the stage, B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
      const int G = tid & 31, B = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);
      unsigned* scr = reinterpret_cast<unsigned*>(S.xbuf_ptr) + (tid >> 5) * 128;
#pragma unroll
      for (int k = 0; k < GB; ++k) {
        const bool act = __any_sync(0xffffffffu, d[k] != nullptr);  // (warp-uniform: one row per k for the whole warp)
        if (!act) continue;
        reinterpret_cast<uint4*>(scr)[G] = v[k];
        __syncwarp();
        const uint4 o = make_uint4(scr[B], scr[B + 32], scr[B + 64], scr[B + 96]);
        __syncwarp();
        if (d[k]) *d[k] = o;
      }
    }
#else
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
#endif
  }
  CTA_SYNC();"""
rep(old, new)
rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_GATHV\n#define OKC_GATHV 0\n#endif\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
