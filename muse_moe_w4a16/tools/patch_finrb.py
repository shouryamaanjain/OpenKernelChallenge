"""FINRB: the external WGS kernel's split-unit finisher reads back ALL its n-tiles' partials (fixup buffer) before any
zeroing store or epilogue (one L2 round trip), instead of two tiles per round trip with each pair's loads issued after
the previous pair's stores (ntt / 2 serialized round trips, up to 4 at N64). The loads (fixup buffer) and the stores
(the same tiles' zeroing after they are read, the epilogue's xB / ybuf) do not overlap. Hybrid file, _X_CUDA_SRC
only; -DOKC_FINRB=1 (default 0). usage: python tools/patch_finrb.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_FINRB\n#define OKC_FINRB 0  // tools/patch_finrb.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
rep("""  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {""", """#if OKC_FINRB
  // FINRB: every n-tile's partials loaded first (one round trip), then the zeroing stores and epilogues
  {
    float4 v[WGS_NT];
#pragma unroll
    for (int k = 0; k < WGS_NT; ++k)
      if (k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + k * 512));
#pragma unroll
    for (int k = 0; k < WGS_NT; ++k)
      if (k < ntt) {
        *reinterpret_cast<float4*>(fb + k * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, k, d4);
      }
  }
  if (false)
#endif
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
