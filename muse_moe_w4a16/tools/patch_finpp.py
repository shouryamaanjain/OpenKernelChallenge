"""FINPP: the external WGS kernel's split-unit finisher reads back the fixup partials two n-tiles at a time, and each
pair's loads were issued only after the previous pair's zeroing stores and epilogue: ntt / 2 serialized L2 round trips
behind the SM's in-flight weight bytes (local bs128 per-segment budget: phase-A flush median 2.4-2.7 us, p90 5-6 us).
Software-pipelined: the next pair's loads go out before the current pair's stores and epilogue (different fixup tiles:
no aliasing), so the round trips overlap the epilogue work. Two pairs (4 float4) live instead of FINRB's whole set
(FINRB spilled at the 96-register cap). Hybrid file, _X_CUDA_SRC only; -DOKC_FINPP=1 (default 0).
usage: python tools/patch_finpp.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_FINPP\n#define OKC_FINPP 0  // tools/patch_finpp.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
rep("""  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {""", """#if OKC_FINPP
  // FINPP: the next pair's loads are issued before this pair's zeroing stores and epilogue (other fixup tiles)
  {
    float4 v[2], w[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) v[k] = k < ntt ? __ldcg(reinterpret_cast<const float4*>(fb + k * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
        w[k] = nt0 + 2 + k < ntt ? __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + 2 + k) * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt) {
          *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
          const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
          wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
        }
      v[0] = w[0];
      v[1] = w[1];
    }
  }
  if (false)
#endif
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {""")
if "const float* d4, int pbr)" in src:  # (on top of tools/patch_shpb.py: the epilogue takes the run-time phase)
    rep("""          const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
          wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
        }
      v[0] = w[0];""", """          const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
          if (pbi) wgs_epi_tile<true>(p, S, j, r16, nt0 + k, d4, 1);
          else wgs_epi_tile<false>(p, S, j, r16, nt0 + k, d4, 0);
        }
      v[0] = w[0];""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
