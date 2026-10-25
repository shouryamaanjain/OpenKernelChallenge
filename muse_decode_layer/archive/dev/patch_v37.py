"""sub_v37 = sub_v35 + MoE: round-robin A units (phases without W units) + a closed-form fast path for the cost-balanced
A range when no CTA's W cost can exceed the per-CTA target (the general difference-array path stays as fallback)."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v35.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v37.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v35{a}"', f'"muse_layer_v37{a}"')
FAST = r'''
// Closed-form A range (same result convention as cta_range) when no CTA's W cost can exceed the per-CTA target tau:
// then cap_c = tau - wcost_c for every CTA, pre_b = b tau - sum_{c<b} wcost_c, total = G tau - tw. Lane o handles W
// expert o (units [wb[o], wb[o+1]) in snake rows of G). Returns false when clamping is possible (general path).
__device__ bool cta_range_fast(Sched& S, int ph, int lane) {
  const int G = gridDim.x, b = blockIdx.x;
  const int nW = S.nW[ph], nA = S.nA[ph] - S.dp[ph];
  const int* wb = S.wb[ph];
  int tw = 0, wpre = 0, wme = 0, cmax = 0;
  if (lane < S.nwe) {
    const int u0 = wb[lane], u1 = wb[lane + 1], c = S.wc[lane];
    tw = (u1 - u0) * c;
    cmax = c;
    for (int r = u0 / G; r * G < u1; r++) {
      const bool odd = r & 1;
      const int lo = odd ? r * G + G - b : r * G, hi = odd ? r * G + G : r * G + b;   // units of CTAs < b
      const int a = max(u0, lo), e = min(u1, hi);
      if (e > a) wpre += (e - a) * c;
      const int me = r * G + (odd ? G - 1 - b : b);
      if (me >= u0 && me < u1) wme += c;
    }
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    tw += __shfl_xor_sync(FULL, tw, d);
    wpre += __shfl_xor_sync(FULL, wpre, d);
    wme += __shfl_xor_sync(FULL, wme, d);
    cmax = max(cmax, __shfl_xor_sync(FULL, cmax, d));
  }
  const int tau = (nA * CA + tw + G - 1) / G;
  const int rows = (nW + G - 1) / G;
  if (rows * cmax > tau) return false;
  const int pre = b * tau - wpre, cap = tau - wme, total = G * tau - tw;
  const float f = total > 0 ? (float)nA / (float)total : 0.f;
  const int a0 = min(nA, __float2int_rd((float)pre * f + 0.5f));
  const int a1 = min(nA, __float2int_rd((float)(pre + cap) * f + 0.5f));
  if (lane == 0) {
    S.a0[ph] = a0;
    S.a1[ph] = a1;
    st_release_cta(&S.rready[ph], 1);
  }
  __syncwarp();
  return true;
}
'''
sub1("// warp 0: expert order (heaviest first), pair-list offsets, W/A classification and this CTA's schedule\n",
     FAST + "\n// warp 0: expert order (heaviest first), pair-list offsets, W/A classification and this CTA's schedule\n")
if "{ if (S.nW[ph] > 0) cta_range(S, ph, lane); if (lane == 0) TRACE(100 + ph); }" in s:
    sub1("{ if (S.nW[ph] > 0) cta_range(S, ph, lane); if (lane == 0) TRACE(100 + ph); }",
         "{ if (S.nW[ph] > 0 && !cta_range_fast(S, ph, lane)) cta_range(S, ph, lane); if (lane == 0) TRACE(100 + ph); }")
else:
    sub1("    if (S.nW[ph] > 0) cta_range(S, ph, lane);\n", "    if (S.nW[ph] > 0 && !cta_range_fast(S, ph, lane)) cta_range(S, ph, lane);\n")
sub1('st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 0)', 'st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 1)')
open(OUT, "w").write(s)
print("wrote", OUT)
