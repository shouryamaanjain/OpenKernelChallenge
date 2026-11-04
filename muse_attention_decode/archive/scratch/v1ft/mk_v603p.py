# PROBE: v602p stamps + runtime tail switches (p.hsu = host V1F_DBG bits 36-39, L=8 headf only):
#   1 = WG0 skips its cluster_wait before the pushes (timing only), 2 = warp-per-row cluster merge (the C > 4 path) for C = 4,
#   4 = float4-vectorized in-CTA 3-way merge staging
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
I0, I1 = "__global__ void __launch_bounds__(512, 1) attn8g3_kernel(", "__global__ void __launch_bounds__(512, 1) attn8y_kernel("
def rep1(a, b, region=True):
    global s
    if region:
        i0 = s.index(I0); i1 = s.index(I1)
        mid = s[i0:i1]; assert mid.count(a) == 1, (mid.count(a), a[:80]); s = s[:i0] + mid.replace(a, b) + s[i1:]; return
    assert s.count(a) == 1, (s.count(a), a[:80]); s = s.replace(a, b)
rep1("""    p.pt_prefetch = pt_prefetch & 1;
    const bool g3fx = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope;""",
     """    p.pt_prefetch = pt_prefetch & 1;
    p.hsu = (int)((pt_prefetch >> 36) & 15);
    const bool g3fx = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope;""", False)
rep1("""      if (STP && tid == 0) stp[6] = ck64();
      cluster_wait();""", """      if (STP && tid == 0) stp[6] = ck64();
      if (!(p.hsu & 1)) cluster_wait();""")
rep1("""  if (STP && tid == 0) stp[8] = ck64();
  if (C > 4) {""", """  if (STP && tid == 0) stp[8] = ck64();
  if (C > 4 || (p.hsu & 2)) {""")
# vectorized staging: consumers 1, 2 store float4 (o[4j..4j+3]) at f4[j * 128 + wtid], j < 9, and (m0, m1) at f2 slot
rep1("""    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;
      #pragma unroll
      for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
      my[36 * 128 + wtid] = m[0];
      my[37 * 128 + wtid] = m[1];
    }""", """    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;
      if (p.hsu & 4) {
        #pragma unroll
        for (int j = 0; j < 9; j++) reinterpret_cast<float4*>(my)[j * 128 + wtid] = make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
        reinterpret_cast<float2*>(my + 36 * 128)[wtid] = make_float2(m[0], m[1]);
      } else {
      #pragma unroll
      for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
      my[36 * 128 + wtid] = m[0];
      my[37 * 128 + wtid] = m[1];
      }
    }""")
rep1("""    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];""", """    if (w == 0 && (p.hsu & 4)) {
      const float2 mv0 = reinterpret_cast<const float2*>(stg + 36 * 128)[wtid], mv1 = reinterpret_cast<const float2*>(stg + (38 + 36) * 128)[wtid];
      float w0[2], w1[2], w2[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float m1 = hf ? mv0.y : mv0.x, m2 = hf ? mv1.y : mv1.x;
        const float mm = fmaxf(fmaxf(m[hf], m1), m2);
        w0[hf] = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm); w1[hf] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm); w2[hf] = (m2 == -INFINITY) ? 0.f : ex2(m2 - mm);
        m[hf] = mm;
      }
      #pragma unroll
      for (int j = 0; j < 9; j++) {   // c = 4 j + 2 hf + e
        const float4 u1 = reinterpret_cast<const float4*>(stg)[j * 128 + wtid], u2 = reinterpret_cast<const float4*>(stg + 38 * 128)[j * 128 + wtid];
        o[4 * j] = fmaf(u2.x, w2[0], fmaf(u1.x, w1[0], o[4 * j] * w0[0]));
        o[4 * j + 1] = fmaf(u2.y, w2[0], fmaf(u1.y, w1[0], o[4 * j + 1] * w0[0]));
        o[4 * j + 2] = fmaf(u2.z, w2[1], fmaf(u1.z, w1[1], o[4 * j + 2] * w0[1]));
        o[4 * j + 3] = fmaf(u2.w, w2[1], fmaf(u1.w, w1[1], o[4 * j + 3] * w0[1]));
      }
    } else if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];""")
# the push code lives after the scalar merge's closing brace: make it run for both merge branches
s_old = """      if constexpr (DR) {   // C = 1: add (2^m O, 2^m l)"""
assert s.count(s_old) == 1
s = s.replace(s_old, """    }
    if (w == 0) {
      if constexpr (DR) {   // C = 1: add (2^m O, 2^m l)""")
rep1("V1F_SPLIT = None   #", "V1F_DBG = 0\nV1F_SPLIT = None   #", False)
rep1("                  | (2048 if (headf and DEEP_HEADF) else 0)\n", "                  | (2048 if (headf and DEEP_HEADF) else 0)\n                  | (((V1F_DBG & 15) << 36) if (headf and length == 8) else 0)\n", False)
s = s.replace('load_inline("muse_attn_v602p"', 'load_inline("muse_attn_v603p"')
open(dst, "w").write(s)
print("wrote", dst)
