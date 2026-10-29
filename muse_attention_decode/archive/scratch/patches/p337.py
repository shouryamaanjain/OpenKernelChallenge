# p337 (on v331b): attn8q softmax fast path. In steady state the reference R (eighths of a log2 unit, never decreasing)
# rarely changes, yet every tile waited on the row-max tree + quad shuffles + f32 conversions + rescale vote. Now P' is
# computed from the current R at once; a shuffle-free max of the clamped t values (t = 8x + 1656 for P' = 2^x) checks
# that no P' exceeds 448 (t <= 1726, the e4m3 maximum); only then (first tile, a new maximum > 0.75 above R) the warp
# takes the full softmax_h (new R, O rescale). Same rounding of every P' (P' <= 448 instead of <= 256 between updates).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
helper = r'''// Softmax numerators from the current reference only (no max pass): returns false when some P' would exceed 448
// (t > 1726 = f16 0x66BE: the caller then runs softmax_h for a new reference).
DEVI bool softmax_h_fast(const uint32_t (&sh)[16], const float (&R)[2], uint32_t a8, uint32_t (&pp)[2][4]) {
  const uint32_t c0 = f16x2(1720.f - R[0], 1720.f - R[0]), c1 = f16x2(1720.f - R[1], 1720.f - R[1]);
  uint32_t tt[16];
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    tt[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u);
    tt[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u);
  }
  uint32_t m[8];
  #pragma unroll
  for (int j = 0; j < 8; j++) m[j] = hmax2u(tt[2 * j], tt[2 * j + 1]);
  m[0] = hmax2u(hmax2u(m[0], m[1]), hmax2u(m[2], m[3]));
  m[4] = hmax2u(hmax2u(m[4], m[5]), hmax2u(m[6], m[7]));
  const uint32_t mx = hmax2u(m[0], m[4]);
  const bool ok = (mx & 0xffffu) <= 0x66BEu && (mx >> 16) <= 0x66BEu;
  if (!__all_sync(0xffffffffu, ok)) return false;
  uint32_t t[16];
  #pragma unroll
  for (int j = 0; j < 16; j++) t[j] = tt[j] * 128u + 0xffcd0000u;
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
  return true;
}
'''
anchor = "// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V)."
assert s.count(anchor) == 1
s = s.replace(anchor, helper + anchor)
Q = "attn8q_kernel(Params p, int chunk) {"
k = s.index(Q)
old = """      float alpha[2];
      softmax_h(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {"""
i = s.index(old, k)
assert i < s.index("attn8h_kernel(Params p, int chunk) {")
s = s[:i] + """      float alpha[2] = {1.f, 1.f};
      if (!softmax_h_fast(sh, R, a8, pr)) softmax_h(sh, R, cs8, a8, pr, alpha);   // new reference only when needed
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {""" + s[i + len(old):]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v337"', s)
open(dst, "w").write(s)
print("ok")
