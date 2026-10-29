# p326 (on p325): attn8g3 C > 4 owner merge (verify1 sliding) with two threads per (row, 16-byte chunk): thread
# (row ri, chunk c, half kh) sums contributions kh, kh + 2, ... (fixed reference: plain weighted sums), one shuffle
# joins the halves, three more give the row's sum of squares; every load of a contribution is independent.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
k0 = s.index("attn8g3_kernel(Params p, int chunk) {")
a = s.index("  if (C > 4) {\n  // ---- 5. merge this CTA's rows: one warp per row", k0)
b = s.index("  } else {\n  // ---- 5. merge this CTA's rows: G groups of 8 lanes", a)
new = r'''  if (C > 4) {
  // ---- 5. merge this CTA's rows: thread (row ri, 16-byte chunk c, half kh) sums contributions kh, kh + 2, ...
  // with weights l 2^(m - OFFSET) (fixed reference: bounded logits; absent contributions have l = 0); one shuffle
  // joins the halves. K > 1: the cluster result goes to global memory and the request's last cluster merges.
  {
    const int ri = tid >> 4, c = (tid >> 1) & 7, kh = tid & 1;
    const bool act = ri < nmine;
    const int rr = act ? ri : 0;
    const float* rows = RX + rr * PSTR_H1;
    const size_t rstr = (size_t)nmine_max * PSTR_H1;
    float acc[8], lsum = 0.f;
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] = 0.f;
    #pragma unroll
    for (int u = 0; u < 8; u++) {
      const int k = kh + 2 * u;
      if (k < C) {
        const float2 ml = *reinterpret_cast<const float2*>(rows + k * rstr + 32);
        const uint4 hv = reinterpret_cast<const uint4*>(rows + k * rstr)[c];
        const float w = ml.y * ex2(ml.x - OFFSET);
        lsum += w;
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
          acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
          acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
        }
      }
    }
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    #pragma unroll
    for (int e = 0; e < 8; e++) acc[e] += __shfl_xor_sync(0xffffffffu, acc[e], 1);
    const int row = rank + C * rr;
    const int j = row >> 3, qh = hkv * 8 + (row & 7);
    if (Kp == 1) {
      // rms norm over the row's 64 dims (8 chunks x 8) x sigmoid(gate) -> bf16
      const float inv = vs * rcp_approx(lsum);
      float ss = 0.f;
      #pragma unroll
      for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      if (act && kh == 0) {
        const float rq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint4 gv = *reinterpret_cast<const uint4*>(gs + rr * 128 + c * 16);
        const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ov[4];
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
          __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rq * gf.x, acc[2 * e + 1] * rq * gf.y);
          ov[e] = *reinterpret_cast<uint32_t*>(&ob);
        }
        *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * c) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
      }
    } else if (act && kh == 0) {
      float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
      const float sc = ex2(OFFSET);
      red_add_v4(ga + 8 * c, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
      red_add_v4(ga + 8 * c + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
      if (c == 0) red_add_f32(ga + 64, lsum * sc);
    }
  }
'''
s = s[:a] + new + s[b:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v326"', s)
open(dst, "w").write(s)
print("ok")
