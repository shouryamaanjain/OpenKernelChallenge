# v285 = v284 + attn8g3 final merge for C > 4 (verify1 sliding, C = 12): 8 lanes per row (8 dims each) take every
# contribution with the fixed reference (weights l 2^(m - OFFSET): logits are bounded, m finite), all loads in flight:
# no max pass and no shuffle rounds.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
i0 = k.index("  if (C > 4) {\n  // ---- 5. merge this CTA's rows: one warp per row")
i1 = k.index("  } else {\n  // ---- 5. merge this CTA's rows: G groups of 8 lanes per row")
new = r'''  if (C > 4) {
  // ---- 5. merge this CTA's rows: 8 lanes per row (8 dims each) take all C contributions, weights l 2^(m - OFFSET)
  // (fixed reference: the logits are bounded and m is finite), every load in flight, no max pass, no shuffle rounds.
  // K > 1: the cluster result goes to global memory and the request's last cluster merges.
  {
    constexpr int RPR = 512 / 8;
    const int d8 = tid & 7;
    #pragma unroll 1
    for (int ri0 = 0; ri0 < nmine; ri0 += RPR) {
      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;
      const size_t rstr = (size_t)nmine_max * PSTR_H1;
      float2 ml[16];
      uint4 hv[16];
      #pragma unroll
      for (int u = 0; u < 16; u++) {
        if (u < C) {
          ml[u] = *reinterpret_cast<const float2*>(rows + u * rstr + 32);
          hv[u] = reinterpret_cast<const uint4*>(rows + u * rstr)[d8];
        }
      }
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 16; u++) {
        if (u < C) {
          const float w = ml[u].y * ex2(ml[u].x - OFFSET);
          lsum += w;
          const uint32_t hw[4] = {hv[u].x, hv[u].y, hv[u].z, hv[u].w};
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hw[e]));
            acc[2 * e] = fmaf(w, f.x, acc[2 * e]);
            acc[2 * e + 1] = fmaf(w, f.y, acc[2 * e + 1]);
          }
        }
      }
      const int j = row >> 3, qh = hkv * 8 + (row & 7);
      if (p.K == 1) {
        // rms norm over the row's 64 dims (8 lanes x 8) x sigmoid(gate) -> bf16
        const float inv = vs * rcp_approx(lsum);
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 8; e++) { acc[e] *= inv; ss = fmaf(acc[e], acc[e], ss); }
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        if (act) {
          const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
          const uint4 gv = *reinterpret_cast<const uint4*>(gs + ri * 128 + d8 * 16);
          const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
          uint32_t ov[4];
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const float2 gf = __half22float2(*reinterpret_cast<const __half2*>(&gw[e]));
            __nv_bfloat162 ob = __floats2bfloat162_rn(acc[2 * e] * rr * gf.x, acc[2 * e + 1] * rr * gf.y);
            ov[e] = *reinterpret_cast<uint32_t*>(&ob);
          }
          *reinterpret_cast<uint4*>(p.out + (tok0 + j) * p.Hq * 64 + qh * 64 + 8 * d8) = make_uint4(ov[0], ov[1], ov[2], ov[3]);
        }
      } else if (act) {   // (sum w O, sum w l) 2^OFFSET = the absolute sums of the global merge
        float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;
        const float sc = ex2(OFFSET);
        red_add_v4(ga + 8 * d8, acc[0] * sc, acc[1] * sc, acc[2] * sc, acc[3] * sc);
        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
'''
k = k[:i0] + new + k[i1:]
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
