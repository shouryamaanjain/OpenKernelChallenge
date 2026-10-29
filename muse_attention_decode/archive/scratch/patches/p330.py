# p330 (on p329): plain split-KV for the batched q_len-1 sliding windows (no clusters: CTAs spread evenly over the SMs,
# where 16-CTA / 12-CTA clusters doubled 76 SMs up and left 16 idle): attn_kernel DRA instance (bit 29): each warp
# red.adds its rows' (sum w O, sum w l) (fixed reference) into the request's accumulators, one acq_rel arrival per CTA,
# the request's last CTA normalizes and stores. Knobs SL1_K16 / SL1_K32 (K splits, with SL1_C16 / SL1_C32 = 1).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, anchor=None, cnt=1):
    global s
    st = s.index(anchor) if anchor else 0
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, bool DRA = false>")
A = "attn_kernel(Params p, int chunk) {"
rep("""  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's""",
"""  if constexpr (DRA && L == 1) {   // plain split-KV (clusters of 1): this warp's rows straight into the request's accumulators
    float* gp = p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR;
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      float l = a1.l[c];
      l += __shfl_xor_sync(0xffffffffu, l, 4);
      l += __shfl_xor_sync(0xffffffffu, l, 8);
      l += __shfl_xor_sync(0xffffffffu, l, 16);
      const float sc = (a1.m[c] == -INFINITY) ? 0.f : ex2(a1.m[c] - OFFSET);
      const int row = h * 8 + 2 * t + c;
      float* ga = gp + row * PSTR + 8 * g;   // dims 8g..8g+7
      red_add_v4(ga, a1.o[0][c] * sc, a1.o[0][c + 2] * sc, a1.o[1][c] * sc, a1.o[1][c + 2] * sc);
      red_add_v4(ga + 4, a1.o[2][c] * sc, a1.o[2][c + 2] * sc, a1.o[3][c] * sc, a1.o[3][c + 2] * sc);
      if (g == 0) red_add_f32(gp + row * PSTR + 64, l * sc);
    }
    csync();
    if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
    csync();
    if (s_flag[0] == 0) return;
    {   // the request's last CTA: 16 rows x 8 lanes (8 dims each), re-zeroed for the next call
      const int row = tid >> 3, d8 = tid & 7;
      float* ga = gp + row * PSTR;
      const float4 va = __ldcg(reinterpret_cast<const float4*>(ga) + 2 * d8);
      const float4 vb = __ldcg(reinterpret_cast<const float4*>(ga) + 2 * d8 + 1);
      const float vl = __ldcg(ga + 64);
      const float o8[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
      reinterpret_cast<float4*>(ga)[2 * d8] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga)[2 * d8 + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[64] = 0.f;
      const uint4 gv = *reinterpret_cast<const uint4*>(gs + row * 128 + d8 * 16);
      finalize_row8s(p, vl, o8, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, true);
    }
    return;
  }
  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's""", A)
# host: DRA instance for sliding windows with clusters of 1 and K > 1
rep("""  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full""",
"""  if (l1st != 3 && window != 0 && C == 1 && K > 1 && !(pt_prefetch & 4194304) && (pt_prefetch & 536870912))   // sliding, plain split (bit 29)
    kern = attn_kernel<1, STAGES, false, false, false, false, false, true>;
  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full""")
rep("SL1_C16 = None; SL1_C32 = None; SL8_C16 = None; SL8_C32 = None",
    "SL1_C16 = None; SL1_C32 = None; SL1_K16 = None; SL1_K32 = None; SL8_C16 = None; SL8_C32 = None\nSL1_DRA = 1   # q_len 1 sliding windows with clusters of 1 and K > 1: plain split-KV with direct accumulation (bit 29)")
rep("""        K, C = 1, SL1_C16""", """        K, C = SL1_K16 or 1, SL1_C16""")
rep("""        K, C = 1, SL1_C32""", """        K, C = SL1_K32 or 1, SL1_C32""")
rep("""                  | (4194304 if oneh else 0),""", """                  | (4194304 if oneh else 0)
                  | (536870912 if (length == 1 and cfg["window"] and C == 1 and K > 1 and SL1_DRA) else 0),""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v330"', s)
open(dst, "w").write(s)
print("ok")
