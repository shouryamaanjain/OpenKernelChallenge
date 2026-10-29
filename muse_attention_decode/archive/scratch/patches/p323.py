# v323 = base (with p320's workspace copies) + attn_kernel DRA mode for decode1 full as plain split-KV (clusters of 1):
# each warp adds its partial rows (absolute scale 2^(m - OFFSET)) straight into gpart copy kc % ncop (no DSMEM
# self-push / merge), the request's last CTA sums the copies with every load in flight (16 rows x 8 lanes) and finalizes.
# (H200 probe20: our clusters-of-1 path lost 1.6 us to the self-merge and 2.6 us to serial copy loads.) Flag bit 29.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, bool DRA = false>")
rep("""  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's""",
"""  if constexpr (DRA && L == 1) {   // plain split-KV (clusters of 1): this warp's rows straight into gpart copy kc % ncop
    float* gp = p.gpart + (size_t)(kc % p.ncop) * p.B * p.ngrp * ROWS * PSTR + (size_t)(b * p.ngrp + grp) * ROWS * PSTR;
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
    {   // the request's last CTA: 16 rows x 8 lanes (8 dims each), every copy's loads in flight, re-zeroed
      const int row = tid >> 3, d8 = tid & 7;
      float* ga = p.gpart + (size_t)(b * p.ngrp + grp) * ROWS * PSTR + row * PSTR;
      const size_t cstr = (size_t)p.B * p.ngrp * ROWS * PSTR;
      float4 va[4], vb[4];
      float vl[4];
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        if (c < p.ncop) {
          va[c] = __ldcg(reinterpret_cast<const float4*>(ga + c * cstr) + 2 * d8);
          vb[c] = __ldcg(reinterpret_cast<const float4*>(ga + c * cstr) + 2 * d8 + 1);
          vl[c] = __ldcg(ga + c * cstr + 64);
        } else {
          va[c] = vb[c] = make_float4(0.f, 0.f, 0.f, 0.f);
          vl[c] = 0.f;
        }
      }
      float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ls = 0.f;
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        o8[0] += va[c].x; o8[1] += va[c].y; o8[2] += va[c].z; o8[3] += va[c].w;
        o8[4] += vb[c].x; o8[5] += vb[c].y; o8[6] += vb[c].z; o8[7] += vb[c].w;
        ls += vl[c];
        if (c < p.ncop) {
          reinterpret_cast<float4*>(ga + c * cstr)[2 * d8] = make_float4(0.f, 0.f, 0.f, 0.f);
          reinterpret_cast<float4*>(ga + c * cstr)[2 * d8 + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (d8 == 0) ga[c * cstr + 64] = 0.f;
        }
      }
      const uint4 gv = *reinterpret_cast<const uint4*>(gs + row * 128 + d8 * 16);
      finalize_row8s(p, ls, o8, vs, gv, tok0 + (row >> 4), grp * 16 + (row & 15), d8, true);
    }
    return;
  }
  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's""")
rep("""  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full""",
"""  if (l1st == 3 && p.sortn == 0 && B == 1 && C == 1 && K > 1 && Hkv == 2 && window == 0 && (pt_prefetch & 536870912))   // decode1 full, plain split
    kern = attn_kernel<1, 3, false, false, false, false, false, true>;
  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full""")
rep("""D1F_NCOP = 0              # decode1 full: 4 global-merge workspace copies (flag bit 28) when set""",
"""D1F_NCOP = 0              # decode1 full: 4 global-merge workspace copies (flag bit 28) when set
D1F_DRA = 0               # decode1 full with clusters of 1: direct per-warp accumulation (flag bit 29)""")
rep("""                  | (268435456 if (length == 1 and not cfg["window"] and batch * ngrp == 1 and D1F_NCOP) else 0),""",
"""                  | (268435456 if (length == 1 and not cfg["window"] and batch * ngrp == 1 and D1F_NCOP) else 0)
                  | (536870912 if (length == 1 and not cfg["window"] and batch * ngrp == 1 and D1F_DRA) else 0),""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
