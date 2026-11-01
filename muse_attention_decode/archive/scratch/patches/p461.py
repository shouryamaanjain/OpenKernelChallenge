# p461: decode1 full (attn_kernel D1F, K = 14 clusters of 16) cross-cluster merge with a ticket (E2 pattern): template flag E2D,
# runtime bit 31 (python D1F_E2). The lean merge keeps its row in registers; non-last clusters red.add + release a second
# counter; the last one (ticket) waits for it, adds its own row locally and finalizes.
# usage: p461.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false>")
a = s.index("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false>")
b = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel", a)
k = s[a:b]
def kr(old, new):
    global k
    assert k.count(old) == 1, (k.count(old), old[:90])
    k = k.replace(old, new)
kr("""  // ---- 5. merge this CTA's rows: one warp per row; lane (half k2, dims 4*d4..+3) takes contributions k2, k2 + 2, ...""",
   """  int e2_ticket = 0;   // E2D: the ticket (taken before the receive wait) and the row this thread keeps for the last cluster
  float e2_a[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
  bool e2_have = false;
  float* e2_ga = nullptr;
  if constexpr (E2D) { if (tid == 0) e2_ticket = atomicAdd(p.counter + (b * p.ngrp + grp) * C + rank, 1); }
  // ---- 5. merge this CTA's rows: one warp per row; lane (half k2, dims 4*d4..+3) takes contributions k2, k2 + 2, ...""")
kr("""      } else if (k2 == 0) {
        red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
        if (d4 == 0) red_add_f32(ga + 64, ls);
      }
    };""",
   """      } else if (k2 == 0) {
        if constexpr (E2D) { e2_a[0] = a0; e2_a[1] = a1; e2_a[2] = a2; e2_a[3] = a3; e2_a[4] = ls; e2_have = true; e2_ga = ga; }
        else {
          red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
          if (d4 == 0) red_add_f32(ga + 64, ls);
        }
      }
    };""")
kr("""  if (Kp == 1) return;
  csync();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
  csync();
  if (s_flag[0] == 0) return;""",
   """  if (Kp == 1) return;
  if constexpr (E2D) {   // (nmine == 1: the lean merge's row sits in threads 0..15)
    int* ctrA = p.counter + (b * p.ngrp + grp) * C + rank;
    int* ctrB = ctrA + p.B * p.ngrp * C;
    if (tid == 0) s_flag[0] = e2_ticket == Kp - 1;
    csync();
    if (s_flag[0] == 0) {
      if (e2_have) {
        red_add_v4(e2_ga + 4 * (lane & 15), e2_a[0], e2_a[1], e2_a[2], e2_a[3]);
        if ((lane & 15) == 0) red_add_f32(e2_ga + 64, e2_a[4]);
      }
      csync();
      if (tid == 0) red_release_gpu(ctrB, 1);
      return;
    }
    if (tid == 0) {
      while (ld_acquire_gpu(ctrB) < Kp - 1) { }
      *ctrA = 0; *ctrB = 0;
    }
    csync();
  } else {
  csync();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
  csync();
  if (s_flag[0] == 0) return;
  }""")
kr("""    if (act) {
      a.o = __ldcg(reinterpret_cast<const float4*>(ga) + d4);
      a.l = __ldcg(ga + 64);
      reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d4 == 0) ga[64] = 0.f;
    }
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);""",
   """    if (act) {
      a.o = __ldcg(reinterpret_cast<const float4*>(ga) + d4);
      a.l = __ldcg(ga + 64);
      reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d4 == 0) ga[64] = 0.f;
      if (E2D && e2_have) { a.o.x += e2_a[0]; a.o.y += e2_a[1]; a.o.z += e2_a[2]; a.o.w += e2_a[3]; a.l += e2_a[4]; }
    }
    const int j = row >> 4, qh = grp * 16 + (row & 15);
    const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);
    finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);""")
s = s[:a] + k + s[b:]
rep("""    kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;""",
    """    kern = ((pt_prefetch >> 31) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, true>)
                                     : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>);""")
rep("G3_E2 = False            # verify1 full", "D1F_E2 = False           # decode1 full (attn_kernel D1F): ticket merge across its 14 clusters (bit 31)\nG3_E2 = False            # verify1 full")
rep("                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)",
    "                  | ((1 << 55) if (G3_E2 and headf and length == 8 and batch == 1) else 0)\n                  | ((1 << 31) if (D1F_E2 and length == 1 and not cfg[\"window\"] and batch == 1) else 0)")
open(dst, "w").write(s)
print("wrote", dst)
