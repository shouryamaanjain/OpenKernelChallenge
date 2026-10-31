# p383: decode1 full (D1F) tail: each CTA takes a relaxed ticket on its rank's counter at its loop end; the one that draws
# the last ticket finalizes the rank's rows WITHOUT its own red.add + release round trip: it keeps its merged rows, waits
# (acquire poll) until the other clusters' red.adds are released, then adds them to its own. Others red.add and release.
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')

def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)

# helpers
rep('''DEVI void red_add_f32(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;\\n" :: "l"(a), "f"(x) : "memory"); }''',
    '''DEVI void red_add_f32(float* a, float x) { asm volatile("red.global.add.f32 [%0], %1;\\n" :: "l"(a), "f"(x) : "memory"); }
DEVI int atom_add_relaxed(int* a, int x) { int o; asm volatile("atom.add.relaxed.gpu.global.s32 %0, [%1], %2;\\n" : "=r"(o) : "l"(a), "r"(x) : "memory"); return o; }
DEVI void red_add_release(int* a, int x) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" :: "l"(a), "r"(x) : "memory"); }
DEVI int ld_acquire(const int* a) { int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(a) : "memory"); return v; }''')

# ticket at the loop end (D1F: rank's done counter at counter[rank], ticket counter at counter[16 + rank])
rep('''  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's''',
    '''  int d1tk = 0;   // D1F: this CTA's ticket among the request's Kp CTAs of its rank (Kp - 1: it finalizes the rank's rows)
  if constexpr (D1F) { if (tid == 0) d1tk = atom_add_relaxed(p.counter + 16 + rank, 1); }
  if (ONEH) {   // warp pairs (2k, 2k + 1) hold halves of the same rows' keys: the odd warp's (O, m, l) joins the even warp's''')

# in lean(): the finalizing CTA keeps its merged row in shared memory instead of red.add-ing it
rep('''      if (ws != 0 || !rowok) return;
      if (Kp == 1) {   // RMS norm x sigmoid(gate) (normalized first: the sums carry 2^m and their squares overflow)''',
    '''      if (ws != 0 || !rowok) return;
      const bool d1fin = D1F && __shfl_sync(0xffffffffu, d1tk, 0) == Kp - 1;
      if (Kp == 1) {   // RMS norm x sigmoid(gate) (normalized first: the sums carry 2^m and their squares overflow)''')
rep('''      } else if (k2 == 0) {
        red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
        if (d4 == 0) red_add_f32(ga + 64, ls);
      }
    };''',
    '''      } else if (k2 == 0) {
        if (d1fin) {   // kept for the finalize (16 lanes x (4 dims + l))
          float* own = reinterpret_cast<float*>(tiles) + 1024 + 8 * d4;
          *reinterpret_cast<float4*>(own) = make_float4(a0, a1, a2, a3);
          own[4] = ls;
        } else {
          red_add_v4(ga + 4 * d4, a0, a1, a2, a3);
          if (d4 == 0) red_add_f32(ga + 64, ls);
        }
      }
    };''')

# tail
rep('''  if (Kp == 1) return;
  csync();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
  csync();
  if (s_flag[0] == 0) return;
  // the request's last cluster: its rows' accumulated (sum w O, sum w l), 16 threads per row; re-zeroed for the next call
''', '''  if (Kp == 1) return;
  if constexpr (D1F) {   // one row per CTA (nmine == 1): rank's row
    if (tid == 0) s_flag[1] = d1tk == Kp - 1;
    csync();
    if (s_flag[1] == 0) {   // this CTA's red.adds are issued: release them on the rank's done counter
      if (tid == 0) red_add_release(p.counter + rank, 1);
      return;
    }
    if (tid == 0) {   // the other Kp - 1 CTAs of this rank released their sums; reset both counters for the next call
      while (ld_acquire(p.counter + rank) < Kp - 1) {}
      p.counter[rank] = 0;
      p.counter[16 + rank] = 0;
    }
    csync();
    if (tid < 16) {
      const int d4 = tid, row = rank;
      float* ga = p.gpart + ((size_t)(b * p.ngrp + grp) * ROWS + row) * PSTR;
      const float* own = reinterpret_cast<const float*>(tiles) + 1024 + 8 * d4;
      const float4 go = __ldcg(reinterpret_cast<const float4*>(ga) + d4), oo = *reinterpret_cast<const float4*>(own);
      Part4 a;
      a.m = 0.f;
      a.l = __ldcg(ga + 64) + own[4];
      a.o = make_float4(go.x + oo.x, go.y + oo.y, go.z + oo.z, go.w + oo.w);
      reinterpret_cast<float4*>(ga)[d4] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d4 == 0) ga[64] = 0.f;
      const int j = row >> 4, qh = grp * 16 + (row & 15);
      const uint2 gv = *reinterpret_cast<const uint2*>(gs + d4 * 8);
      finalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, true);
    }
    return;
  }
  csync();
  if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp);
  csync();
  if (s_flag[0] == 0) return;
  // the request's last cluster: its rows' accumulated (sum w O, sum w l), 16 threads per row; re-zeroed for the next call
''')
open(dst, "w").write(s)
print("wrote", dst)
