# p390: q_len-1 sliding windows (attn_kernel STAGES = 4, both KV heads per CTA: decode16/32 sliding): each warp takes its
# 32-key slice of TWO tiles per pass with two accumulator sets (independent chains interleave: one warp per scheduler
# exposes every latency), and all four ring slots are in flight from the start (the prologue's tiles 0..2 + tile 3 now,
# then two tiles per pass into the pair just consumed); one CTA barrier per pass.
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
old = '''  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled'''
assert s.count(old) == 1
new = '''  } else if (L == 1 && STAGES == 4 && !ONEH && !HS && !D1S && !D1F && p.window != 0) {
    // tile pairs: warp (h, half) runs its slice of tiles it and it + 1 (accumulators a1, a1b) in one pass
    Acc1 a1b;
    a1b.m[0] = a1b.m[1] = -INFINITY; a1b.l[0] = a1b.l[1] = 0.f;
    #pragma unroll
    for (int dm = 0; dm < 4; dm++) a1b.o[dm][0] = a1b.o[dm][1] = a1b.o[dm][2] = a1b.o[dm][3] = 0.f;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it += 2) {
      if (it == 0) cp_wait<1>();   // tiles 0, 1 (the prologue's tile 2 may pend)
      else cp_wait<0>();           // tiles it, it + 1 (issued in the previous pass)
      csync();                     // landed everywhere; everyone is done with tiles it - 2, it - 1
      if (it == 0) {
        issue_gather(STAGES - 1, true);   // tile 3 into the fourth slot
        issue_idx(2 * STAGES - 1);
        cp_commit();
      } else {
        issue_gather(it + 2, true);       // the slots of tiles it - 2, it - 1
        issue_gather(it + 3, true);
        issue_idx(it + 2 * STAGES - 1);
        issue_idx(it + 2 * STAGES);
        cp_commit();
      }
      const int pos0 = p0 + it * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      tile_l1(tiles + (it % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp >> 1), g, t);
      if (it + 1 < ntiles) {
        const int pos1 = pos0 + TILE;
        const bool need_mask1 = (pos1 + TILE > safe_hi) || (pos1 < safe_lo);
        tile_l1(tiles + ((it + 1) % STAGES) * TILE * 256, pos1, p0, p1, need_mask1, qb, a1b, cs, h, 32 * (warp >> 1), g, t);
      }
    }
    #pragma unroll
    for (int c = 0; c < 2; c++) {   // a1 <- a1 (+) a1b
      const float mn = fmaxf(a1.m[c], a1b.m[c]);
      const float wa = (a1.m[c] == -INFINITY) ? 0.f : ex2(a1.m[c] - mn);
      const float wb = (a1b.m[c] == -INFINITY) ? 0.f : ex2(a1b.m[c] - mn);
      a1.l[c] = a1.l[c] * wa + a1b.l[c] * wb;
      #pragma unroll
      for (int dm = 0; dm < 4; dm++) {
        a1.o[dm][c] = a1.o[dm][c] * wa + a1b.o[dm][c] * wb;
        a1.o[dm][c + 2] = a1.o[dm][c + 2] * wa + a1b.o[dm][c + 2] * wb;
      }
      a1.m[c] = mn;
    }
  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled'''
s = s.replace(old, new)
open(dst, "w").write(s)
print("wrote", dst)
