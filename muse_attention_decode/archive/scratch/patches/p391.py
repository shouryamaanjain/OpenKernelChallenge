# p391 = p390 with an explicitly interleaved two-tile body (tile_l1x2): the two tiles' QK chains, max reductions (shuffles
# side by side), exponentials and P.V chains are written together so the warp always has two independent chains in flight.
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
# 1. the interleaved body, right after tile_l1
anchor = '''// ---------------------------------------------------------------- q_len 8: S = Q.K^T
struct Acc8 {'''
assert s.count(anchor) == 1
x2 = r'''// Two tiles (ta, tb) of the same warp slice (keys key_off..key_off+31 of head h), accumulators A, B: written side by side.
DEVI void tile_l1x2(const uint8_t* ta, const uint8_t* tb, int pa0, int pb0, int v0, int v1, bool ma, bool mb, bool hb,
                    const uint32_t (&qb)[4][2], Acc1& A, Acc1& B, float cs, int h, int key_off, int g, int t) {
  float sa[2][4], sb[2][4];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    const int k0 = key_off + 16 * mi + g, k1 = k0 + 8;
    const uint4 xa0 = *reinterpret_cast<const uint4*>(krow(ta, k0, 4 * h + t));
    const uint4 xa1 = *reinterpret_cast<const uint4*>(krow(ta, k1, 4 * h + t));
    const uint4 xb0 = *reinterpret_cast<const uint4*>(krow(tb, k0, 4 * h + t));
    const uint4 xb1 = *reinterpret_cast<const uint4*>(krow(tb, k1, 4 * h + t));
    const uint32_t xaa[4] = {xa0.x, xa0.y, xa0.z, xa0.w}, xab[4] = {xa1.x, xa1.y, xa1.z, xa1.w};
    const uint32_t xba[4] = {xb0.x, xb0.y, xb0.z, xb0.w}, xbb[4] = {xb1.x, xb1.y, xb1.z, xb1.w};
    sa[mi][0] = sa[mi][1] = sa[mi][2] = sa[mi][3] = 0.f;
    sb[mi][0] = sb[mi][1] = sb[mi][2] = sb[mi][3] = 0.f;
    #pragma unroll
    for (int r = 0; r < 4; r++) {
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      fp8x4_to_f16(xaa[r], a0, a2);
      fp8x4_to_f16(xab[r], a1, a3);
      fp8x4_to_f16(xba[r], b0, b2);
      fp8x4_to_f16(xbb[r], b1, b3);
      hmma(sa[mi], a0, a1, a2, a3, qb[r][0], qb[r][1]);
      hmma(sb[mi], b0, b1, b2, b3, qb[r][0], qb[r][1]);
    }
  }
  if (ma) {
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kp = pa0 + key_off + 16 * mi + g + ((e >> 1) << 3);
        if (kp < v0 || kp >= v1) sa[mi][e] = -INFINITY;
      }
  }
  if (mb || !hb) {
    #pragma unroll
    for (int mi = 0; mi < 2; mi++)
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const int kp = pb0 + key_off + 16 * mi + g + ((e >> 1) << 3);
        if (!hb || kp < v0 || kp >= v1) sb[mi][e] = -INFINITY;
      }
  }
  float mna[2], mnb[2];
  bool grow = false;
  #pragma unroll
  for (int c = 0; c < 2; c++) {
    float xa = fmaxf(fmaxf(sa[0][c], sa[0][c + 2]), fmaxf(sa[1][c], sa[1][c + 2]));
    float xb = fmaxf(fmaxf(sb[0][c], sb[0][c + 2]), fmaxf(sb[1][c], sb[1][c + 2]));
    xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 4)); xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 4));
    xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 8)); xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 8));
    xa = fmaxf(xa, __shfl_xor_sync(0xffffffffu, xa, 16)); xb = fmaxf(xb, __shfl_xor_sync(0xffffffffu, xb, 16));
    mna[c] = fmaxf(A.m[c], xa * cs);
    mnb[c] = fmaxf(B.m[c], xb * cs);
    grow |= (mna[c] > A.m[c]) || (mnb[c] > B.m[c]);
  }
  if (__any_sync(0xffffffffu, grow)) {
    #pragma unroll
    for (int c = 0; c < 2; c++) {
      const float aa = (mna[c] == -INFINITY) ? 1.f : ex2(A.m[c] - mna[c]);
      const float ab = (mnb[c] == -INFINITY) ? 1.f : ex2(B.m[c] - mnb[c]);
      A.l[c] *= aa; B.l[c] *= ab;
      #pragma unroll
      for (int dm = 0; dm < 4; dm++) {
        A.o[dm][c] *= aa; A.o[dm][c + 2] *= aa;
        B.o[dm][c] *= ab; B.o[dm][c + 2] *= ab;
      }
      A.m[c] = mna[c]; B.m[c] = mnb[c];
    }
  }
  const float na0 = (A.m[0] == -INFINITY) ? 0.f : OFFSET - A.m[0], na1 = (A.m[1] == -INFINITY) ? 0.f : OFFSET - A.m[1];
  const float nb0 = (B.m[0] == -INFINITY) ? 0.f : OFFSET - B.m[0], nb1 = (B.m[1] == -INFINITY) ? 0.f : OFFSET - B.m[1];
  #pragma unroll
  for (int mi = 0; mi < 2; mi++) {
    const float pa0_ = ex2(fmaf(sa[mi][0], cs, na0)), pa1_ = ex2(fmaf(sa[mi][1], cs, na1));
    const float pa2_ = ex2(fmaf(sa[mi][2], cs, na0)), pa3_ = ex2(fmaf(sa[mi][3], cs, na1));
    const float pb0_ = ex2(fmaf(sb[mi][0], cs, nb0)), pb1_ = ex2(fmaf(sb[mi][1], cs, nb1));
    const float pb2_ = ex2(fmaf(sb[mi][2], cs, nb0)), pb3_ = ex2(fmaf(sb[mi][3], cs, nb1));
    A.l[0] += pa0_ + pa2_; A.l[1] += pa1_ + pa3_;
    B.l[0] += pb0_ + pb2_; B.l[1] += pb1_ + pb3_;
    const uint32_t ea0 = movtrans(f16x2(pa0_, pa1_)), ea1 = movtrans(f16x2(pa2_, pa3_));
    const uint32_t eb0 = movtrans(f16x2(pb0_, pb1_)), eb1 = movtrans(f16x2(pb2_, pb3_));
    const int kb = key_off + 16 * mi + 2 * t;
    const int ch = 4 * h + (g >> 1), sub = (g & 1) << 3;
    const uint2 va0 = *reinterpret_cast<const uint2*>(vrow(ta, kb, ch) + sub), va1 = *reinterpret_cast<const uint2*>(vrow(ta, kb + 1, ch) + sub);
    const uint2 va2 = *reinterpret_cast<const uint2*>(vrow(ta, kb + 8, ch) + sub), va3 = *reinterpret_cast<const uint2*>(vrow(ta, kb + 9, ch) + sub);
    const uint2 vb0 = *reinterpret_cast<const uint2*>(vrow(tb, kb, ch) + sub), vb1 = *reinterpret_cast<const uint2*>(vrow(tb, kb + 1, ch) + sub);
    const uint2 vb2 = *reinterpret_cast<const uint2*>(vrow(tb, kb + 8, ch) + sub), vb3 = *reinterpret_cast<const uint2*>(vrow(tb, kb + 9, ch) + sub);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
      const uint32_t xa0 = hf ? va0.y : va0.x, xa1 = hf ? va1.y : va1.x, xa2 = hf ? va2.y : va2.x, xa3 = hf ? va3.y : va3.x;
      const uint32_t xb0 = hf ? vb0.y : vb0.x, xb1 = hf ? vb1.y : vb1.x, xb2 = hf ? vb2.y : vb2.x, xb3 = hf ? vb3.y : vb3.x;
      uint32_t r0, r1, r2, r3, u0, u1, u2, u3;
      fp8x4_to_f16(__byte_perm(xa0, xa1, 0x5140), r0, r1);
      fp8x4_to_f16(__byte_perm(xa2, xa3, 0x5140), r2, r3);
      fp8x4_to_f16(__byte_perm(xb0, xb1, 0x5140), u0, u1);
      fp8x4_to_f16(__byte_perm(xb2, xb3, 0x5140), u2, u3);
      hmma(A.o[2 * hf], r0, r1, r2, r3, ea0, ea1);
      hmma(B.o[2 * hf], u0, u1, u2, u3, eb0, eb1);
      fp8x4_to_f16(__byte_perm(xa0, xa1, 0x7362), r0, r1);
      fp8x4_to_f16(__byte_perm(xa2, xa3, 0x7362), r2, r3);
      fp8x4_to_f16(__byte_perm(xb0, xb1, 0x7362), u0, u1);
      fp8x4_to_f16(__byte_perm(xb2, xb3, 0x7362), u2, u3);
      hmma(A.o[2 * hf + 1], r0, r1, r2, r3, ea0, ea1);
      hmma(B.o[2 * hf + 1], u0, u1, u2, u3, eb0, eb1);
    }
  }
}

'''
s = s.replace(anchor, x2 + anchor)
# 2. use it in the p390 pair loop
old_calls = '''      const int pos0 = p0 + it * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      tile_l1(tiles + (it % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp >> 1), g, t);
      if (it + 1 < ntiles) {
        const int pos1 = pos0 + TILE;
        const bool need_mask1 = (pos1 + TILE > safe_hi) || (pos1 < safe_lo);
        tile_l1(tiles + ((it + 1) % STAGES) * TILE * 256, pos1, p0, p1, need_mask1, qb, a1b, cs, h, 32 * (warp >> 1), g, t);
      }'''
assert s.count(old_calls) == 1
new_calls = '''      const int pos0 = p0 + it * TILE, pos1 = pos0 + TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      const bool need_mask1 = (pos1 + TILE > safe_hi) || (pos1 < safe_lo);
      tile_l1x2(tiles + (it % STAGES) * TILE * 256, tiles + ((it + 1 < ntiles ? it + 1 : it) % STAGES) * TILE * 256, pos0, pos1, p0, p1,
                need_mask, need_mask1, it + 1 < ntiles, qb, a1, a1b, cs, h, 32 * (warp >> 1), g, t);'''
s = s.replace(old_calls, new_calls)
open(dst, "w").write(s)
print("wrote", dst)
