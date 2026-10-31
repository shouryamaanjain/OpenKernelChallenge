# p389: verify1 full (attn8g3 V1F) consumers: the softmax's serial chain (row max -> shuffles -> reference -> alpha) of the
# NEXT tile runs while this tile's P.V is in flight: Q.K^T(it+3) is committed as its own group before P.V(it), wait_group 1
# returns S(it+3), the chain runs, wait_group 0 retires P.V(it), then O is rescaled. The element pass stays in place.
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep('''// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).''',
'''// softmax_h split in two: the serial chain (row max, shuffles, new reference, alpha, offsets) and the element pass
DEVI void softmax_chain(const uint32_t (&sh)[16], float (&R)[2], float cs8, float (&alpha)[2], uint32_t& c0, uint32_t& c1) {
  uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
  uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
  a0 = hmax2u(hmax2u(a0, a1), hmax2u(a2, a3));
  b0 = hmax2u(hmax2u(b0, b1), hmax2u(b2, b3));
  uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 1));
  mm = hmax2u(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
  const float2 mf = __half22float2(*reinterpret_cast<const __half2*>(&mm));
  const float rn0 = fmaxf(R[0], ceilf(cs8 * mf.x)), rn1 = fmaxf(R[1], ceilf(cs8 * mf.y));
  alpha[0] = (rn0 == R[0]) ? 1.f : ex2((R[0] - rn0) * 0.125f);
  alpha[1] = (rn1 == R[1]) ? 1.f : ex2((R[1] - rn1) * 0.125f);
  R[0] = rn0; R[1] = rn1;
  c0 = f16x2(1720.f - rn0, 1720.f - rn0); c1 = f16x2(1720.f - rn1, 1720.f - rn1);
}
DEVI void softmax_elem(const uint32_t (&sh)[16], uint32_t a8, uint32_t c0, uint32_t c1, uint32_t (&pp)[2][4]) {
  uint32_t t[16];
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    t[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    t[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
}
DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory"); }
// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).''')

a0 = s.index("template <bool FULL, bool V1S = false, bool V1F = false>   // full attention / sliding windows compiled apart")
a1 = s.index("// ================================================================ lean verify1 sliding")
k = s[a0:a1]
old = '''    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order: loads'''
assert k.count(old) == 1
new = '''    if constexpr (V1F) {   // ---- the next tile's softmax chain overlaps this tile's P.V
      auto mask_tile = [&](int it) {
        const int pos0 = p0 + ptile(it) * TILE;
        if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {   // masked keys -> f16 -inf
          #pragma unroll
          for (int i = 0; i < 8; i++)
            #pragma unroll
            for (int r = 0; r < 2; r++) {
              const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
              const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 || kp > s + j - window);
              const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (window == 0 || kp + 1 > s + j - window);
              const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
              sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
            }
        }
      };
      issue_qk(w);
      wg_commit();
      wg_wait0();
      float alpha[2];
      uint32_t c0 = 0, c1 = 0;
      fence_u16(sh);
      if (w < ntiles) { mask_tile(w); softmax_chain(sh, R, cs8, alpha, c0, c1); }   // O is zero: no rescale
      #pragma unroll 1
      for (int it = w; it < ntiles; it += 3) {
        uint32_t tv[2][4];
        {
          const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;
          #pragma unroll
          for (int ui = 0; ui < 2; ui++)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                         : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 1024 * ui));
        }
        fence_u16(sh);
        softmax_elem(sh, a8, c0, c1, pr);
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                       :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
        fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V reads them)
        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3));
        issue_qk(it + 3);            // group 1: S of the next tile (a Q.K^T past the last tile is a dummy)
        wg_commit();
        fence_u4(pr[0]); fence_u4(pr[1]);
        fence_f(o);
        wg_fence();
        wgmma_n72(o, pr[0], dvt);    // group 2: P.V of this tile
        wgmma_n72(o, pr[1], dvt + 2);
        wg_commit();
        wg_wait1();                  // S(it + 3) ready, P.V(it) may still run
        fence_u16(sh);
        alpha[0] = alpha[1] = 1.f;
        if (it + 3 < ntiles) { mask_tile(it + 3); softmax_chain(sh, R, cs8, alpha, c0, c1); }
        wg_wait0();                  // P.V(it) retired: O may be rescaled
        fence_f(o);
        if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
          #pragma unroll
          for (int i = 0; i < 9; i++) {
            o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
            o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
          }
        }
        fence_u16(sh);
        fence_u4(pr[0]); fence_u4(pr[1]);
      }
    } else {
    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order: loads'''
k = k.replace(old, new)
old_end = '''      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)'''
assert k.count(old_end) == 1
k = k.replace(old_end, '''      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)''')
s = s[:a0] + k + s[a1:]
open(dst, "w").write(s)
print("wrote", dst)
