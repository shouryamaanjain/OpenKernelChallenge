# v292 = v276 + attn8q consumer loop with FA3-style overlap and no extra registers. Per iteration (own tiles it,
# it + 2): wait tile it + 2, commit Q.K^T(it + 2) then P.V(it) as separate groups, wait_group 1 (Q.K^T done), the
# front half of tile it + 2's softmax (V loads, mask, exponent patterns in place in sh) while P.V(it) still runs, then
# wait_group 0 and the back half (FP8 P, rescale, V^T store, slot release). Nothing stays in flight across the loop edge.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("""// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).""",
"""// softmax_h in two passes for the pipelined consumer: softmax_t leaves the f16 patterns of P' in sh (in place),
// softmax_p converts them to the e4m3 A fragments of P.V (once the previous P.V, which reads pp, has completed)
DEVI void softmax_t(uint32_t (&sh)[16], float (&R)[2], float cs8, uint32_t a8, float (&alpha)[2]) {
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
  const uint32_t c0 = f16x2(1720.f - rn0, 1720.f - rn0), c1 = f16x2(1720.f - rn1, 1720.f - rn1);
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    sh[2 * j] = hmax2u(hfma2u(sh[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    sh[2 * j + 1] = hmax2u(hfma2u(sh[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
}
DEVI void softmax_p(const uint32_t (&t)[16], uint32_t (&pp)[2][4]) {
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pp[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pp[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pp[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pp[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
}
DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory"); }
// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).""")
a = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
z = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA")
k = s[a:z]
i0 = k.index("    if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);\n    fence_async_smem();   // copies acquired through the barrier")
i1 = k.index("      sl = sl2;\n    }\n", i0) + len("      sl = sl2;\n    }\n")
new = r'''    if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);
    fence_async_smem();   // copies acquired through the barrier -> visible to the async proxy (wgmma reads K)
    issue_qk(par);
    wg_commit();
    wg_wait0();
    // masking starts at tile it_mask (full attention: keys past min(p1, s + 1) only appear from there on)
    const int lim = safe_hi - p0;
    const int it_mask = lim < 0 ? 0 : lim / TILE;
    // FA3-style overlap. front(): tile itn's V loads (V tile 64 keys x 64 dims of head h -> V^T, keys in the S
    // accumulator order), mask, exponent patterns in sh -- runs while the previous own tile's P.V is on the tensor
    // core; back(): FP8 P, rescale, V^T store, the slot's release -- only after that P.V completed.
    uint32_t tv[2][4];
    auto front = [&](int itn, int sln, float (&alpha)[2]) {
      const uint32_t sV = ring_u + sln * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads
      #pragma unroll
      for (int ui = 0; ui < 2; ui++)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
      fence_u16(sh);
      const int pos0 = p0 + ptile(itn) * TILE;
      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : itn >= it_mask) {   // masked keys -> f16 -inf
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (p.window == 0 || kp + 1 > s + j - p.window);
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
      }
      softmax_t(sh, R, cs8, a8, alpha);
    };
    auto back = [&](int sln, const float (&alpha)[2]) {
      softmax_p(sh, pr);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V reads them)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's K and V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sln);
    };
    int sl = par;   // ring slot of tile it (it % QS), kept incrementally
    if (par < ntiles) {
      float alpha[2];
      front(par, sl, alpha);
      back(sl, alpha);
    }
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2) {
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2
      const bool more = it + 2 < ntiles;
      if (more) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // tile it + 2's copies -> async proxy (Q.K^T reads K)
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      issue_qk(sl2);               // a Q.K^T past the last tile is a dummy
      wg_commit();                 // group: Q.K^T(it + 2)
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      wg_commit();                 // group: P.V(it)
      wg_wait1();                  // Q.K^T(it + 2) done; P.V(it) runs on
      fence_u16(sh);
      float alpha[2];
      if (more) front(it + 2, sl2, alpha);
      wg_wait0();                  // P.V(it) done: pr, o and V^T are free
      fence_f(o);
      fence_u4(pr[0]); fence_u4(pr[1]);
      if (more) back(sl2, alpha);
      sl = sl2;
    }
'''
k = k[:i0] + new + k[i1:]
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
