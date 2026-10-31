# p387: verify1 full (attn8g3 V1F) consumers take their tiles two at a time (tiles ta, ta + 3: the same tiles as before,
# per warpgroup w = w, w + 3, ...): one max/shuffle/alpha chain, one V^T barrier, one commit/wait per two tiles (two V^T
# buffers per warpgroup); the per-iteration fixed costs (~40% of a 64-key iteration) are paid once per 128 keys.
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')

def rep(old, new, cnt=1, within=None):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)

# 1. softmax over two tiles under one reference
rep('''// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).''',
'''// Two 64-key tiles of the same rows (sa, sb) under one reference: one max pass (one shuffle pair), one alpha.
DEVI void softmax_h2(const uint32_t (&sa)[16], const uint32_t (&sb)[16], float (&R)[2], float cs8, uint32_t a8,
                     uint32_t (&pa)[2][4], uint32_t (&pb)[2][4], float (&alpha)[2]) {
  uint32_t a0 = hmax2u(hmax2u(sa[0], sa[2]), hmax2u(sb[0], sb[2])), a1 = hmax2u(hmax2u(sa[4], sa[6]), hmax2u(sb[4], sb[6]));
  uint32_t a2 = hmax2u(hmax2u(sa[8], sa[10]), hmax2u(sb[8], sb[10])), a3 = hmax2u(hmax2u(sa[12], sa[14]), hmax2u(sb[12], sb[14]));
  uint32_t b0 = hmax2u(hmax2u(sa[1], sa[3]), hmax2u(sb[1], sb[3])), b1 = hmax2u(hmax2u(sa[5], sa[7]), hmax2u(sb[5], sb[7]));
  uint32_t b2 = hmax2u(hmax2u(sa[9], sa[11]), hmax2u(sb[9], sb[11])), b3 = hmax2u(hmax2u(sa[13], sa[15]), hmax2u(sb[13], sb[15]));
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
  uint32_t t[16];
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    t[2 * j] = hmax2u(hfma2u(sa[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    t[2 * j + 1] = hmax2u(hfma2u(sa[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pa[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pa[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pa[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pa[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
  #pragma unroll
  for (int j = 0; j < 8; j++) {
    t[2 * j] = hmax2u(hfma2u(sb[2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
    t[2 * j + 1] = hmax2u(hfma2u(sb[2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
  }
  #pragma unroll
  for (int kk = 0; kk < 2; kk++) {
    pb[kk][0] = cvt_e4m3x4_f16x2(t[8 * kk], t[8 * kk + 2]);
    pb[kk][1] = cvt_e4m3x4_f16x2(t[8 * kk + 1], t[8 * kk + 3]);
    pb[kk][2] = cvt_e4m3x4_f16x2(t[8 * kk + 4], t[8 * kk + 6]);
    pb[kk][3] = cvt_e4m3x4_f16x2(t[8 * kk + 5], t[8 * kk + 7]);
  }
}
// MN-major, 128B swizzle (16 B chunk ^= row & 7), 8-row groups 1024 B apart (B operand of f16 P.V).''')

# 2. two V^T buffers per consumer warpgroup in the V1F instance
rep('''  uint8_t* vtp = ring + GS3 * G3SLOT;                                    // [3][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 3 * H_VT);                    // [2*GS3][64]: token tk at 2*(tk&31) + (tk>>5)''',
'''  uint8_t* vtp = ring + GS3 * G3SLOT;                                    // [3 or 6][72][64] e4m3 V^T + ones rows, per consumer
  constexpr int NVT3 = V1F ? 6 : 3;                                      // V1F: two buffers per consumer (tile pairs)
  int* idxr = reinterpret_cast<int*>(vtp + NVT3 * H_VT);                 // [2*GS3][64]: token tk at 2*(tk&31) + (tk>>5)''')
rep('''  for (int k = tid; k < 3 * 32; k += 512)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);''',
'''  for (int k = tid; k < NVT3 * 32; k += 512)   // V^T rows 64..71: e4m3 ones (row sums of P)
    reinterpret_cast<uint4*>(vtp + (k >> 5) * H_VT + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);''')

# 3. host: the V1F instance's extra V^T buffers
rep('''    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0 && (chunk + TILE - 1) / TILE <= 2 * G3S_FULL) k3 = attn8g3_kernel<true, false, true>;   // verify1 full
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);''',
'''    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0 && (chunk + TILE - 1) / TILE <= 2 * G3S_FULL) k3 = attn8g3_kernel<true, false, true>;   // verify1 full
    if (k3 == attn8g3_kernel<true, false, true>) cfg.dynamicSmemBytes = smem3 + 3 * H_VT;   // two V^T buffers per consumer
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes);''')

# 4. the consumer loop: tile pairs for V1F
old_loop = '''    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order: loads'''
a0 = s.index("template <bool FULL, bool V1S = false, bool V1F = false>   // full attention / sliding windows compiled apart")
a1 = s.index("// ================================================================ lean verify1 sliding")
assert s[a0:a1].count(old_loop) == 1
new_loop = '''    if constexpr (V1F) {   // ---- tile pairs (ta, ta + 3): the same tiles per warpgroup, two per iteration
      static_assert(!PQ, "V1F tile pairs: single query plane");
      const uint32_t vtw2a = smem_u32(vtp) + (2 * w) * H_VT, vtw2b = vtw2a + H_VT;
      const uint64_t dvta = desc_sw64(vtw2a), dvtb = desc_sw64(vtw2b);
      uint32_t sa[16], sb[16];
      uint32_t pa[2][4], pb[2][4];
      auto issue_qk2 = [&](int ta) {   // a Q.K^T past the last tile is a dummy (its S is never used)
        if (ta < ntiles) mbar_wait_cta(full0 + 8 * (ta % GS3), (ta / GS3) & 1);
        if (ta + 3 < ntiles) mbar_wait_cta(full0 + 8 * ((ta + 3) % GS3), ((ta + 3) / GS3) & 1);
        fence_async_smem();
        const uint64_t dka = desc_sw64(ring_u + (ta % GS3) * G3SLOT), dkb = desc_sw64(ring_u + ((ta + 3) % GS3) * G3SLOT);
        fence_u16(sa); fence_u16(sb);
        wg_fence();
        wgmma_ss_n64h(sa, dq, dka, 0);
        wgmma_ss_n64h(sa, dq + 2, dka + 2, 1);
        wgmma_ss_n64h(sb, dq, dkb, 0);
        wgmma_ss_n64h(sb, dq + 2, dkb + 2, 1);
      };
      issue_qk2(w);
      wg_commit();
      wg_wait0();
      #pragma unroll 1
      for (int ta = w; ta < ntiles; ta += 6) {
        const int tb = ta + 3;
        const bool hb = tb < ntiles;
        uint32_t tva[2][4], tvb[2][4];
        {
          const uint32_t sVa = ring_u + (ta % GS3) * G3SLOT + H_KT, sVb = ring_u + (tb % GS3) * G3SLOT + H_KT;
          #pragma unroll
          for (int ui = 0; ui < 2; ui++) {
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                         : "=r"(tva[ui][0]), "=r"(tva[ui][1]), "=r"(tva[ui][2]), "=r"(tva[ui][3]) : "r"(sVa + ldo0 + 1024 * ui));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                         : "=r"(tvb[ui][0]), "=r"(tvb[ui][1]), "=r"(tvb[ui][2]), "=r"(tvb[ui][3]) : "r"(sVb + ldo0 + 1024 * ui));
          }
        }
        fence_u16(sa); fence_u16(sb);
        auto mask_tile = [&](uint32_t (&sh_)[16], int it) {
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
                sh_[2 * i + r] = (sh_[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
              }
          }
        };
        mask_tile(sa, ta);
        if (hb) mask_tile(sb, tb);
        else {
          #pragma unroll
          for (int i = 0; i < 16; i++) sb[i] = 0xfc00fc00u;   // no tile: P = 0
        }
        float alpha[2];
        softmax_h2(sa, sb, R, cs8, a8, pa, pb, alpha);
        if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
          #pragma unroll
          for (int i = 0; i < 9; i++) {
            o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
            o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
          }
        }
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tva[ui][0], tva[ui][1], 0x6420), o0 = __byte_perm(tva[ui][0], tva[ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tva[ui][2], tva[ui][3], 0x6420), o1 = __byte_perm(tva[ui][2], tva[ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                       :: "r"(vtw2a + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
          uint32_t f0 = __byte_perm(tvb[ui][0], tvb[ui][1], 0x6420), g0 = __byte_perm(tvb[ui][0], tvb[ui][1], 0x7531);
          uint32_t f1 = __byte_perm(tvb[ui][2], tvb[ui][3], 0x6420), g1 = __byte_perm(tvb[ui][2], tvb[ui][3], 0x7531);
          if (!hb) f0 = g0 = f1 = g1 = 0u;   // no tile: finite zeros (P = 0 must not meet stale NaN patterns)
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                       :: "r"(vtw2b + (sto0 ^ (16 * ui))), "r"(f0), "r"(g0), "r"(f1), "r"(g1) : "memory");
        }
        fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V reads them)
        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slots' reads done
        if (wtid == 0) {
          mbar_arrive(empty0 + 8 * (ta % GS3));
          if (hb) mbar_arrive(empty0 + 8 * (tb % GS3));
        }
        fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
        fence_f(o);
        wg_fence();
        wgmma_n72(o, pa[0], dvta);
        wgmma_n72(o, pa[1], dvta + 2);
        wgmma_n72(o, pb[0], dvtb);
        wgmma_n72(o, pb[1], dvtb + 2);
        issue_qk2(ta + 6);
        wg_commit();
        wg_wait0();
        fence_f(o);
        fence_u16(sa); fence_u16(sb);
        fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
      }
    } else {
    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      // V tile (64 keys x 64 dims) -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order: loads'''
k = s[a0:a1].replace(old_loop, new_loop)
# close the else after the original loop
old_end = '''      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)
    // ---- 4c. the three partials meet in the (free) ring'''
assert k.count(old_end) == 1, k.count(old_end)
k = k.replace(old_end, '''      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }
    }
    float m[2] = {R[0] * 0.125f, R[1] * 0.125f};   // the rows' references in log2 units (finite; empty rows have l = 0)
    // ---- 4c. the three partials meet in the (free) ring''')
s = s[:a0] + k + s[a1:]
open(dst, "w").write(s)
print("wrote", dst)
