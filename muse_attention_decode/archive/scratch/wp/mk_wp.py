# v502 = v499 + lean8s VAR bit 1024 (WP): warp-private keys. Warp (rg, kq) loads the K rows of its key quarter's 32 slots straight into
# m16n8k16 B fragments (lane (g, t) = 16-byte chunk t of slot 32 kq + 8 n + g; dims permuted, Q16 stored in the same permutation),
# so no K16 tiles, no K conversion/stores/ldmatrix, and no CTA barrier waits for the gathered rows: the values' f16 tiles are stored
# after the softmax and the key quarter's two warps meet on a 64-thread named barrier before P.V.
import re, sys
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:120])
    src = src.replace(old, new)

rep("""  constexpr int NW = (VAR & 4) ? 16 : 8, NT = 32 * NW, KPW = 128 / NW, NI = KPW / 8, NKE = NW / 2, KC = 128 / NKE, NN2 = KC / 16;
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;""",
"""  constexpr int NW = (VAR & 4) ? 16 : 8, NT = 32 * NW, KPW = 128 / NW, NI = KPW / 8, NKE = NW / 2, KC = 128 / NKE, NN2 = KC / 16;
  constexpr bool WP = (VAR & 1024) != 0 && NW == 8;   // warp-private keys in B-fragment registers (see run_lean8s var 1091)
  asm volatile("" :: "l"(p.qkv), "l"(p.seq_lens), "l"(p.page_table), "l"(p.cache_loc), "l"(p.k_cache), "l"(p.v_cache),
               "l"(p.k_scale), "l"(p.v_scale), "l"(p.inv_freq), "l"(p.out));
  asm volatile("" :: "r"(p.Hq), "r"(p.Hkv), "r"(p.qkv_stride), "r"(p.max_pages), "f"(p.qk_scale));
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* K16 = smem;   // WP: only [8][64] e4m3 new keys (last CTA)""")

rep("""  const int gk0 = KPW * warp + (lane >> 2), gc = lane & 3;
  int ent[2];
  #pragma unroll
  for (int i = 0; i < NI; i++) { const int pos = kbase + gk0 + 8 * i; ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1; }""",
"""  const int gk0 = KPW * warp + (lane >> 2), gc = lane & 3;
  int ent[WP ? 4 : 2];   // WP: slots 32 kq + 8 n + g (n = 0..3) of the warp's key quarter; its value slots gk0 + 8 i are n = 2 rg + i
  #pragma unroll
  for (int i = 0; i < (WP ? 4 : NI); i++) {
    const int pos = kbase + (WP ? 32 * (warp >> 1) + 8 * i + (lane >> 2) : gk0 + 8 * i);
    ent[i] = pos >= 0 ? __ldg(ptab + pos) : -1;
  }""")

rep("""  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < NI; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }""",
"""  uint4 kr[WP ? 4 : 2], vr[2];
  if constexpr (WP) {
    #pragma unroll
    for (int n = 0; n < 4; n++) {
      if (ent[n] >= 0) kr[n] = lv_ldg128(p.k_cache + ((size_t)ent[n] * p.Hkv + kh) * 64 + 16 * gc);
      else kr[n] = make_uint4(0, 0, 0, 0);
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      const int e = ent[2 * (warp & 1) + i];
      if (e >= 0) vr[i] = lv_ldg128(p.v_cache + ((size_t)e * p.Hkv + kh) * 64 + 16 * gc);
      else vr[i] = make_uint4(0, 0, 0, 0);
    }
  } else {
    #pragma unroll
    for (int i = 0; i < NI; i++) {
      if (ent[i] >= 0) {
        kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
        vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      } else {
        kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
      }
    }
  }""")

rep("""    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
  }
  if (last && tid < 128) {   // ---- the block's new keys""",
"""    if constexpr (WP) {   // dims permuted like the key fragments: dim 16 t + 4 c + j -> column 16 c + 2 t + (j & 1) + 8 (j >> 1)
      #pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int d = qd + e, col = 16 * ((d >> 2) & 3) + 2 * (d >> 4) + (((d & 3) >> 1) << 3);
        *reinterpret_cast<uint32_t*>(Q16 + lv_swz(qr, col >> 3) + (col & 7) * 2) = f16x2(x[e], x[e + 1]);
      }
    } else {
      *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
    }
  }
  if (last && tid < 128) {   // ---- the block's new keys""")

rep("""    *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding
  }
  // ---- 4. the gathered rows as f16 tiles
  #pragma unroll
  for (int i = 0; i < NI; i++) {
    uint4 c0, c1;
    lv_f16chunks(kr[i], c0, c1);
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    lv_f16chunks(vr[i], c0, c1);
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
  }
  __syncthreads();
""",
"""    if (WP && kind == 0) *reinterpret_cast<uint2*>(K16 + tk * 64 + ch * 8) = w;   // e4m3, natural order (read as key fragments)
    else *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding
  }
  if constexpr (WP) {
    __syncthreads();   // queries and new rows only: no gathered row is waited for here
  } else {
    // ---- 4. the gathered rows as f16 tiles
    #pragma unroll
    for (int i = 0; i < NI; i++) {
      uint4 c0, c1;
      lv_f16chunks(kr[i], c0, c1);
      *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
      *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
      lv_f16chunks(vr[i], c0, c1);
      *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
      *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    }
    __syncthreads();
  }
""")

rep("""    float sx[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int n2 = 0; n2 < NN2; n2++) {
      const int kr0 = kb + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t b0, b1, b2, b3;
        lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
        const bool hi = (VAR & 1) && c >= 2;
        hmma(hi ? sx[2 * n2] : sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
        hmma(hi ? sx[2 * n2 + 1] : sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
      }
    }""",
"""    float sx[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if constexpr (WP) {   // key fragments from registers: k-step c = dims 16 t + 4 c .. + 3 of the lane's chunk
      #pragma unroll
      for (int n = 0; n < 4; n++) {
        uint32_t h[8];
        fp8x4_to_f16(kr[n].x, h[0], h[1]); fp8x4_to_f16(kr[n].y, h[2], h[3]);
        fp8x4_to_f16(kr[n].z, h[4], h[5]); fp8x4_to_f16(kr[n].w, h[6], h[7]);
        #pragma unroll
        for (int c = 0; c < 4; c++) {
          const bool hi = (VAR & 1) && c >= 2;
          hmma(hi ? sx[n] : sc[n], qa[c][0], qa[c][1], qa[c][2], qa[c][3], h[2 * c], h[2 * c + 1]);
        }
      }
    } else {
    #pragma unroll
    for (int n2 = 0; n2 < NN2; n2++) {
      const int kr0 = kb + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t b0, b1, b2, b3;
        lv_ldsm4(K16u + lv_swz(kr0, 2 * c + ((lane >> 3) & 1)), b0, b1, b2, b3);
        const bool hi = (VAR & 1) && c >= 2;
        hmma(hi ? sx[2 * n2] : sc[2 * n2], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
        hmma(hi ? sx[2 * n2 + 1] : sc[2 * n2 + 1], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b2, b3);
      }
    }
    }""")

rep("""  if (xn) {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
    }
  }""",
"""  if (xn) {
    if constexpr (WP) {
      const uint4 kn = *reinterpret_cast<const uint4*>(K16 + g * 64 + 16 * t);
      uint32_t h[8];
      fp8x4_to_f16(kn.x, h[0], h[1]); fp8x4_to_f16(kn.y, h[2], h[3]);
      fp8x4_to_f16(kn.z, h[4], h[5]); fp8x4_to_f16(kn.w, h[6], h[7]);
      #pragma unroll
      for (int c = 0; c < 4; c++) hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], h[2 * c], h[2 * c + 1]);
    } else {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
    }
    }
  }""")

rep("""  const float zA = mA == -INFINITY ? 0.f : mA, zB = mB == -INFINITY ? 0.f : mB;
  float o[8][4];""",
"""  const float zA = mA == -INFINITY ? 0.f : mA, zB = mB == -INFINITY ? 0.f : mB;
  if constexpr (WP) {   // the key quarter's values: this warp's gathered slots as f16 tiles, then its two warps meet
    #pragma unroll
    for (int i = 0; i < NI; i++) {
      uint4 c0, c1;
      lv_f16chunks(vr[i], c0, c1);
      *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
      *reinterpret_cast<uint4*>(V16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    }
    named_bar(3 + kq, 64);
  }
  float o[8][4];""")

rep("""  auto kern = var == 131 ? lean8s_kernel<131> : var == 67 ? lean8s_kernel<67> :""",
    """  auto kern = var == 1091 ? lean8s_kernel<1091> : var == 131 ? lean8s_kernel<131> : var == 67 ? lean8s_kernel<67> :""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v502"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v502.py", "w").write(src)
print("ok", len(src))
