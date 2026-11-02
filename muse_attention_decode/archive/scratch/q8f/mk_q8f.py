# v513 = v499 + lean8s Q8F (VAR bit 4096 -> instance 4163): Q.K^T on FP8 m16n8k32 MMAs: e4m3 query rows (RMS norm + RoPE +
# sm_scale * qk_scale_factor * log2 e folded, k_scale applied to S after the MMA) and the gathered e4m3 key rows stored as they are
# (no f16 conversion), half the QK MMAs and half the ldmatrix bytes. Values / softmax / P.V unchanged.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
L8 = "__global__ void __launch_bounds__((VAR & 4) ? 2 * LV_NT : LV_NT, 1) lean8s_kernel(Params p) {"
def rep(old, new, cnt=1, region=None):
    global src
    if region:
        i0 = src.index(region); i1 = src.index("\n}\n", i0)
        seg = src[i0:i1]
        n = seg.count(old); assert n == cnt, (n, old[:90])
        src = src[:i0] + seg.replace(old, new) + src[i1:]
    else:
        n = src.count(old); assert n == cnt, (n, old[:90])
        src = src.replace(old, new)
# helpers
rep("DEVI uint32_t lv_h2ex2(uint32_t x) {", """DEVI uint32_t lv_sw8(int row, int chunk) { return (uint32_t)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }   // 64-byte e4m3 rows
DEVI void qmma8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t lv_h2ex2(uint32_t x) {""")
rep("  constexpr int NW = (VAR & 4) ? 16 : 8, NT = 32 * NW, KPW = 128 / NW, NI = KPW / 8, NKE = NW / 2, KC = 128 / NKE, NN2 = KC / 16;\n",
    "  constexpr int NW = (VAR & 4) ? 16 : 8, NT = 32 * NW, KPW = 128 / NW, NI = KPW / 8, NKE = NW / 2, KC = 128 / NKE, NN2 = KC / 16;\n"
    "  constexpr bool QF8 = (VAR & 4096) != 0 && NW == 8;   // e4m3 Q.K^T (Q8 / K8 tiles of 64-byte rows in the Q16 / K16 regions)\n", region=L8)
# step 3: queries
rep("""    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qk_scale * 1.4426950408889634f * ks;""",
    """    const float sc = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * p.qk_scale * 1.4426950408889634f * (QF8 ? 1.f : ks);""", region=L8)
rep("""    *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
  }""", """    if constexpr (QF8) {
      const uint2 w8 = make_uint2(e4m3x2(x[0], x[1]) | (e4m3x2(x[2], x[3]) << 16), e4m3x2(x[4], x[5]) | (e4m3x2(x[6], x[7]) << 16));
      *reinterpret_cast<uint2*>(Q16 + lv_sw8(qr, qd >> 4) + (qd & 8)) = w8;
    } else {
      *reinterpret_cast<uint4*>(Q16 + lv_swz(qr, qd >> 3)) = make_uint4(f16x2(x[0], x[1]), f16x2(x[2], x[3]), f16x2(x[4], x[5]), f16x2(x[6], x[7]));
    }
  }""", region=L8)
# new keys
rep("""    *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding""",
    """    if (QF8 && kind == 0) {
      *reinterpret_cast<uint2*>(K16 + lv_sw8(128 + tk, ch >> 1) + (ch & 1) * 8) = w;    // e4m3 key row
      if (ch < 4) *reinterpret_cast<uint4*>(K16 + lv_sw8(136 + tk, ch)) = make_uint4(0, 0, 0, 0);   // K8 padding rows 136..143
    } else {
      *reinterpret_cast<uint4*>((kind == 0 ? K16 : V16) + lv_swz(128 + tk, ch)) = hc;
    }
    if (!QF8 || tid >= 64) *reinterpret_cast<uint4*>((tid < 64 ? K16 : V16) + lv_swz(136 + ((tid >> 3) & 7), tid & 7)) = make_uint4(0, 0, 0, 0);   // padding""", region=L8)
# step 4: key tiles
rep("""  #pragma unroll
  for (int i = 0; i < NI; i++) {
    uint4 c0, c1;
    lv_f16chunks(kr[i], c0, c1);
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
    *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    lv_f16chunks(vr[i], c0, c1);""", """  #pragma unroll
  for (int i = 0; i < NI; i++) {
    uint4 c0, c1;
    if constexpr (QF8) {
      *reinterpret_cast<uint4*>(K16 + lv_sw8(gk0 + 8 * i, gc)) = kr[i];   // e4m3 as gathered
    } else {
      lv_f16chunks(kr[i], c0, c1);
      *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc)) = c0;
      *reinterpret_cast<uint4*>(K16 + lv_swz(gk0 + 8 * i, 2 * gc + 1)) = c1;
    }
    lv_f16chunks(vr[i], c0, c1);""", region=L8)
# step 5: QK
rep("""  uint32_t qa[4][4];
  #pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)), qa[c][0], qa[c][1], qa[c][2], qa[c][3]);
  float sc[5][4];
  #pragma unroll
  for (int n = 0; n < 5; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  {""", """  uint32_t qa[4][4];
  if constexpr (QF8) {
    #pragma unroll
    for (int c8 = 0; c8 < 2; c8++)
      lv_ldsm4(Q16u + lv_sw8(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c8 + (lane >> 4)), qa[c8][0], qa[c8][1], qa[c8][2], qa[c8][3]);
  } else {
  #pragma unroll
  for (int c = 0; c < 4; c++)
    lv_ldsm4(Q16u + lv_swz(16 * rg + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * c + (lane >> 4)), qa[c][0], qa[c][1], qa[c][2], qa[c][3]);
  }
  float sc[5][4];
  #pragma unroll
  for (int n = 0; n < 5; n++) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.f;
  if constexpr (QF8) {
    float sx[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    #pragma unroll
    for (int n2 = 0; n2 < NN2; n2++) {
      const int kr0 = kb + 16 * n2 + (lane & 7) + ((lane >> 4) << 3);
      #pragma unroll
      for (int c8 = 0; c8 < 2; c8++) {
        uint32_t b0, b1, b2, b3;
        lv_ldsm4(K16u + lv_sw8(kr0, 2 * c8 + ((lane >> 3) & 1)), b0, b1, b2, b3);
        const bool hi = (VAR & 1) && c8 == 1;
        qmma8(hi ? sx[2 * n2] : sc[2 * n2], qa[c8][0], qa[c8][1], qa[c8][2], qa[c8][3], b0, b1);
        qmma8(hi ? sx[2 * n2 + 1] : sc[2 * n2 + 1], qa[c8][0], qa[c8][1], qa[c8][2], qa[c8][3], b2, b3);
      }
    }
    #pragma unroll
    for (int n = 0; n < 2 * NN2; n++)
      #pragma unroll
      for (int e = 0; e < 4; e++) sc[n][e] = ((VAR & 1) ? sc[n][e] + sx[n][e] : sc[n][e]) * ks;
  } else {""", region=L8)
# close the else of the QF8 branch after the original QK block: find the original block end ("    if (VAR & 1) {...}\n  }\n  if (xn) {")
rep("""    if (VAR & 1) {
      #pragma unroll
      for (int n = 0; n < 2 * NN2; n++)
        #pragma unroll
        for (int e = 0; e < 4; e++) sc[n][e] += sx[n][e];
    }
  }
  if (xn) {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
    }
  }""", """    if (VAR & 1) {
      #pragma unroll
      for (int n = 0; n < 2 * NN2; n++)
        #pragma unroll
        for (int e = 0; e < 4; e++) sc[n][e] += sx[n][e];
    }
  }
  if (xn) {
    if constexpr (QF8) {
      #pragma unroll
      for (int c8 = 0; c8 < 2; c8++) {
        uint32_t b0, b1;
        lv_ldsm2(K16u + lv_sw8(128 + (lane & 7), 2 * c8 + ((lane >> 3) & 1)), b0, b1);
        qmma8(sc[4], qa[c8][0], qa[c8][1], qa[c8][2], qa[c8][3], b0, b1);
      }
      #pragma unroll
      for (int e = 0; e < 4; e++) sc[4][e] *= ks;
    } else {
    #pragma unroll
    for (int c = 0; c < 4; c++) {
      uint32_t b0, b1;
      lv_ldsm2(K16u + lv_swz(128 + (lane & 7), 2 * c + ((lane >> 3) & 1)), b0, b1);
      hmma(sc[4], qa[c][0], qa[c][1], qa[c][2], qa[c][3], b0, b1);
    }
    }
  }""", region=L8)
rep("""  auto kern = var == 131 ? lean8s_kernel<131> : var == 67 ? lean8s_kernel<67> :""",
    """  auto kern = var == 4163 ? lean8s_kernel<4163> : var == 131 ? lean8s_kernel<131> : var == 67 ? lean8s_kernel<67> :""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v513"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v513.py", "w").write(src)
print("ok", len(src))
