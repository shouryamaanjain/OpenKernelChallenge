# v555 = v554 + SP (speculative softmax: softmax_h_spec / softmax_w_spec) as template options of attn8g3 (host bit 58: verify1
# full V1F + verify16/32 sliding FX) and attn8ys (host bit 59: verify16 sliding), independent of LR (bits 53 / 54).
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v554.py").read()

def cut(s, a, b):
    i = s.index(a); j = s.index(b, i)
    return i, j

def rep1(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)

# ---------------- softmax_w_spec after softmax_w
anchor = "template <int GSW_, int IDXN, bool ER = false, bool F1Y = false, int CC = 4, bool TLBW = false>"
spec_w = r'''// speculative softmax_w (128-key tiles): P' at the current reference unless a score of the warp exceeds it by 6 eighths
DEVI bool softmax_w_spec(const uint32_t (&sh)[32], float (&R)[2], float cs8, float ics8, uint32_t a8, uint32_t (&pp)[4][4], float (&alpha)[2]) {
  uint32_t a0 = hmax2u(sh[0], sh[2]), a1 = hmax2u(sh[4], sh[6]), a2 = hmax2u(sh[8], sh[10]), a3 = hmax2u(sh[12], sh[14]);
  uint32_t a4 = hmax2u(sh[16], sh[18]), a5 = hmax2u(sh[20], sh[22]), a6 = hmax2u(sh[24], sh[26]), a7 = hmax2u(sh[28], sh[30]);
  uint32_t b0 = hmax2u(sh[1], sh[3]), b1 = hmax2u(sh[5], sh[7]), b2 = hmax2u(sh[9], sh[11]), b3 = hmax2u(sh[13], sh[15]);
  uint32_t b4 = hmax2u(sh[17], sh[19]), b5 = hmax2u(sh[21], sh[23]), b6 = hmax2u(sh[25], sh[27]), b7 = hmax2u(sh[29], sh[31]);
  a0 = hmax2u(hmax2u(hmax2u(a0, a1), hmax2u(a2, a3)), hmax2u(hmax2u(a4, a5), hmax2u(a6, a7)));
  b0 = hmax2u(hmax2u(hmax2u(b0, b1), hmax2u(b2, b3)), hmax2u(hmax2u(b4, b5), hmax2u(b6, b7)));
  const uint32_t mm = hmax2u(__byte_perm(a0, b0, 0x5410), __byte_perm(a0, b0, 0x7632));   // this thread's (row g, row g + 8) max
  const uint32_t th = f16x2((R[0] + 6.f) * ics8, (R[1] + 6.f) * ics8);
  uint32_t gt;
  asm("set.gt.u32.f16x2 %0, %1, %2;\n" : "=r"(gt) : "r"(mm), "r"(th));
  if (__any_sync(0xffffffffu, gt != 0u)) { softmax_w(sh, R, cs8, a8, pp, alpha); return true; }
  alpha[0] = 1.f; alpha[1] = 1.f;
  const uint32_t c0 = f16x2(1720.f - R[0], 1720.f - R[0]), c1 = f16x2(1720.f - R[1], 1720.f - R[1]);
  #pragma unroll
  for (int hk = 0; hk < 2; hk++) {
    uint32_t tt[16];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      tt[2 * j] = hmax2u(hfma2u(sh[16 * hk + 2 * j], a8, c0), 0x66006600u) * 128u + 0xffcd0000u;
      tt[2 * j + 1] = hmax2u(hfma2u(sh[16 * hk + 2 * j + 1], a8, c1), 0x66006600u) * 128u + 0xffcd0000u;
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      pp[2 * hk + kk][0] = cvt_e4m3x4_f16x2(tt[8 * kk], tt[8 * kk + 2]);
      pp[2 * hk + kk][1] = cvt_e4m3x4_f16x2(tt[8 * kk + 1], tt[8 * kk + 3]);
      pp[2 * hk + kk][2] = cvt_e4m3x4_f16x2(tt[8 * kk + 4], tt[8 * kk + 6]);
      pp[2 * hk + kk][3] = cvt_e4m3x4_f16x2(tt[8 * kk + 5], tt[8 * kk + 7]);
    }
  }
  return false;
}

'''
s = rep1(s, anchor, spec_w + anchor)

# ---------------- attn8g3
g0, g1 = cut(s, "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false, bool LR = false>",
             "template <int GSW_, int IDXN, bool ER = false")
g = s[g0:g1]
g = rep1(g, "bool F1 = false, bool LR = false>", "bool F1 = false, bool LR = false, bool SP = false>")
g = rep1(g, """      float alpha[2];
      softmax_h(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {""",
"""      float alpha[2];
      bool slow_ = true;
      if constexpr (SP) slow_ = softmax_h_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_h(sh, R, cs8, a8, pr, alpha);
      if (slow_ && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {""")
s = s[:g0] + g + s[g1:]

# ---------------- attn8ys
y0, y1 = cut(s, "template <int CC, bool LR = false>   // cluster size; LR: late slot release + incremental slot / parity\n",
             "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups")
y = s[y0:y1]
y = rep1(y, "template <int CC, bool LR = false>   // cluster size; LR: late slot release + incremental slot / parity\n",
            "template <int CC, bool LR = false, bool SP = false>   // cluster size; LR: late slot release + incremental slot / parity; SP: speculative softmax\n")
y = rep1(y, """      float alpha[2];
      softmax_w(sh, R, cs8, a8, pr, alpha);
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {""",
"""      float alpha[2];
      bool slow_ = true;
      if constexpr (SP) slow_ = softmax_w_spec(sh, R, cs8, 1.f / cs8, a8, pr, alpha); else softmax_w(sh, R, cs8, a8, pr, alpha);
      if (slow_ && __any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {""")
s = s[:y0] + y + s[y1:]

# ---------------- host dispatch
s = rep1(s, "    auto ky = C == 3 ? (ylr ? attn8ys_kernel<3, true> : attn8ys_kernel<3>) : (ylr ? attn8ys_kernel<2, true> : attn8ys_kernel<2>);",
            "    const bool ysp = (pt_prefetch >> 59) & 1;   // YS_SP\n"
            "    auto ky = C == 3 ? (ylr ? (ysp ? attn8ys_kernel<3, true, true> : attn8ys_kernel<3, true>) : (ysp ? attn8ys_kernel<3, false, true> : attn8ys_kernel<3>))\n"
            "                     : (ylr ? (ysp ? attn8ys_kernel<2, true, true> : attn8ys_kernel<2, true>) : (ysp ? attn8ys_kernel<2, false, true> : attn8ys_kernel<2>));")
s = rep1(s, "    const bool g3lr = (pt_prefetch >> 53) & 1;   // G3_LR: late slot release + incremental slot / parity\n",
            "    const bool g3lr = (pt_prefetch >> 53) & 1;   // G3_LR: late slot release + incremental slot / parity\n"
            "    const bool g3sp = (pt_prefetch >> 58) & 1;   // G3_SP: speculative softmax\n")
for c in ("3", "2"):
    s = rep1(s, f"(g3lr ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>)",
                f"(g3lr ? (g3sp ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true, true> : attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true>)"
                f" : (g3sp ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>))")
s = rep1(s, "(g3lr ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true> : attn8g3_kernel<true, false, true>)",
            "(g3lr ? (g3sp ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, true> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true>)"
            " : (g3sp ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, false, true> : attn8g3_kernel<true, false, true>))")

# ---------------- python flags
s = rep1(s, "YS_LR = True             # attn8ys (verify16 sliding): the same (bit 54)\n",
            "YS_LR = True             # attn8ys (verify16 sliding): the same (bit 54)\n"
            "G3_SP = False            # attn8g3 speculative softmax (bit 58) for G3_SP_SHAPES\n"
            "G3_SP_SHAPES = ((16, 1), (32, 1))   # (batch, sliding) shapes that take G3_SP (v536: verify1 full lost with it)\n"
            "YS_SP = False            # attn8ys speculative softmax (bit 59)\n")
s = rep1(s, "                  | ((1 << 54) if (YS_LR and length == 8 and cfg[\"window\"]) else 0)\n",
            "                  | ((1 << 54) if (YS_LR and length == 8 and cfg[\"window\"]) else 0)\n"
            "                  | ((1 << 58) if (G3_SP and length == 8 and (cfg[\"window\"] or headf) and G3 and (batch, 1 if cfg[\"window\"] else 0) in G3_SP_SHAPES) else 0)\n"
            "                  | ((1 << 59) if (YS_SP and length == 8 and cfg[\"window\"]) else 0)\n")
s = rep1(s, '"muse_attn_v554"', '"muse_attn_v555"')
open(D + "sub_v555.py", "w").write(s)
print("ok", len(s))
