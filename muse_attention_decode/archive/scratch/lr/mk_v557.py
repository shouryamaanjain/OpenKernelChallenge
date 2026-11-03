# v557 = v556 + DC (dynamic tile claims inside the CTA): attn8g3 / attn8ys consumer warpgroups claim their next tile from a
# shared counter (initial 3: tiles 0..2 static) instead of it + 3; the claim is written before the per-tile V^T named barrier
# and read after it; the slot is released at the V^T barrier, BEFORE waiting on the claimed tile (a late release could
# deadlock: a claimed tile GS3 ahead needs the very slot still held); slots / parities by division. Host bits 49 (G3_DC: V1F + FX
# C3 / C2) and 33 (YS_DC: attn8ys C3 / C2); defaults off.
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v556.py").read()

def cut(s, a, b):
    i = s.index(a); j = s.index(b, i)
    return i, j

def rep1(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:100])
    return t.replace(old, new)

# ---------------- attn8g3
g0, g1 = cut(s, "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false, bool LR = false, bool SP = false>",
             "template <int GSW_, int IDXN, bool ER = false")
g = s[g0:g1]
g = rep1(g, "bool F1 = false, bool LR = false, bool SP = false>", "bool F1 = false, bool LR = false, bool SP = false, bool DC = false>")
g = rep1(g, "  __shared__ __align__(8) uint64_t ent_bar;", "  __shared__ int s_dcq[4];   // DC: [0] claim counter, [1 + w] warpgroup w's next tile\n  __shared__ __align__(8) uint64_t ent_bar;")
g = rep1(g, "  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n",
            "  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n"
            "  static_assert(!(DC && (LR || F1 || SP)), \"DC instances: no LR / F1 / SP\");\n"
            "  if constexpr (DC) { if (tid == 0) s_dcq[0] = 3; }\n")
g = rep1(g, """    if constexpr (LR) asm volatile("" : "+r"(wlead_));
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""",
"""    if constexpr (LR || DC) asm volatile("" : "+r"(wlead_));
    int nx_ = w + 3;   // DC: the next tile this warpgroup claimed
    #pragma unroll 1
    for (int it = w; it < ntiles; it = (DC ? nx_ : it + 3)) {
      if constexpr (DC) { if (wlead_) s_dcq[1 + w] = atomicAdd(&s_dcq[0], 1); }   // claim; read after the V^T barrier""")
g = rep1(g, """      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      if constexpr (!LR) { if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3)); }""",
"""      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      if constexpr (DC) nx_ = *reinterpret_cast<volatile int*>(&s_dcq[1 + w]);
      if constexpr (!LR) { if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3)); }   // (DC: release BEFORE waiting on the claimed tile)""")
g = rep1(g, """      if constexpr (LR) issue_qk_lr(it + 3, F1, sl3_, ph3_); else issue_qk(it + 3, F1);
      wg_commit();
      if constexpr (LR) { if (wlead_) mbar_arrive(empty0 + 8 * sl_); }   // slot release after the wgmma issue""",
"""      if constexpr (DC) issue_qk(nx_, F1); else if constexpr (LR) issue_qk_lr(it + 3, F1, sl3_, ph3_); else issue_qk(it + 3, F1);
      wg_commit();
      if constexpr (LR) { if (wlead_) mbar_arrive(empty0 + 8 * sl_); }   // slot release after the wgmma issue""")
s = s[:g0] + g + s[g1:]

# ---------------- attn8ys
y0, y1 = cut(s, "template <int CC, bool LR = false, bool SP = false>   // cluster size; LR: late slot release + incremental slot / parity; SP: speculative softmax\n",
             "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups")
y = s[y0:y1]
y = rep1(y, "template <int CC, bool LR = false, bool SP = false>   // cluster size; LR: late slot release + incremental slot / parity; SP: speculative softmax\n",
            "template <int CC, bool LR = false, bool SP = false, bool DC = false>   // cluster size; LR: late slot release + incremental slot / parity; SP: speculative softmax; DC: dynamic tile claims\n")
i = y.index("  const int wtid = tid & 127;\n")
y = y[:i] + "  const int wtid = tid & 127;\n  static_assert(!(DC && (LR || SP)), \"DC instances: no LR / SP\");\n" + y[i + len("  const int wtid = tid & 127;\n"):]
# static shared + init next to the first __shared__ declaration of attn8ys
j = y.index("  __shared__ ")
y = y[:j] + "  __shared__ int s_dcq[4];   // DC: [0] claim counter, [1 + w] warpgroup w's next tile\n" + y[j:]
k = y.index("  const int wtid = tid & 127;\n")
y = y[:k] + "  if constexpr (DC) { if (threadIdx.x == 0) s_dcq[0] = 3; }\n" + y[k:]
y = rep1(y, """    if constexpr (LR) asm volatile("" : "+r"(wlead_));
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""",
"""    if constexpr (LR || DC) asm volatile("" : "+r"(wlead_));
    int nx_ = w + 3;   // DC: the next tile this warpgroup claimed
    #pragma unroll 1
    for (int it = w; it < ntiles; it = (DC ? nx_ : it + 3)) {
      if constexpr (DC) { if (wlead_) s_dcq[1 + w] = atomicAdd(&s_dcq[0], 1); }   // claim; read after the V^T barrier""")
y = rep1(y, """        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if constexpr (!LR) { if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW)); }""",
"""        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if constexpr (DC) nx_ = *reinterpret_cast<volatile int*>(&s_dcq[1 + w]);
        if constexpr (!LR) { if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW)); }   // (DC: release BEFORE waiting on the claimed tile)""")
y = rep1(y, """      if constexpr (LR) issue_qk_lr(it + 3, sl3_, ph3_); else issue_qk(it + 3);
      wg_commit();
      if constexpr (LR) { if (wlead_) mbar_arrive(empty0 + 8 * sl_); }   // slot release after the wgmma issue""",
"""      if constexpr (DC) issue_qk(nx_); else if constexpr (LR) issue_qk_lr(it + 3, sl3_, ph3_); else issue_qk(it + 3);
      wg_commit();
      if constexpr (LR) { if (wlead_) mbar_arrive(empty0 + 8 * sl_); }   // slot release after the wgmma issue""")
s = s[:y0] + y + s[y1:]

# ---------------- host
s = rep1(s, "    const bool ysp = (pt_prefetch >> 59) & 1;   // YS_SP\n",
            "    const bool ysp = (pt_prefetch >> 59) & 1;   // YS_SP\n    const bool ydc = (pt_prefetch >> 33) & 1;   // YS_DC\n")
s = rep1(s, "    auto ky = C == 3 ? (ylr ? (ysp ? attn8ys_kernel<3, true, true> : attn8ys_kernel<3, true>) : (ysp ? attn8ys_kernel<3, false, true> : attn8ys_kernel<3>))\n"
            "                     : (ylr ? (ysp ? attn8ys_kernel<2, true, true> : attn8ys_kernel<2, true>) : (ysp ? attn8ys_kernel<2, false, true> : attn8ys_kernel<2>));",
            "    auto ky = ydc ? (C == 3 ? attn8ys_kernel<3, false, false, true> : attn8ys_kernel<2, false, false, true>)\n"
            "            : (C == 3 ? (ylr ? (ysp ? attn8ys_kernel<3, true, true> : attn8ys_kernel<3, true>) : (ysp ? attn8ys_kernel<3, false, true> : attn8ys_kernel<3>))\n"
            "                      : (ylr ? (ysp ? attn8ys_kernel<2, true, true> : attn8ys_kernel<2, true>) : (ysp ? attn8ys_kernel<2, false, true> : attn8ys_kernel<2>)));")
s = rep1(s, "    const bool g3sp = (pt_prefetch >> 58) & 1;   // G3_SP: speculative softmax\n",
            "    const bool g3sp = (pt_prefetch >> 58) & 1;   // G3_SP: speculative softmax\n    const bool g3dc = (pt_prefetch >> 49) & 1;   // G3_DC: dynamic tile claims\n")
for c in ("3", "2"):
    old = f"(g3lr ? (g3sp ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true, true> : attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true>)"
    s = rep1(s, old, f"(g3dc ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, false, false, true> : " + old)
    # close the extra parenthesis after this branch's alternative
    old2 = f" : (g3sp ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, false, true> : attn8g3_kernel<false, false, false, {c}, true>))"
    s = rep1(s, old2, old2 + ")")
old = "(g3lr ? (g3sp ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, true> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true>)"
s = rep1(s, old, "(g3dc ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, false, false, true> : " + old)
old2 = " : (g3sp ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, false, true> : attn8g3_kernel<true, false, true>))"
s = rep1(s, old2, old2 + ")")

# ---------------- python
s = rep1(s, "YS_SP = False            # attn8ys speculative softmax (bit 59)\n",
            "YS_SP = False            # attn8ys speculative softmax (bit 59)\n"
            "G3_DC = False            # attn8g3 dynamic tile claims inside the CTA (bit 49; implies the late release, no LR / SP) for G3_DC_SHAPES\n"
            "G3_DC_SHAPES = ((1, 0), (16, 1), (32, 1))\n"
            "YS_DC = False            # attn8ys dynamic tile claims (bit 33; no LR / SP)\n")
s = rep1(s, "                  | ((1 << 59) if (YS_SP and length == 8 and cfg[\"window\"]) else 0)\n",
            "                  | ((1 << 59) if (YS_SP and length == 8 and cfg[\"window\"]) else 0)\n"
            "                  | ((1 << 49) if (G3_DC and length == 8 and (cfg[\"window\"] or headf) and G3 and (batch, 1 if cfg[\"window\"] else 0) in G3_DC_SHAPES) else 0)\n"
            "                  | ((1 << 33) if (YS_DC and length == 8 and cfg[\"window\"]) else 0)\n")
s = rep1(s, '"muse_attn_v556"', '"muse_attn_v557"')
open(D + "sub_v557.py", "w").write(s)
print("ok", len(s))
