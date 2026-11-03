# v554 = v553 + LR (late ring-slot release after the wgmma commit + incremental slot / parity) in attn8g3 (template LR, host
# bit 53: verify1 full V1F + verify16/32 sliding FX instances) and attn8ys (template LR, host bit 54: verify16 sliding).
import re
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v553.py").read()

def cut(s, a, b):
    i = s.index(a); j = s.index(b, i)
    return i, j

def rep1(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:80])
    return t.replace(old, new)

# ---------------- attn8g3
g0, g1 = cut(s, "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false>",
             "template <int GSW_, int IDXN, bool ER = false")
g = s[g0:g1]
g = rep1(g, "bool PM3 = false, bool F1 = false>", "bool PM3 = false, bool F1 = false, bool LR = false>")
g = rep1(g, """    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""",
"""    issue_qk(w, false);
    wg_commit();
    wg_wait0();
    int sl_ = w, sl3_ = w + 3, ph3_ = 0;   // LR: it % GS3, (it + 3) % GS3, ((it + 3) / GS3) & 1 (w + 3 < GS3)
    uint32_t wlead_ = wtid == 0 ? 1u : 0u;
    if constexpr (LR) asm volatile("" : "+r"(wlead_));
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""")
g = rep1(g, "const uint32_t sV = ring_u + (it % GS3) * G3SLOT + H_KT;", "const uint32_t sV = ring_u + (LR ? sl_ : it % GS3) * G3SLOT + H_KT;")
g = rep1(g, "if (F1 && it + 3 < ntiles) mbar_wait_cta(full0 + 8 * ((it + 3) % GS3), ((it + 3) / GS3) & 1);",
            "if (F1 && it + 3 < ntiles) mbar_wait_cta(full0 + 8 * (LR ? sl3_ : (it + 3) % GS3), LR ? ph3_ : ((it + 3) / GS3) & 1);")
g = rep1(g, """      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3));
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(it + 3, F1);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
    }""",
"""      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
      if constexpr (!LR) { if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GS3)); }
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      if constexpr (LR) issue_qk_lr(it + 3, F1, sl3_, ph3_); else issue_qk(it + 3, F1);
      wg_commit();
      if constexpr (LR) { if (wlead_) mbar_arrive(empty0 + 8 * sl_); }   // slot release after the wgmma issue
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      if constexpr (LR) { sl_ = sl3_; const int n3_ = sl3_ + 3; ph3_ ^= n3_ >= GS3 ? 1 : 0; sl3_ = n3_ >= GS3 ? n3_ - GS3 : n3_; }
    }""")
# issue_qk_lr: issue_qk with the slot / parity given
i0 = g.index("    auto issue_qk = [&](int it, bool waited) {")
i1 = g.index("    };\n", i0) + len("    };\n")
qk = g[i0:i1]
assert qk.count("(it % GS3)") == 2 and qk.count("(it / GS3) & 1") == 1, qk
qk2 = qk.replace("auto issue_qk = [&](int it, bool waited) {", "auto issue_qk_lr = [&](int it, bool waited, int sl, int ph) {")
qk2 = qk2.replace("mbar_wait_cta(full0 + 8 * (it % GS3), (it / GS3) & 1)", "mbar_wait_cta(full0 + 8 * sl, (uint32_t)ph)")
qk2 = qk2.replace("desc_sw64(ring_u + (it % GS3) * G3SLOT)", "desc_sw64(ring_u + sl * G3SLOT)")
assert "GS3" not in qk2.replace("G3SLOT", ""), qk2
g = g[:i1] + qk2 + g[i1:]
s = s[:g0] + g + s[g1:]

# ---------------- attn8ys
y0, y1 = cut(s, "template <int CC>   // cluster size\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel(Params p, int chunk) {",
             "template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false>   // attn8g3 with four consumer warpgroups")
y = s[y0:y1]
y = rep1(y, "template <int CC>   // cluster size\n", "template <int CC, bool LR = false>   // cluster size; LR: late slot release + incremental slot / parity\n")
i0 = y.index("    auto issue_qk = [&](int it) {")
i1 = y.index("    };\n", i0) + len("    };\n")
qk = y[i0:i1]
assert qk.count("(it % GSW)") == 2 and qk.count("(it / GSW) & 1") == 1, qk
qk2 = qk.replace("auto issue_qk = [&](int it) {", "auto issue_qk_lr = [&](int it, int sl, int ph) {")
qk2 = qk2.replace("mbar_wait_cta(full0 + 8 * (it % GSW), (it / GSW) & 1)", "mbar_wait_cta(full0 + 8 * sl, (uint32_t)ph)")
qk2 = qk2.replace("desc_sw64(ring_u + (it % GSW) * GWSLOT)", "desc_sw64(ring_u + sl * GWSLOT)")
assert "GSW" not in qk2, qk2
y = y[:i1] + qk2 + y[i1:]
y = rep1(y, """    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      const uint32_t sV = ring_u + (it % GSW) * GWSLOT + TW * 64;""",
"""    issue_qk(w);
    wg_commit();
    wg_wait0();
    int sl_ = w, sl3_ = w + 3, ph3_ = 0;   // LR: it % GSW, (it + 3) % GSW, ((it + 3) / GSW) & 1 (w + 3 < GSW)
    uint32_t wlead_ = wtid == 0 ? 1u : 0u;
    if constexpr (LR) asm volatile("" : "+r"(wlead_));
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {
      const uint32_t sV = ring_u + (LR ? sl_ : it % GSW) * GWSLOT + TW * 64;""")
y = rep1(y, """        vt_half(1);
        fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V)
        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW));
      }""",
"""        vt_half(1);
        fence_async_smem();          // this warpgroup's V^T stores -> async proxy (P.V)
        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's reads done
        if constexpr (!LR) { if (wtid == 0) mbar_arrive(empty0 + 8 * (it % GSW)); }
      }""")
y = rep1(y, """      issue_qk(it + 3);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u32a(sh);
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
    }""",
"""      if constexpr (LR) issue_qk_lr(it + 3, sl3_, ph3_); else issue_qk(it + 3);
      wg_commit();
      if constexpr (LR) { if (wlead_) mbar_arrive(empty0 + 8 * sl_); }   // slot release after the wgmma issue
      wg_wait0();
      fence_f(o);
      fence_u32a(sh);
      fence_u4(pr[0]); fence_u4(pr[1]); fence_u4(pr[2]); fence_u4(pr[3]);
      if constexpr (LR) { sl_ = sl3_; const int n3_ = sl3_ + 3; ph3_ ^= n3_ >= GSW ? 1 : 0; sl3_ = n3_ >= GSW ? n3_ - GSW : n3_; }
    }""")
s = s[:y0] + y + s[y1:]

# ---------------- host dispatch
s = rep1(s, "    auto ky = C == 3 ? attn8ys_kernel<3> : attn8ys_kernel<2>;",
            "    const bool ylr = (pt_prefetch >> 54) & 1;   // YS_LR\n    auto ky = C == 3 ? (ylr ? attn8ys_kernel<3, true> : attn8ys_kernel<3>) : (ylr ? attn8ys_kernel<2, true> : attn8ys_kernel<2>);")
s = rep1(s, "    const bool f1 = (pt_prefetch >> 45) & 1;   // G3_F1: one proxy fence per consumer iteration\n",
            "    const bool f1 = (pt_prefetch >> 45) & 1;   // G3_F1: one proxy fence per consumer iteration\n    const bool g3lr = (pt_prefetch >> 53) & 1;   // G3_LR: late slot release + incremental slot / parity\n")
s = rep1(s, "(f1 ? attn8g3_kernel<false, false, false, 3, true, false, false, false, true> : attn8g3_kernel<false, false, false, 3, true>)",
            "(f1 ? attn8g3_kernel<false, false, false, 3, true, false, false, false, true> : (g3lr ? attn8g3_kernel<false, false, false, 3, true, false, false, false, false, true> : attn8g3_kernel<false, false, false, 3, true>))")
s = rep1(s, "(f1 ? attn8g3_kernel<false, false, false, 2, true, false, false, false, true> : attn8g3_kernel<false, false, false, 2, true>)",
            "(f1 ? attn8g3_kernel<false, false, false, 2, true, false, false, false, true> : (g3lr ? attn8g3_kernel<false, false, false, 2, true, false, false, false, false, true> : attn8g3_kernel<false, false, false, 2, true>))")
s = rep1(s, "(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : attn8g3_kernel<true, false, true>)",
            "(f1 ? attn8g3_kernel<true, false, true, 0, false, false, false, false, true> : (g3lr ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true> : attn8g3_kernel<true, false, true>))")

# ---------------- python flags
s = rep1(s, "G3_F1 = False            # attn8g3 (verify1 full, verify16/32 sliding): one proxy fence per consumer iteration (bit 45)\n",
            "G3_F1 = False            # attn8g3 (verify1 full, verify16/32 sliding): one proxy fence per consumer iteration (bit 45)\n"
            "G3_LR = True             # attn8g3 (verify1 full, verify16/32 sliding): slot release after the wgmma issue + incremental slot / parity (bit 53)\n"
            "G3_LR_SHAPES = ((1, 0), (16, 1), (32, 1))   # (batch, sliding) shapes that take G3_LR\n"
            "YS_LR = True             # attn8ys (verify16 sliding): the same (bit 54)\n")
s = rep1(s, "                  | ((1 << 45) if (G3_F1 and length == 8 and (cfg[\"window\"] or headf) and G3) else 0)\n",
            "                  | ((1 << 45) if (G3_F1 and length == 8 and (cfg[\"window\"] or headf) and G3) else 0)\n"
            "                  | ((1 << 53) if (G3_LR and length == 8 and (cfg[\"window\"] or headf) and G3 and (batch, 1 if cfg[\"window\"] else 0) in G3_LR_SHAPES) else 0)\n"
            "                  | ((1 << 54) if (YS_LR and length == 8 and cfg[\"window\"]) else 0)\n")
s = rep1(s, '"muse_attn_v553"', '"muse_attn_v554"')
open(D + "sub_v554.py", "w").write(s)
print("ok", len(s))
