# v556 = v555 + FB ("fair burst") template option of attn_kernel: the prologue gathers only tile 0 (not tiles 0..STAGES-2);
# the first loop iteration waits for it, then issues tiles 1..STAGES-1. Every CTA's first tile is in the startup DRAM burst
# before any CTA's second tile, so the service-order offsets between CTAs (which persist to the loop ends) shrink.
# Instances: decode1 full D1F (host bit 60, D1F_FB) and the hidden-sort decode-full instances (bit 61, HS_FB); defaults off.
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v555.py").read()

def rep1(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:100])
    return t.replace(old, new)

s = rep1(s, "bool CC_UNUSED_SENTINEL", "bool CC_UNUSED_SENTINEL", 0) if False else s
s = rep1(s, "int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false, bool SP1 = false>   // TLBW:",
            "int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false, bool SP1 = false, bool FB = false>   // FB: fair startup burst (tile 0 only in the prologue); TLBW:")
s = rep1(s, "  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }",
            "  for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }")
s = rep1(s, """  for (int it = 0; it < ntiles; it++) {
    cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    issue_gather(it + STAGES - 1, true);""",
"""  for (int it = 0; it < ntiles; it++) {
    if (FB && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();
    csync();   // tile it landed everywhere; everyone is done with tile it - 1, whose slot is refilled
    if (FB && it == 0) {   // the prologue gathered tile 0 only: tiles 1..STAGES-2 now, one group each
      for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, true); cp_commit(); }
    }
    issue_gather(it + STAGES - 1, true);""")
# host: D1F default branch (no E2D / TLBW / SP1) and the hidden-sort non-SP1 branch
s = rep1(s, "(tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>)));   // bit 25: TLB warm-up",
            "(((pt_prefetch >> 60) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, false, false, false, true>)"
            " : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>))));   // bit 25: TLB warm-up; bit 60: D1F_FB")
s = rep1(s, ": (tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>));",
            ": (((pt_prefetch >> 61) & 1) ? (tcm ? attn_kernel<1, 3, true, false, true, false, false, 0, 0, false, false, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, false, true> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, false, false, true>))"
            " : (tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>)));   // bit 61: HS_FB")
# python flags
s = rep1(s, "D1F_E2 = False           # decode1 full (attn_kernel D1F): ticket merge across its 14 clusters (bit 31)\n",
            "D1F_E2 = False           # decode1 full (attn_kernel D1F): ticket merge across its 14 clusters (bit 31)\n"
            "D1F_FB = False           # decode1 full (D1F): fair startup burst -- tile 0 only in the prologue (bit 60)\n"
            "HS_FB = False            # decode-full hidden-sort instances: the same (bit 61)\n")
s = rep1(s, "                  | ((1 << 31) if (D1F_E2 and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n",
            "                  | ((1 << 31) if (D1F_E2 and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n"
            "                  | ((1 << 60) if (D1F_FB and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n"
            "                  | ((1 << 61) if (HS_FB and length == 1 and not cfg[\"window\"]) else 0)\n")
s = rep1(s, '"muse_attn_v555"', '"muse_attn_v556"')
open(D + "sub_v556.py", "w").write(s)
print("ok", len(s))
