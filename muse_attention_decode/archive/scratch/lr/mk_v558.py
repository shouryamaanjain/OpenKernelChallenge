# v558 = v557 + decode-sliding FX instances for clusters of 4 (decode32 sliding at C 4 = 128 CTAs, one per SM; the free
# shared memory allows 4- / 5-stage rings), incl. SP1 variants; SL1_C32 stays None by default (C4 via SL1_C32 = 4).
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v557.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
anchor = "  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = "
add = ("  if (l1st == STAGES && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 4) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, STAGES, true, false, false, false, false, 4, 1, false, false, true> : attn_kernel<1, STAGES, true, false, false, false, false, 4, 1>;   // decode32 sliding C4 (one CTA per SM), STAGES-deep ring\n"
       "  if (l1st == 5 && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 4) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, 5, true, false, false, false, false, 4, 1, false, false, true> : attn_kernel<1, 5, true, false, false, false, false, 4, 1>;   // decode32 sliding C4, 5 stages\n")
s = rep1(s, anchor, add + anchor)
old = "(1073741824 if (SLIDE_ST5 and length == 1 and cfg[\"window\"] and batch in (16, 32) and C in (7, 8)"
s = rep1(s, old, "(1073741824 if (SLIDE_ST5 and length == 1 and cfg[\"window\"] and batch in (16, 32) and C in (4, 7, 8)")
s = rep1(s, '"muse_attn_v557"', '"muse_attn_v558"')
open(D + "sub_v558.py", "w").write(s)
print("ok", len(s))
