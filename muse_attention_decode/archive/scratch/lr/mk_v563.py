# v563 = v561 + decode-sliding FX instances with deeper rings incl. SP1: 4 stages (l1st == STAGES, C 8 / 7, new) and 5 stages with
# SP1 (bit 50; the 5-stage FX instances had no SP1 variant). SLIDE_ST5 becomes a batch tuple (SLIDE_ST5_BATCHES); 4 stages = a
# batch in neither SLIDE_ST2 nor SLIDE_ST3 (l1st = STAGES) -> FX override added. Defaults: d16s / d32s 3-stage (the H200 winner).
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v561.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
for c, nm in (("8", "decode16"), ("7", "decode32")):
    old = f"  if (l1st == 5 && tcm && !(pt_prefetch & 4194304) && fx1 && C == {c}) kern = attn_kernel<1, 5, true, false, false, false, false, {c}, 1>;   // {nm} sliding, 5 stages\n"
    new = (f"  if (l1st == 5 && tcm && !(pt_prefetch & 4194304) && fx1 && C == {c}) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, 5, true, false, false, false, false, {c}, 1, false, false, true> : attn_kernel<1, 5, true, false, false, false, false, {c}, 1>;   // {nm} sliding, 5 stages\n"
           f"  if (l1st == STAGES && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == {c}) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, STAGES, true, false, false, false, false, {c}, 1, false, false, true> : attn_kernel<1, STAGES, true, false, false, false, false, {c}, 1>;   // {nm} sliding, STAGES (4) stages\n")
    s = rep1(s, old, new)
s = rep1(s, "SLIDE_ST5 = False       # decode16/32 sliding: 5-stage tile ring (all of a decode16 CTA's tiles in flight)\n",
            "SLIDE_ST5 = False       # decode16/32 sliding: 5-stage tile ring (all of a decode16 CTA's tiles in flight)\n"
            "SLIDE_ST5_BATCHES = (16, 32)   # ... for these batch sizes (when SLIDE_ST5)\n")
s = rep1(s, "(1073741824 if (SLIDE_ST5 and length == 1 and cfg[\"window\"] and batch in (16, 32) and C in (7, 8)",
            "(1073741824 if (SLIDE_ST5 and length == 1 and cfg[\"window\"] and batch in SLIDE_ST5_BATCHES and C in (7, 8)")
# defaults: d32s 3-stage (H200 v562 / ab128 same node: -1.0 us)
s = rep1(s, "SLIDE_ST3 = (16,)       #", "SLIDE_ST3 = (16, 32)       #")
s = rep1(s, "SLIDE_ST2 = (32,)       #", "SLIDE_ST2 = ()       #")
s = rep1(s, '"muse_attn_v561"', '"muse_attn_v563"')
open(D + "sub_v563.py", "w").write(s)
print("ok", len(s))
