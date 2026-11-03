# v559 = v557 + hidden-sort decode-full instances with SP1 AND FB (bits 50 + 61 together), so L1_SPEC_HS and HS_FB combine.
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v557.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
old = "    kern = ((pt_prefetch >> 50) & 1) ? (tcm ? attn_kernel<1, 3, true, false, true, false, false, 0, 0, false, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, true> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, false, true>)) : "
new = ("    kern = ((pt_prefetch >> 50) & 1) ? (((pt_prefetch >> 61) & 1) ? (tcm ? attn_kernel<1, 3, true, false, true, false, false, 0, 0, false, false, true, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, true, true> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, false, true, true>))"
       " : (tcm ? attn_kernel<1, 3, true, false, true, false, false, 0, 0, false, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, true> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, false, true>))) : ")
s = rep1(s, old, new)
s = rep1(s, '"muse_attn_v557"', '"muse_attn_v559"')
open(D + "sub_v559.py", "w").write(s)
print("ok", len(s))
