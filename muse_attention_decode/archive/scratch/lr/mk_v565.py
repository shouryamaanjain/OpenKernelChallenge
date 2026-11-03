# v565 = v563 + SPEC variants of the QPD 6 / 7 / 4 prefetch-distance instances (attn8q 6 / 7 / 4, attn8bq 6 / 7): with bit 51 the
# QPD-selected instance is the SPEC one (before: QPD variants had no SPEC, so Q_QPD != 5 silently dropped SPEC).
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v563.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
s = rep1(s, "(((pt_prefetch >> 34) & 3) == 1 ? attn8q_kernel<104, 0, 0, 0, 6> : ((pt_prefetch >> 34) & 3) == 2 ? attn8q_kernel<104, 0, 0, 0, 7> : ((pt_prefetch >> 34) & 3) == 3 ? attn8q_kernel<104, 0, 0, 0, 4> :",
            "(((pt_prefetch >> 34) & 3) == 1 ? (((pt_prefetch >> 51) & 1) ? attn8q_kernel<104, 0, 0, 0, 6, false, true> : attn8q_kernel<104, 0, 0, 0, 6>) : ((pt_prefetch >> 34) & 3) == 2 ? (((pt_prefetch >> 51) & 1) ? attn8q_kernel<104, 0, 0, 0, 7, false, true> : attn8q_kernel<104, 0, 0, 0, 7>) : ((pt_prefetch >> 34) & 3) == 3 ? (((pt_prefetch >> 51) & 1) ? attn8q_kernel<104, 0, 0, 0, 4, false, true> : attn8q_kernel<104, 0, 0, 0, 4>) :")
s = rep1(s, "(qpd_ == 1 ? attn8bq_kernel<104, false, 6> : qpd_ == 2 ? attn8bq_kernel<104, false, 7> :",
            "(qpd_ == 1 ? (((pt_prefetch >> 51) & 1) ? attn8bq_kernel<104, false, 6, false, true> : attn8bq_kernel<104, false, 6>) : qpd_ == 2 ? (((pt_prefetch >> 51) & 1) ? attn8bq_kernel<104, false, 7, false, true> : attn8bq_kernel<104, false, 7>) :")
s = rep1(s, '"muse_attn_v563"', '"muse_attn_v565"')
open(D + "sub_v565.py", "w").write(s)
print("ok", len(s))
