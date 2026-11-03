# v570 = v568 + more BALQ gap instances: host bits 2-4 select BG in {0, 8, 12, 16, 20, 24, 32, 40}.
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v568.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
old = ("(((pt_prefetch >> 2) & 3) == 1 ? attn8bq_kernel<104, false, QPD, false, true, 8> : ((pt_prefetch >> 2) & 3) == 2 ? attn8bq_kernel<104, false, QPD, false, true, 12> : ((pt_prefetch >> 2) & 3) == 3 ? attn8bq_kernel<104, false, QPD, false, true, 16> : attn8bq_kernel<104, false, QPD, false, true>)")
gaps = [0, 8, 12, 16, 20, 24, 32, 40]
expr = "attn8bq_kernel<104, false, QPD, false, true>"
for code in range(7, 0, -1):
    expr = f"((pt_prefetch >> 2) & 7) == {code} ? attn8bq_kernel<104, false, QPD, false, true, {gaps[code]}> : " + expr
s = rep1(s, old, "(" + expr + ")")
s = rep1(s, "                  | ((({8: 1, 12: 2, 16: 3}.get(Q_BAL_GAP, 0)) << 2) if (Q_BAL and ATTN8Q",
            "                  | ((({8: 1, 12: 2, 16: 3, 20: 4, 24: 5, 32: 6, 40: 7}.get(Q_BAL_GAP, 0)) << 2) if (Q_BAL and ATTN8Q")
s = rep1(s, "Q_BAL_GAP = 0           # BALQ virtual gap tiles per request boundary: 0 / 8 / 12 / 16 (host bits 2-3; SPEC instances)",
            "Q_BAL_GAP = 0           # BALQ virtual gap tiles per request boundary: 0 / 8 / 12 / 16 / 20 / 24 / 32 / 40 (host bits 2-4; SPEC instances)")
s = rep1(s, "{8: 1, 12: 2, 16: 3, 20: 4, 24: 5, 32: 6, 40: 7}.get(Q_BAL_GAP, 0)", "{8: 1, 12: 2, 16: 3, 20: 4, 24: 5, 32: 6, 40: 7}.get(Q_BAL_GAP_B.get(batch, Q_BAL_GAP), 0)")
s = rep1(s, "(host bits 2-4; SPEC instances)\n", "(host bits 2-4; SPEC instances)\nQ_BAL_GAP_B = {}        # per-batch override of Q_BAL_GAP, e.g. {16: 24, 32: 16}\n")
s = rep1(s, '"muse_attn_v568"', '"muse_attn_v570"')
open(D + "sub_v570.py", "w").write(s)
print("ok", len(s))
