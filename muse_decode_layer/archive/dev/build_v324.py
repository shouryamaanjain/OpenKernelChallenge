"""v324 = v318 + the external attention for q_len 8 FULL layers too (_A7 bit 2, value 4; off by default): alygg77's
layer runs its own kernel there (H200 kernel GPU time v16 full 103.7 vs our attn8q 105.2). Sliding q_len 8 stays on ours
(their q_len 8 path rounds coarser on the kv_scale 1/64 test, a sliding case). Batch <= 64 (the pre-allocated workspace).
usage: python dev/build_v324.py   (reads sub_v318.py, writes sub_v324.py)"""
SRC, OUT = "sub_v318.py", "sub_v324.py"
s = open(SRC).read()
old = "    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512:   # v315 / v318"
assert s.count(old) == 1
s = s.replace(old, "    if _A7 and ((L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512)\n"
                   "               or (L == 8 and not window and (_A7 & 4) and B <= 64)):   # v315 / v318 / v324")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
