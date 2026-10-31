"""v318 = v317 with _A7_MINB applied to sliding layers only: full-attention decode runs on the external attention at every
batch (H200 ab119: d1 full 73.8 vs 75.2 us on ours), single-request sliding stays on ours (66.0 vs 66.8).
usage: python dev/build_v318.py   (reads sub_v317.py, writes sub_v318.py)"""
SRC, OUT = "sub_v317.py", "sub_v318.py"
s = open(SRC).read()
old = "    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and _A7_MINB <= B <= 512:   # v315: alygg77's decode attention"
assert s.count(old) == 1
s = s.replace(old, "    if _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512:   # v315 / v318")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
