"""Nov 19 (X12/X13 + replicated o_proj): pool and over-stock per (R, mem-fraction), from the judge's U check.

Anchor (V, judge e4fc66f2): U = lending + replicated o_proj at 0.78: pool 2,942,360 tokens, over stock -3.9 GB.
KV per token per rank (V): full 16 x 256 + SWA 46 x 256 x 0.15 + draft 2,563 = 8,425 B.
One mem-fraction point (V, rules): 0.01 = 1.404 GiB of the static budget (total 140.4 GiB).
Terms not in U (E): eager module loading e_b before KV sizing (0.7 +- 0.3) and e_a after (1.5 +- 0.5);
the V9 collective warm-up's NCCL buffers w before sizing (0 .. 0.5), which also leave U's post-sizing peak (u = w);
a replica row 28.3 MB x 60 layers = 1.698 GB = 1.581 GiB (V arithmetic) before sizing.
"""
GiB = 1 << 30
KV = 8425
U_POOL_GIB = 2942360 * KV / GiB
STEP = 140.4  # GiB per unit of mem-fraction
ROW = 1.698e9 / GiB

def pool(f, R, e_b, w):
    return (U_POOL_GIB + STEP * (f - 0.78) - e_b - R * ROW - w) * GiB / KV

def over(f, e_a, u):
    return -3.9 + STEP * (f - 0.78) + e_a - u

print(f"U pool {U_POOL_GIB:.3f} GiB; row {ROW:.3f} GiB")
print("R  f      pool M tokens (low / central / high)   over stock GB (low / central / high)")
for R in (0, 1, 2, 3, 4):
    for f in (0.78, 0.79, 0.80, 0.805, 0.81, 0.815):
        lo = pool(f, R, 1.0, 0.5) / 1e6; c = pool(f, R, 0.7, 0.25) / 1e6; hi = pool(f, R, 0.4, 0.0) / 1e6
        olo = over(f, 1.0, 0.5); oc = over(f, 1.5, 0.25); ohi = over(f, 2.0, 0.0)
        ok = "OK" if ohi <= 1.9 and lo >= 3.0 else ("ok(c)" if oc <= 1.9 and c >= 3.0 else ("2.8M" if ohi <= 1.9 and lo >= 2.8 else "-"))
        print(f"{R}  {f:.3f}  {lo:5.2f} / {c:5.2f} / {hi:5.2f}             {olo:+5.2f} / {oc:+5.2f} / {ohi:+5.2f}   {ok}")
