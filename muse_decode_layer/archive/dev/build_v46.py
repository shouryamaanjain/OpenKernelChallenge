"""sub_v46 = sub_v45 with the muse_moe_w4a16 v30 MoE changes merged in (3-way: base v18k, theirs v30, ours v45):
16-m-tile W units (two m-tiles per consumer warp, one 3-D tensor-map TMA per W stage), W cost {156,172,195,218},
cheaper E2M1 decode (funnel-shift rotations + one multiply spread) with the matching weight repack."""
import re
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v45.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v46.py"
s = open(SRC).read()
m = re.search(r'\nMOE_SRC = r"""(.*?)"""\n', s, re.S)
s = s[:m.start(1)] + open("/home/ubuntu/okc-work/muse_decode_layer/dev/merge/merged2.cu").read() + s[m.end(1):]
old = """    word = (_sib_place(codes[rg, k0], 6, 7, 8, 15) | _sib_place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | _sib_place(codes[rh, k0], 3, 4, 5, 12) | _sib_place(codes[rh, k0 + 1], 19, 20, 21, 28)
            | _sib_place(codes[rg, k0 + 2], 0, 1, 2, 9) | _sib_place(codes[rg, k0 + 3], 16, 17, 18, 25)
            | _sib_place(codes[rh, k0 + 2], 13, 10, 11, 14) | _sib_place(codes[rh, k0 + 3], 29, 26, 27, 30))"""
new = """    # bit positions (m, e0, e1, s) per code: a0 in place, a1 / a2 rotated left by 10 / 13, a3 via the multiply spread
    word = (_sib_place(codes[rg, k0], 6, 7, 8, 15) | _sib_place(codes[rg, k0 + 1], 22, 23, 24, 31)
            | _sib_place(codes[rh, k0], 28, 29, 30, 5) | _sib_place(codes[rh, k0 + 1], 12, 13, 14, 21)
            | _sib_place(codes[rg, k0 + 2], 25, 26, 27, 2) | _sib_place(codes[rg, k0 + 3], 9, 10, 11, 18)
            | _sib_place(codes[rh, k0 + 2], 4, 0, 1, 3) | _sib_place(codes[rh, k0 + 3], 20, 16, 17, 19))"""
assert s.count(old) == 1
s = s.replace(old, new)
s = s.replace('"muse_layer_v45"', '"muse_layer_v46"').replace('"muse_layer_v45_attn"', '"muse_layer_v46_attn"').replace('"muse_layer_v45_moe"', '"muse_layer_v46_moe"')
open(OUT, "w").write(s)
print("ok")
