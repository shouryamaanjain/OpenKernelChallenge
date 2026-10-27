# sweep qkvx: qkv m=8 / 16 with multi-strip CTAs + K split (each CTA / SM needs only 1/4 of x: on the H200 qkv m=8 is
# 0.67 us slower than m=1 for the same weight bytes, i.e. x traffic), vs the current winners
NAME = "qkvx"
CANDS = {
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 229), ("rd", 1, 1, 16, 1, 101), ("rd", 1, 1, 4, 4, 549),
                      ("rd", 1, 1, 4, 4, 4325), ("rd", 1, 1, 4, 4, 4293), ("rd", 1, 1, 8, 4, 2277), ("rd", 1, 1, 2, 4, 4325),
                      ("rd", 1, 1, 4, 2, 4325), ("rd", 1, 2, 4, 4, 4325)],
    ("qkv_gate", 16): [("rd", 2, 1, 4, 4, 50275), ("rd", 2, 1, 4, 4, 54371), ("rd", 2, 1, 2, 4, 54371),
                       ("rd", 2, 1, 4, 4, 52323), ("rd", 2, 1, 8, 2, 25635), ("rd", 2, 1, 4, 2, 54371)],
}
