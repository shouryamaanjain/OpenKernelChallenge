# sweep rt1: router m=128/256 (judge 6.2-6.5 / 8.0-8.4 us, floor ~3-3.5): the picks use 64 CTAs with ~384 KB each; try
# 128-CTA splits (KSPL 16/32, wider expert tiles) so every SM streams ~128-256 KB (x is shared and cheap from L2)
NAME = "rt1"
CANDS = {
    ("router", 128): [("rtc2", 64, 8, 8, 128), ("rtws", 128, 32, 8, 8), ("rtws", 128, 32, 16, 8), ("rtwp", 128, 32, 16, 8),
                      ("rtwp", 128, 64, 32, 4), ("rtwp", 128, 64, 16, 4), ("rtws", 64, 32, 8, 8), ("rtws", 128, 16, 8, 6)],
    ("router", 256): [("rtwp", 128, 32, 8, 6), ("rtw", 128, 32, 8, 6), ("rtws", 64, 32, 4, 8), ("rtwp", 128, 64, 16, 4),
                      ("rtws", 128, 32, 8, 8), ("rtw", 256, 32, 16, 4), ("rtwp", 256, 32, 16, 4), ("rtws", 128, 16, 4, 6)],
}
