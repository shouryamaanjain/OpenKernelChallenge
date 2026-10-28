# probe49 configs (H200): (label, S, XS, R, NC, MC, RD, WR, ctas, nch, xtot, rot)
# pooler-like 50.3 MB = 128 CTAs x 16 chunks x 24 KB; x of the chunk's k range: m x 512 x 2 B (x ratio 0.33 / 0.67 / 1.33)
CFGS = [
    ("P50 W48x2", 49152, 0, 2, 16, 1, 0, 1, 128, 8, 0, 0),
    ("P50 W", 24576, 0, 4, 16, 1, 0, 1, 128, 16, 0, 0),
    ("P50 m8", 24576, 8192, 4, 16, 1, 2, 1, 128, 16, 131072, 0),
    ("P50 m16", 24576, 16384, 4, 16, 1, 4, 1, 128, 16, 262144, 0),
    ("P50 m16r", 24576, 16384, 4, 16, 1, 4, 1, 128, 16, 262144, 1),
    ("P50 m32", 24576, 32768, 4, 16, 1, 8, 1, 128, 16, 524288, 0),
    ("P50 m32 noRD", 24576, 32768, 4, 16, 1, 0, 1, 128, 16, 524288, 0),
    # half the x ratio (K-split pairs: 64 rows x K / 2 per CTA): m=32 -> 16 KB x per 24 KB W chunk
    ("P50 m32h", 24576, 16384, 4, 16, 1, 8, 1, 128, 16, 262144, 0),
    # wq-like small W copies: 6 KB x 12 slots (one k-block of 64 rows), 64 per CTA
    ("P50 W6x12", 6144, 0, 12, 16, 1, 0, 1, 128, 64, 0, 0),
    ("P50 W6x12 m32h", 6144, 4096, 12, 16, 1, 2, 1, 128, 64, 262144, 0),
    # qkv-like 28.3 MB at m = 1 / 8 (144 CTAs x 8 chunks x 24 KB)
    ("Q28 W", 24576, 0, 4, 16, 1, 0, 1, 144, 8, 0, 0),
    ("Q28 m1", 24576, 2048, 4, 16, 1, 1, 1, 144, 8, 16384, 0),
    ("Q28 m8", 24576, 16384, 4, 16, 1, 2, 1, 144, 8, 131072, 0),
    # o-like 12.6 MB at m = 32 (128 CTAs x 4 chunks x 24 KB, all of x = 64 KB per CTA)
    ("O12 W", 24576, 0, 4, 16, 1, 0, 1, 128, 4, 0, 0),
    ("O12 m32", 24576, 16384, 4, 16, 1, 4, 1, 128, 4, 65536, 0),
]
def xr_list():
    seen = []
    for c in CFGS:
        k = c[1:8]
        if k not in seen: seen.append(k)
    return "#define XR_LIST(X) " + " ".join("X(%d, %d, %d, %d, %d, %d, %d)" % k for k in seen) + "\n"
