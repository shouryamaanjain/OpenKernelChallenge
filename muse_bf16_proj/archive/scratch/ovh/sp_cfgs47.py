# probe47: TMA chunk rings for the fl design (CTA-wide chunks, 16 consumer warps). Same kernels as probe43b.
# (label, ctas, NW, U, MODE, CL): bytes = ctas * NW * U * 512  (kept minimal: sp_run is not the point here)
CFGS = [("28M", 288, 8, 24, 0, 1), ("50M", 512, 8, 24, 0, 1)]
def sp_list():
    seen = []
    for _, ctas, nw, u, mode, cl in CFGS:
        if (u, mode, nw) not in seen: seen.append((u, mode, nw))
    return " ".join(f"X({u}, {mode}, {nw})" for u, mode, nw in seen)
# ring probes: (label, kind, A, B, C, ctas, nper, so); bytes = ctas * nper * (A for tma | B * 512 for ldg)
RCFGS = [
    # 50.3 MB (pooler): 128 CTAs x 384 KB, 1 CTA/SM, chunk size / slot count at ~192 KB in flight, and 96 KB
    ("50M", 0, 24576, 8, 16, 128, 16, 1), ("50M", 0, 49152, 4, 16, 128, 8, 1), ("50M", 0, 32768, 6, 16, 128, 12, 1),
    ("50M", 0, 16384, 12, 16, 128, 24, 1), ("50M", 0, 24576, 4, 16, 128, 16, 1), ("50M", 0, 49152, 2, 16, 128, 8, 1),
    # 256 CTAs (2 per SM) x 192 KB, 96 KB rings each
    ("50M", 0, 24576, 4, 16, 256, 8, 1), ("50M", 0, 49152, 2, 16, 256, 4, 1), ("50M", 0, 16384, 6, 16, 256, 12, 1),
    # references (probe43b): best LDG and the 24 KB x 8 / 8-warp TMA ring
    ("50M", 1, 8, 16, 0, 128, 48, 0), ("50M", 1, 8, 8, 0, 256, 48, 0), ("50M", 0, 24576, 8, 8, 128, 16, 1),
    # 28.3 MB (qkv): 144 CTAs x 196 KB (2 per SM fit at 96 KB smem), 128 CTAs x 221 KB (mini-row balance), 132 ~ 214 KB
    ("28M", 0, 24576, 4, 16, 144, 8, 1), ("28M", 0, 24576, 3, 16, 144, 8, 1), ("28M", 0, 49152, 2, 16, 144, 4, 1),
    ("28M", 0, 24576, 8, 16, 128, 9, 1), ("28M", 0, 24576, 9, 16, 128, 9, 1), ("28M", 0, 24576, 6, 16, 128, 9, 1),
    ("28M", 1, 8, 16, 0, 144, 24, 0),
    # 12.6 MB (o): 128 CTAs x 96 KB all at t = 0 (4 x 24 KB), 256 x 48 KB, and 132 x ~96 KB
    ("12M", 0, 24576, 4, 16, 128, 4, 1), ("12M", 0, 12288, 8, 16, 128, 8, 1), ("12M", 0, 24576, 2, 16, 256, 2, 1),
    ("12M", 1, 8, 16, 0, 128, 12, 0),
    # 6.3 MB (unpooler slice / router): 128 CTAs x 48 KB all at t = 0
    ("6M", 0, 24576, 2, 16, 128, 2, 1), ("6M", 0, 12288, 4, 16, 128, 4, 1), ("6M", 1, 8, 16, 0, 128, 6, 0),
]
def rp_lists():
    t, l = [], []
    for c in RCFGS:
        if c[1] == 0 and (c[2], c[3], c[4]) not in t: t.append((c[2], c[3], c[4]))
        if c[1] == 1 and (c[2], c[3]) not in l: l.append((c[2], c[3]))
    return ("#define RP_TMA_LIST(X) " + " ".join(f"X({a}, {b}, {c})" for a, b, c in t) + "\n" +
            "#define RP_LDG_LIST(X) " + " ".join(f"X({a}, {b})" for a, b in l) + "\n")
