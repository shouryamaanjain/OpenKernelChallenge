# (label, ctas, NW, U, MODE, CL): bytes = ctas * NW * U * 512
CFGS = [
    # 6.29 MB (unpooler slice at 12 bits): 256 CTAs x 8 warps (rd 1,2,8,4)
    ("6M", 256, 8, 6, 2, 1), ("6M", 256, 8, 6, 14, 4), ("6M", 256, 8, 6, 10, 4), ("6M", 256, 8, 6, 66, 4),
    ("6M", 256, 8, 6, 130, 4), ("6M", 256, 8, 6, 6, 4), ("6M", 128, 8, 12, 2, 1), ("6M", 128, 8, 12, 66, 2),
    # 12.6 MB: 512 CTAs x 8 warps, CL 4
    ("12M", 512, 8, 6, 2, 1), ("12M", 512, 8, 6, 14, 4), ("12M", 512, 8, 6, 66, 4), ("12M", 512, 8, 6, 130, 4),
    # 28.3 MB (qkv m=16 rd 2,1,4,4: 576 CTAs x 4 warps CL 4)
    ("28M", 576, 4, 24, 2, 1), ("28M", 576, 4, 24, 14, 4), ("28M", 576, 4, 24, 130, 4), ("28M", 144, 16, 24, 2, 1),
]
def sp_list():
    seen = []
    for _, ctas, nw, u, mode, cl in CFGS:
        if (u, mode, nw) not in seen: seen.append((u, mode, nw))
    return " ".join(f"X({u}, {mode}, {nw})" for u, mode, nw in seen)
# ring probes: (label, kind, A, B, C, ctas, nper, so); bytes = ctas * nper * (A for tma | B * 512 for ldg)
RCFGS = [("6M", 1, 4, 8, 0, 256, 6, 0)]
def rp_lists():
    t, l = [], []
    for c in RCFGS:
        if c[1] == 0 and (c[2], c[3], c[4]) not in t: t.append((c[2], c[3], c[4]))
        if c[1] == 1 and (c[2], c[3]) not in l: l.append((c[2], c[3]))
    return ("#define RP_TMA_LIST(X) " + " ".join(f"X({a}, {b}, {c})" for a, b, c in t) + "\n" +
            "#define RP_LDG_LIST(X) " + " ".join(f"X({a}, {b})" for a, b in l) + "\n")
