# sweep q256: qkv m=256 dense: pinned cuBLASLt vs dg tiles that halve per-SM ingress (128 tokens x 72-144 rows, cluster K
# split 2: 128 CTAs) and dg with 256-token tiles
NAME = "q256"
CANDS = {
    ("qkv_gate", 256): [("lt", 0, (66, 124, 1, 0, 0, 0, 35, 0, 2)), ("cublas",),
                        ("dg", 128, 72, 2, 6), ("dg", 128, 72, 2, 8), ("dg", 128, 80, 2, 6), ("dg", 128, 64, 2, 8),
                        ("dg", 128, 144, 2, 4), ("dg", 128, 136, 2, 6), ("dg", 256, 136, 2, 3), ("dg", 128, 128, 2, 5)],
}
