# sweep m32d (agent_m32c, round 2): sab 16-warp layout (R 4, RG 2, WK 8, x via L1 .ca, SG 2) with inline escape
# records (OPT 2048: records ride in the weight stream next to each warp's first units) vs the current m=32 picks.
# Round 1 (job 0e64034674734f97): 16-warp in-loop escapes unpooler 19.42 vs wq 18.78, pooler 20.19 vs 19.14,
# o 10.62 vs ol 10.18; escapes cost ~1.1 us (8-warp, H200), x ~1 us. qkv now uses an uneven 3-way cluster K split
# (OPT 1024: 108 CTAs; round 1's 72-CTA layout lost by 3.8 us). Diagnostics (never selected): 3 no escape handling,
# 2081 inline records + no x.
NAME = "m32d"
CANDS = {
    ("unpooler", 32): [("wq", 32, 1, 1, 16, 8, 1, 4, 1, 1),
                       ("sab", 4, 2, 8, 2, 1, 2049), ("sab", 4, 2, 8, 2, 1, 1), ("sab", 4, 2, 8, 2, 1, 2053),
                       ("sab", 4, 3, 8, 2, 1, 2049), ("sab", 8, 2, 8, 1, 1, 2048), ("sab", 4, 2, 4, 4, 2, 2049),
                       ("sab", 4, 2, 8, 2, 1, 3), ("sab", 4, 2, 8, 2, 1, 2081)],
    ("pooler", 32): [("wq", 32, 1, 2, 12, 12, 1, 4, 1),
                     ("sab", 4, 2, 8, 2, 2, 2049), ("sab", 4, 2, 8, 2, 2, 1), ("sab", 4, 2, 8, 2, 2, 2053),
                     ("sab", 8, 2, 8, 1, 2, 2048), ("sab", 4, 2, 8, 2, 2, 3)],
    ("qkv_gate", 32): [("wq", 32, 1, 11, 2, 3, 2, 1, 1),
                       ("sab", 4, 2, 8, 2, 3, 3073), ("sab", 4, 2, 8, 2, 3, 1025), ("sab", 8, 2, 8, 1, 3, 3072),
                       ("sab", 4, 3, 8, 2, 3, 3073)],
    ("o", 32): [("ol", 32), ("rx", 4, 1, 4, 1, 4),
                ("sab", 4, 2, 8, 2, 1, 2049), ("sab", 4, 2, 8, 2, 1, 1), ("sab", 4, 3, 8, 2, 1, 2049),
                ("sab", 8, 2, 8, 1, 1, 2048)],
}
