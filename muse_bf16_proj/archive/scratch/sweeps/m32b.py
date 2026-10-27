# sweep m32b (agent_m32): m=32 candidates the H100 cannot decide, next to the current winners.
#  unpooler: x multicast across a 2-CTA cluster of adjacent row groups (DPX 41 = DP 1 + MC 2; halves x L2 reads)
#  qkv: cluster 12 (432 CTAs) vs cluster 11 (both land on 116 SMs on the H100)
#  pooler: deeper x rings with the KQ4 / CL2 layout
NAME = "m32b"
CANDS = {
    ("unpooler", 32): [("wq", 32, 1, 2, 4, 4, 2, 1, 1), ("wq", 32, 1, 1, 16, 8, 1, 4, 1),
                       ("wq", 32, 1, 1, 16, 8, 41, 4, 1), ("wq", 32, 1, 1, 12, 12, 41, 4, 1), ("wq", 32, 1, 1, 16, 12, 41, 4, 1)],
    ("qkv_gate", 32): [("wq", 32, 1, 11, 2, 3, 2, 1, 1), ("wq", 32, 1, 11, 2, 4, 2, 1, 1),
                       ("wq", 32, 1, 12, 2, 3, 2, 1, 1), ("wq", 32, 1, 12, 2, 4, 2, 1, 1)],
    ("pooler", 32): [("wq", 32, 1, 2, 12, 12, 1, 4, 1), ("wq", 32, 1, 2, 16, 8, 1, 4, 1),
                     ("wq", 32, 1, 2, 12, 16, 1, 4, 1)],   # (2, 10, 16) dropped: WS % KQ != 0 races (faults)
}
