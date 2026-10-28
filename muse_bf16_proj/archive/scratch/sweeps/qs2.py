# sweep qs2 (H200): qkv m=1 / 8 / 16 with the cluster-2 K split (rd S = 2: 288 CTAs, 2-3 per SM on all 132 SMs, pair sum
# over DSMEM) vs the picks (S = 1: 144 CTAs, 12 SMs hold two; m=16 S = 4: 576 CTAs on 124 SMs)
NAME = "qs2"
V, RS, VEI = 1 << 23, 1 << 31, 1 << 33
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("qkv_gate", 1): [rd(1, 1, 16, 1, 117 | V), rd(1, 1, 16, 1, 117 | V | VEI), rd(1, 1, 16, 1, 741 | V),
                      rd(1, 1, 8, 2, 101 | V), rd(1, 1, 8, 2, 117 | V), rd(1, 1, 8, 2, 117 | V | VEI), rd(1, 1, 8, 2, 741 | V),
                      rd(1, 1, 8, 2, 741 | V | VEI), rd(1, 1, 8, 2, 229 | V), rd(1, 1, 8, 2, 357 | V)],
    ("qkv_gate", 8): [rd(1, 1, 16, 1, 741 | V), rd(1, 1, 16, 1, 741 | V | VEI),
                      rd(1, 1, 8, 2, 101 | V), rd(1, 1, 8, 2, 741 | V), rd(1, 1, 8, 2, 741 | V | VEI), rd(1, 1, 8, 2, 229 | V),
                      rd(1, 1, 8, 2, 117 | V), rd(1, 1, 8, 2, 357 | V)],
    ("qkv_gate", 16): [rd(2, 1, 4, 4, 50275 | V), rd(2, 1, 8, 2, 1 | 32 | V), rd(2, 1, 8, 2, 101 | V), rd(2, 1, 8, 2, 1123 | V),
                       rd(2, 1, 8, 2, 50275 | V), rd(2, 1, 4, 2, 1123 | V), rd(2, 1, 4, 2, 50275 | V)],
}
# unpooler m=8 (sliced, 64 strips): the pick is (1,2,8,4, VEG) = cluster 4, 256 CTAs on 124 SMs; S = 2 gives 128 CTAs
CANDS[("unpooler", 8)] = [rd(1, 2, 8, 4, 101 | V | VEI | (1 << 34)), rd(1, 2, 8, 4, 101 | V), rd(1, 2, 8, 2, 101 | V), rd(1, 2, 8, 2, 101 | V | VEI),
                          rd(1, 2, 16, 2, 101 | V), rd(1, 1, 16, 2, 229 | V), rd(1, 2, 8, 2, 229 | V)]
