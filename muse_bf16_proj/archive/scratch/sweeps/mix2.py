# sweep mix2: per-warp pipelining for the latency-bound rd shapes (o m=16 / 32: 4 units per warp at ST=1; qkv m=1 / 8 /
# 16: 8 units per warp at ST=1) - ST 2 / 4 (all of a warp's units in flight at t = 0), plus o m=32 wq with a CL=2 K split.
NAME = "mix2"
V = 1 << 23
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("o", 16): [rd(2, 1, 4, 1, 1123), rd(2, 1, 4, 1, V | 1123), rd(2, 2, 4, 1, V | 1123), rd(2, 4, 4, 1, V | 1123), rd(2, 2, 4, 1, 1123),
                rd(2, 4, 4, 1, 1123)],
    ("o", 32): [("ol", 32), rd(4, 1, 4, 1, V | 3171), rd(4, 2, 4, 1, V | 3171), rd(4, 4, 4, 1, V | 3171), rd(4, 2, 4, 1, V | 1123),
                ("wq", 32, 1, 2, 8, 8, 1, 4, 1), ("wq", 32, 1, 1, 16, 16, 1, 4, 1)],
    ("qkv_gate", 1): [rd(1, 1, 16, 1, V | 613), rd(1, 2, 16, 1, V | 1127), rd(1, 2, 16, 1, V | 103), rd(1, 2, 16, 1, V | 101)],
    ("qkv_gate", 8): [rd(1, 1, 16, 1, V | 741), rd(1, 2, 16, 1, V | 1127), rd(1, 2, 16, 1, V | 103), rd(1, 2, 16, 1, V | 101)],
    ("qkv_gate", 16): [rd(2, 1, 4, 4, V | 50275), rd(2, 2, 4, 4, V | 50275), rd(2, 2, 4, 4, V | 1123)],
}
