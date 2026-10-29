# probe wqc3 (H200): wq m=32 without the W producer handshake (WC: every consumer warp streams its own units through
# a cp.async ring, dp field 21; local bare-skeleton test: the W producer handshake ~3 us of consumer time) and the other
# consumer-chain variants (DP 2, LA 321, NB 641, KQ 5) vs the current picks. Exact locally (candcheck 0).
NAME = "wqc3"
def wq(cl, ws, xs, dp=1, kq=4):
    return ("wq", 32, 1, cl, ws, xs, dp, kq, 1)
CANDS = {
    ("pooler", 32): [wq(2, 12, 16), wq(2, 12, 12), wq(2, 4, 16, 21), wq(2, 4, 8, 21) , wq(2, 12, 16, 2),
                     wq(2, 12, 16, 321), wq(2, 4, 8, 641), wq(2, 10, 10, 1, 5)],
    ("unpooler", 32): [wq(1, 12, 16), wq(1, 12, 12), wq(1, 4, 16, 21), wq(1, 4, 8, 21), wq(1, 12, 16, 2), wq(1, 12, 16, 321),
                       wq(1, 4, 8, 641), wq(1, 10, 10, 1, 5)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 4, 12, 21), wq(3, 4, 8, 21), wq(3, 16, 12, 2), wq(3, 16, 12, 321), wq(3, 4, 8, 641)],
    ("o", 32): [("ol", 32), wq(1, 16, 16), wq(1, 4, 16, 21), wq(1, 4, 8, 21)],
}
