# probe wqc1: wq m=32 consumer-chain variants on the H200 (wqw3: the per-k-block consumer chain, not the W stream, paces
# the ring; H100 consumer-only 11.1 us = handshake skeleton ~5 + wgmma 3.3 + x 1.5 + decode 0.9 + escapes 0.9).
# DPX field 6: DP 2 / 3 (two / three A buffers), 321 LA (k-block j + 2's W wait + LDS a whole iteration early),
# 641 NB (signaler warps + named barriers: no consumer mbarrier polls; XS + WS <= 14; rings % KQ == 0), 961 LA + NB, 21 WC (per-warp
# cp.async W ring, no W producer / barriers).
NAME = "wqc1"
def wq(cl, ws, xs, dp=1, kq=4, mp=0):
    return ("wq", 32, 1, cl, ws, xs, dp, kq, 1, 0, 0, 0, 0, 0, mp)
CANDS = {
    ("pooler", 32): [wq(2, 12, 16), wq(2, 12, 16, 2), wq(2, 12, 16, 3), wq(2, 12, 16, 321), wq(2, 4, 8, 641),
                     wq(2, 4, 8, 961), wq(2, 4, 16, 21), wq(2, 4, 8, 21)],
    ("unpooler", 32): [wq(1, 12, 16), wq(1, 12, 16, 3), wq(1, 12, 16, 321), wq(1, 4, 8, 641), wq(1, 4, 8, 961), wq(1, 4, 16, 21)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 12, 3), wq(3, 16, 12, 321), wq(3, 4, 8, 641), wq(3, 4, 12, 21)],
}
