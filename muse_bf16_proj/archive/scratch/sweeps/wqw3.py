# probe wqw3: which consumer stage throttles wq's W ring at m=32 on the H200 (W slots freed every ~211 ns per k-block
# per CTA vs ~168 ns with W-only consumers). WATCH timelines per ablation: 256 no escape patch, 4 no decode (raw words
# as A), 1 no wgmma, 32 no x; DP 2 (two A buffers) and MP (4 producer lanes) variants.
NAME = "wqw3"
def wq(cl, ws, xs, abl=0, dp=1, kq=4, mp=0):
    return ("wq", 32, 1, cl, ws, xs, dp, kq, 1, 0, abl, 0, 0, 0, mp)
CANDS = {
    ("pooler", 32): [wq(2, 12, 12), wq(2, 12, 12, 256), wq(2, 12, 12, 4), wq(2, 12, 12, 1), wq(2, 12, 12, 260),
                     wq(2, 12, 12, 261), wq(2, 12, 12, 32), wq(2, 12, 12, 37), wq(2, 12, 12, 0, 2), wq(2, 12, 12, 0, 1, 4, 1)],
    ("unpooler", 32): [wq(1, 12, 12), wq(1, 12, 12, 256), wq(1, 12, 12, 4), wq(1, 12, 12, 1), wq(1, 12, 12, 37)],
}
