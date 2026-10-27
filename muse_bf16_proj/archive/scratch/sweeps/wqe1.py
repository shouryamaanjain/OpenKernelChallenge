# sweep wqe1 (H200): what do wq's escape records cost at m=32? Each v87 pick as is, without the in-loop patching
# (ablation 256: records still loaded and waited for), and without records at all (16384 | 256: no bulk copy, no
# wait). The two ablations are diagnostics (inexact): timed, never selected.
NAME = "wqe1"
def wq(*t, abl=0): return ("wq",) + t + (0, abl) if abl else ("wq",) + t
def three(*t): return [wq(*t), wq(*t, abl=256), wq(*t, abl=16384 | 256)]
CANDS = {
    ("qkv_gate", 32): three(32, 1, 12, 2, 3, 2, 1, 1),
    ("pooler", 32): three(32, 1, 2, 12, 12, 1, 4, 1),
    ("unpooler", 32): three(32, 1, 1, 16, 8, 1, 4, 1),
}
# m=128: wq vs the v87 picks in the same run (would wq win without its record wait?)
CANDS[("qkv_gate", 128)] = three(128, 1, 3, 8, 8, 1, 4, 1) + [("dg", 128, 80, 4, 107)]
CANDS[("pooler", 128)] = three(128, 1, 2, 12, 8, 1, 4, 1) + [("lt", 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))]
CANDS[("unpooler", 128)] = three(128, 1, 1, 12, 8, 1, 4, 1) + [("lt", 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))]
