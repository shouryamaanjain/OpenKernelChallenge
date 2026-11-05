# Layer patch: decode-1 FULL attention (B = 1, L = 1, page 1) on our D1F instance (attn_kernel<1, 3, tcm, ..., D1F> 14 x 16,
# fixed partition over the page-table width, no sequence-length guess) instead of A7. Knob MUSE_A7_D1F (default 0 = today's
# A7 path). Sets the 3-stage ring bit (1024) for that shape so the D1F instance is selected (l1st == 3); every other shape
# keeps its routing (A7 for the other full / B >= 2 sliding shapes, HS for hs_ok).
# usage: python3 mk_d1f_layer.py <in.py> <out.py>
import sys
s = open(sys.argv[1]).read()
n0 = len(s)


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:140])
    s = s.replace(old, new)


rep('_A7 = int(os.environ.get("MUSE_A7", "3"))\n',
    '_A7 = int(os.environ.get("MUSE_A7", "3"))\n_A7_D1F = int(os.environ.get("MUSE_A7_D1F", "0"))\n')
rep("    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok and not fxs:\n",
    "    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok and not fxs"
    " and not (_A7_D1F and not window and B == 1 and ps == 1):\n")
rep("                         | (8192 if (L == 1 and not window and B in _A_L1_RING2) else 0)\n",
    "                         | (8192 if (L == 1 and not window and B in _A_L1_RING2) else 0)\n"
    "                         | (1024 if (_A7_D1F and L == 1 and not window and B == 1 and ps == 1) else 0)\n")
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s), "bytes (delta", len(s) - n0, ")")
