# Layer knob (attention session): MUSE_A7PKD1F (default 0 = today). 1: A7's pre-wait K/V gather (PDLKV) also at d1 f (B 1, L 1,
# full) -- today tma bit 17 (= PDLKV OFF) is set for every B < _A7_PDLKV_MINB (17). Since A7_CARVE1 the d1 f A7 CTAs co-reside
# with the T 1 qkv (start ~2 us instead of 10), so their first-tile gathers can overlap it. Python-only.
# usage: python3 mk_pkd1f.py <in.py> <out.py>
import sys
s = open(sys.argv[1]).read(); n0 = len(s)
def rep(old, new, count=1):
    global s
    n = s.count(old); assert n == count, (n, old[:120]); s = s.replace(old, new)
rep('_A7_PDLKV_MINB = int(os.environ.get("MUSE_A7PDLKV_MINB", "17"))\n',
    '_A7_PDLKV_MINB = int(os.environ.get("MUSE_A7PDLKV_MINB", "17"))\n_A7_PKD1F = int(os.environ.get("MUSE_A7PKD1F", "0"))\n')
rep("(int(use_pdl) << 16) | ((1 << 17) if B < _A7_PDLKV_MINB else 0)\n",
    "(int(use_pdl) << 16) | ((1 << 17) if (B < _A7_PDLKV_MINB and not (_A7_PKD1F and B == 1 and L == 1 and not window)) else 0)\n")
open(sys.argv[2], "w").write(s); print("wrote", sys.argv[2], len(s), "delta", len(s) - n0)
