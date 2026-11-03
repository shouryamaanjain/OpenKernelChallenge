"""v428 WAD: the sibling (moe_kernel, T 2..16) charges a W-path unit cw = WC16 (156 at nv 16) and, with wadapt on (our
_MOERR bit 16) and fewer W units than CTAs, x3/2 = 234 A-cost (CA 8 per A unit = 29 A units). The moe session's H200
item timelines put an N16 W unit at ~23 A units (lab43; model 19.5 without wadapt) and WC16 was never swept on the
H200 at d16-like routings (one hot expert on the W path). WAD makes that factor a launch parameter: rr bits 32-39 =
percent (0 = the compiled x3/2), Python knob _MOEWAD -> in-job sweeps without rebuilds.
usage: python dev/build_v428.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old); assert n == cnt, (n, cnt, old[:120]); s = s.replace(old, new)


rep("int wadapt;\nint wmix;\n", "int wadapt;\nint wmix;\nint wad;\n")
rep("if (isw && nwu < (int)gridDim.x) cw = cw * 3 / 2;", "if (isw && nwu < (int)gridDim.x) cw = p.wad ? cw * p.wad / 100 : cw * 3 / 2;   // v428 WAD")
rep("p.wmix = (int)((rr >> 24) & 15);\n", "p.wmix = (int)((rr >> 24) & 15);\np.wad = (int)((rr >> 32) & 255);\n")
old = "((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24)"
n = s.count(old)
assert n >= 1, n
s = s.replace(old, old + " | (_MOEWAD << 32)")
rep("_MOEWMIX = 2\n", "_MOEWMIX = 2\n_MOEWAD = int(os.environ.get(\"MUSE_MOEWAD\", \"0\"))   # v428: sibling sparse-W cost factor % (0 = x3/2)\n")
open(dst_f, "w").write(s)
print(dst_f, len(s.encode()), "call sites", n)
