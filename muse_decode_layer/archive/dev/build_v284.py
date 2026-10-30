# v284 = v274 with the layer's MoE kernel rebased from the moe session's v141 onto their v150c by a three-way merge
# (base = sibling v141 through the build_v173b adapter, ours = v274's MOE_SRC, theirs = sibling v150c through the
# same adapter; one conflict: v150c's AWMIX block kept (compiled out unless -DAWMIX), the layer's WMIX code kept),
# + knob _MOEX bit 3: the v150c production extras -DWU2 -DWSLOTU -DMOE_SUSP.
# usage: python build_v284.py sub_v274.py merged.cu sub_v284.py
import re, sys
SRC, MERGED, DST = sys.argv[1:4]
s = open(SRC).read()
m = open(MERGED).read()
# resolve the single conflict: keep theirs' AWMIX block, drop theirs' trailing '#ifdef WFIRST' + its 2 comment lines
i = m.index("<<<<<<< ours.cu\n")
j = m.index("=======\n", i)
k = m.index(">>>>>>> theirs.cu\n", j)
theirs = m[j + len("=======\n"):k]
cut = theirs.index("#ifdef WFIRST\n")
awmix = theirs[:cut]
assert awmix.startswith("#if defined(AWMIX)") and awmix.rstrip().endswith("#endif"), awmix[:80]
m = m[:i] + awmix + m[k + len(">>>>>>> theirs.cu\n"):]
assert "<<<<<<<" not in m and ">>>>>>>" not in m and "=======\n" not in m
# v150c wraps the routing count + the amax block in '#ifndef CNTATOM ... #endif'; the layer's '#ifdef MOE_HYB' around
# the amax block took the place of that closing #endif in the merge: restore it after the MOE_HYB block
a = m.index("#ifndef CNTATOM\n#ifdef CMPCT\n")
b = m.index("#ifdef MOE_HYB\n  if (p.amax > 0) {", a)
c = m.index("#endif\n", b) + len("#endif\n")
assert m[c:].startswith("#ifdef EDISP4"), m[c:c + 40]
m = m[:c] + "#endif  // CNTATOM\n" + m[c:]
mm = re.search(r'^MOE_SRC\s*=\s*r"""(.*?)"""', s, re.S | re.M)
assert mm
s = s[:mm.start(1)] + m + s[mm.end(1):]


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


rep('''    if x & 1:
        f = f + ["-DNOCNT"]''', '''    if x & 1:
        f = f + ["-DNOCNT"]
    if x & 8:   # v284: the moe session's v150c production extras
        f = f + ["-DWU2", "-DWSLOTU", "-DMOE_SUSP"]''')
s = re.sub(r'"muse_layer_v274(_attn|_px|_m8)?"', lambda mo: f'"muse_layer_v284{mo.group(1) or ""}"', s)
s = s.replace('load_inline("muse_layer_v268_moe"', 'load_inline("muse_layer_v284_moe"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
