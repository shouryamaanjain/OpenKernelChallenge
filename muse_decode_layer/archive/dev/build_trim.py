"""Release trim: drop MoE dispatch branches unreachable with the shipped knobs (_MOE8_FUSE2 = 0, _MOEH = 0).
usage: python dev/build_trim.py in.py out.py"""
import re, sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
assert re.search(r'^_MOE8_FUSE2 = int\(os.environ.get\("MUSE_MOE8_FUSE2", "0"\)\)$', s, re.M) and re.search(r'^_MOEH = 0$', s, re.M)
L = s.split("\n")
i = L.index("        if _MOE8 and T == 1 and _MOE8_FUSE2 and T <= _MOE8_MAXT:")
j = L.index("        elif True:", i)
assert j - i == 6
L[i:j + 1] = ["        if True:"]
for hy in ("            hy = _MOEH > 0 and T >= _MOEH_T and not (_XMOE and \"xmoe\" in st and T >= _XMOE_MINT)",
           "        hy = _MOEH > 0 and T <= 256 and not (_XMOE and \"xmoe\" in st)"):
    i = L.index(hy)
    del L[i]
    ind = hy[:len(hy) - len(hy.lstrip())]
    k = L.index(ind + "elif hy:", i)
    e = k + 1
    while L[e].startswith(ind + " "):
        e += 1
    assert 5 <= e - k <= 9, e - k
    del L[k:e]
s = "\n".join(L)
assert s.count("_MOEH if hy else 0, moeA if hy else _NOZERO[0])") == 2
s = s.replace("_MOEH if hy else 0, moeA if hy else _NOZERO[0])", "0, _NOZERO[0])")
assert " hy" not in s.split("def kernel_fn", 1)[1].split("\ndef ", 1)[0].replace("phy", "")
keep = {"kernel_fn", "prepare"}
while True:   # top-level helpers no longer referenced anywhere (cascade)
    dead = [d for d in re.findall(r'^def ([A-Za-z_]\w*)\(', s, re.M)
            if d not in keep and len(re.findall(r'\b' + re.escape(d) + r'\b', s)) == 1]
    if not dead:
        break
    for d in dead:
        m = re.search(r'^def ' + re.escape(d) + r'\(.*?\n(?=\S)', s, re.S | re.M)
        s = s[:m.start()] + s[m.end():].lstrip("\n")
        print("dropped", d, len(m.group(0)))
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
