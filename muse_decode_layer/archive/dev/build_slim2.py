"""slim2: drop the dead qkv-on-wgemmc (_QWC / _QWC32, broken at T = 1 full) and 12-bit o-proj (_OPC) / _OP8S paths, their
prepare-time weight compressions (qkv_c, o_c: saves prepare time too) and knobs.  usage: python dev/build_slim2.py in.py out.py"""
import re, sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep('''        "o_c": _ct_compress(weights["o"].contiguous()),
        "qkv_c": _ct_compress(weights["qkv_gate"].contiguous()),
''', "")
m = re.search(r"        if \(_QWC and T <= 8\) or \(_QWC32 and T > 8 and T >= _QWC32\):\n(?:            [^\n]*\n|                       [^\n]*\n)+        elif _QRD and T <= 16", s)
assert m, "qwc block"
s = s[:m.start()] + "        if _QRD and T <= 16" + s[m.end():]
rep('''        assert not (_OWARM and qz is not None), "v239: _QWC needs the o-proj to zero the qkv accumulator"
''', "")
m = re.search(r"        if _OPC and T <= 8:\n            ext\.wgemmc\(\*st\[\"o_c\"\][^\n]*\n        elif _OP8S and 8 < T <= 32:\n            ext\.wgemm\([^\n]*\n        else:\n            (ext\.wgemm\([^\n]*\n)", s)
assert m, "opc block"
s = s[:m.start()] + "        " + m.group(1) + s[m.end():]
for k in ("_QWC32", "_QWC_PREW", "_OPC", "_OP8S"):
    m = re.search(r"^%s = [^\n]*\n" % re.escape(k), s, re.M)
    assert m, k
    s = s[:m.start()] + s[m.end():]
m = re.search(r"^_QWC = 0\n", s, re.M)
assert m
s = s[:m.start()] + s[m.end():]
for k in ("_QWC", "_OPC", "_OP8S", '"o_c"', '"qkv_c"'):
    left = [l for l in s.split("\n") if re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(k), l)]
    assert not left, (k, left[:3])
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
