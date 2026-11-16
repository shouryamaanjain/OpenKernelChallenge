"""sassdiff.py A_PREFIX B_PREFIX KERNEL [--mask]: instruction-level diff of one kernel's SASS (difflib on the
instruction text without addresses / encodings). --mask also masks constant-bank and immediate address offsets, so a
pure layout shift (Params / shared-memory field offsets) compares equal."""
import re, sys, difflib
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from summarize import parse, short
def instrs(prefix, kernel, mask):
    _, f = parse(prefix)
    f = {short(k): v for k, v in f.items()}
    out = []
    for l in f[kernel]:
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*/\*", l)
        if not m: continue
        t = m.group(1).rstrip(' ;')
        t = re.sub(r"\.L_x_\d+", "L", t)
        if mask in ("all", "norm"):
            t = re.sub(r"0x[0-9a-f]+", "IMM", t)
        if mask == "norm":
            t = re.sub(r"\.reuse", "", t)
            t = re.sub(r"\bU?R\d+\b", "R", t)
            t = re.sub(r"\bU?P\d\b", "P", t)
            t = re.sub(r"\bB\d+\b", "B", t)
        else:
            t = re.sub(r"(BRA|CALL\.\S+|BSSY|BREAK|SSY|BRX)(\s+\S+,)?\s+0x[0-9a-f]+", r"\1 TGT", t)
            if mask == "cbank":
                t = re.sub(r"c\[0x0\]\[0x[0-9a-f]+\]", "c[0x0][P]", t)
        out.append(t)
    return out
a, b, k = sys.argv[1], sys.argv[2], sys.argv[3]
mask = "norm" if "--norm" in sys.argv else ("all" if "--mask" in sys.argv else ("cbank" if "--cbank" in sys.argv else None))
ia, ib = instrs(a, k, mask), instrs(b, k, mask)
if "--bag" in sys.argv:
    import collections
    ca, cb = collections.Counter(ia), collections.Counter(ib)
    for x in sorted((ca - cb).elements()): print("-", x)
    for x in sorted((cb - ca).elements()): print("+", x)
    print(f"# {k}: {len(ia)} -> {len(ib)} instructions; multiset: {sum((ca-cb).values())} only in A, {sum((cb-ca).values())} only in B (mask={mask})")
    sys.exit(0)
sm = difflib.SequenceMatcher(None, ia, ib, autojunk=False)
dels = adds = 0
for tag, i1, i2, j1, j2 in sm.get_opcodes():
    if tag == "equal": continue
    dels += i2 - i1; adds += j2 - j1
    for x in ia[i1:i2]: print("-", x)
    for x in ib[j1:j2]: print("+", x)
print(f"# {k}: {len(ia)} -> {len(ib)} instructions; {dels} removed, {adds} added (mask={mask})")
