"""sasscmp.py A_PREFIX B_PREFIX: per kernel function, are the SASS encodings byte-identical? else list removed/added opcodes."""
import re, sys, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from summarize import parse, short
_, fa = parse(sys.argv[1]); _, fb = parse(sys.argv[2])
fa = {short(k): v for k, v in fa.items()}; fb = {short(k): v for k, v in fb.items()}
def enc(lines):
    out = []
    for l in lines:
        out += re.findall(r"/\* (0x[0-9a-f]{16}) \*/", l)
    return out
def ops(lines):
    c = collections.Counter()
    for l in lines:
        m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", l)
        if m: c[m.group(2)] += 1
    return c
for fn in sorted(set(fa) | set(fb)):
    short = fn
    if fn not in fa or fn not in fb:
        print(f"{short}: only in {'A' if fn in fa else 'B'}"); continue
    ea, eb = enc(fa[fn]), enc(fb[fn])
    if ea == eb:
        print(f"{short}: BYTE-IDENTICAL ({len(ea)} encoding words)")
    else:
        oa, ob = ops(fa[fn]), ops(fb[fn])
        d = {k: ob[k] - oa[k] for k in set(oa) | set(ob) if ob[k] != oa[k]}
        print(f"{short}: DIFFERS: instr {sum(oa.values())} -> {sum(ob.values())}; opcode delta {dict(sorted(d.items()))}")
