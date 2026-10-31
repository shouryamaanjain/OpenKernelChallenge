import re, sys, collections
def loop_ops(f):
    lines = open(f).read().split("\n")
    ins = []
    for l in lines:
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    addr = {a: i for i, (a, _) in enumerate(ins)}
    dep = [i for i, (a, t) in enumerate(ins) if "WARPGROUP.DEPBAR" in t]
    last = dep[-1]
    for j in range(last, len(ins)):
        if "BRA" in ins[j][1]:
            mm = re.search(r"0x([0-9a-f]+)", ins[j][1])
            if mm and int(mm.group(1), 16) < ins[j][0]:
                top = addr[int(mm.group(1), 16)]
                return ins[top:j + 1]
a, b = loop_ops(sys.argv[1]), loop_ops(sys.argv[2])
def op(t):
    t = re.sub(r"^@!?U?P\d+\s+", "", t)
    return t.split()[0]
ca = collections.Counter(op(t) for _, t in a); cb = collections.Counter(op(t) for _, t in b)
for k in sorted(set(ca) | set(cb), key=lambda k: -(cb[k] - ca[k])):
    if ca[k] != cb[k]: print(f"{k:40s} {ca[k]:4d} {cb[k]:4d} {cb[k]-ca[k]:+4d}")
