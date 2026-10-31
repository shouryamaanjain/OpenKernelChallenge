import re, sys, collections
def loop_ops(f):
    ins = []
    for l in open(f).read().split("\n"):
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    addr = {a: i for i, (a, _) in enumerate(ins)}
    dep = [i for i, (a, t) in enumerate(ins) if "WARPGROUP.DEPBAR" in t]
    last = dep[-1]
    for j in range(last, len(ins)):
        if "BRA" in ins[j][1]:
            mm = re.search(r"0x([0-9a-f]+)", ins[j][1])
            if mm and int(mm.group(1), 16) < ins[j][0]:
                return ins[addr[int(mm.group(1), 16)]:j + 1]
for f in sys.argv[1:]:
    body = loop_ops(f)
    c = collections.Counter()
    for _, t in body:
        op = re.sub(r"^@!?U?P\w+\s+", "", t).split()[0]
        for key in ("BSSY", "BSYNC", "WARPSYNC", "R2UR", "VOTE", "SHFL", "MUFU", "HMNMX2", "HFMA2", "F2FP", "QGMMA", "LDSM", "STSM", "SYNCS", "BAR", "UIADD3", "ULEA", "UMOV"):
            if op.startswith(key): c[key] += 1
    print(f.split("/")[-1], len(body), dict(c))
