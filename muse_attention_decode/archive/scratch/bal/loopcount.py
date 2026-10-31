import re, sys
for f in sys.argv[1:]:
    lines = open(f).read().split("\n")
    ins = []
    for l in lines:
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    addr = {a: i for i, (a, _) in enumerate(ins)}
    dep = [i for i, (a, t) in enumerate(ins) if "WARPGROUP.DEPBAR" in t]
    last = dep[-1]
    # backward branch after the last depbar
    for j in range(last, len(ins)):
        m = re.search(r"BRA (?:`\(\.L_x_\d+\)|0x([0-9a-f]+))", ins[j][1])
        if "BRA" in ins[j][1]:
            mm = re.search(r"0x([0-9a-f]+)", ins[j][1])
            if mm and int(mm.group(1), 16) < ins[j][0]:
                top = addr.get(int(mm.group(1), 16))
                body = ins[top:j + 1]
                print(f, "loop", hex(ins[top][0]), "-", hex(ins[j][0]), "instructions", len(body),
                      "LDS", sum("LDS" in t for _, t in body), "MOV", sum(" MOV" in " " + t for _, t in body),
                      "BAR", sum("BAR" in t for _, t in body), "BRA", sum("BRA" in t for _, t in body))
                break
