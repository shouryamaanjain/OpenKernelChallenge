# Diff the main consumer loops of two kernels in one module: python loopdiff.py MODULE KNAME1 START1 KNAME2 START2
import sys, re, subprocess, difflib
mod = sys.argv[1]
so = f"/root/.cache/torch_extensions/py312_cu130/{mod}/{mod}.so"
lines = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout.split("\n")
funcs, cur, name = {}, None, None
for l in lines:
    m = re.search(r"Function : (\S+)", l)
    if m:
        if name: funcs[name] = cur
        name, cur = m.group(1), []
    elif cur is not None: cur.append(l)
if name: funcs[name] = cur
def body(kname, start):
    f = [v for k, v in funcs.items() if kname in k][0]
    ins = []
    for l in f:
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    # loop = from start to the backward branch targeting start
    end = None
    for a, t in ins:
        if a > start and "BRA" in t:
            mm = re.search(r"0x([0-9a-f]+)", t)
            if mm and int(mm.group(1), 16) == start: end = a
    return [(a, t) for a, t in ins if start <= a <= end]
def norm(x): return re.sub(r"\bP\d", "P", re.sub(r"UR\d+", "UR", re.sub(r"0x[0-9a-f]+", "X", re.sub(r"R\d+", "R", re.sub(r"\s+", " ", x)))))
b1 = body(sys.argv[2], int(sys.argv[3], 16)); b2 = body(sys.argv[4], int(sys.argv[5], 16))
n1 = [norm(t) for _, t in b1]; n2 = [norm(t) for _, t in b2]
print(len(n1), len(n2), difflib.SequenceMatcher(None, n1, n2).ratio())
for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, n1, n2).get_opcodes():
    if tag == "equal": continue
    print(f"--- {tag} A[{i1}:{i2}] B[{j1}:{j2}]")
    for k in range(i1, min(i2, i1 + 25)): print("   A", hex(b1[k][0]), b1[k][1][:90])
    for k in range(j1, min(j2, j1 + 25)): print("   B", hex(b2[k][0]), b2[k][1][:90])
