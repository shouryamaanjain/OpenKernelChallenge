# Print the backward-branch loops (>= 40 instructions) of every kernel whose name contains a filter, in one module,
# with instruction counts and opcode histograms (inside the okc container): python kloops.py MODULE FILTER [FILTER2]
import sys, re, subprocess, difflib, collections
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
def loops(f):
    ins = []
    for l in f:
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
        if m: ins.append((int(m.group(1), 16), m.group(2)))
    res = []
    for i, (a, t) in enumerate(ins):
        mm = re.search(r"0x([0-9a-f]+)", t) if "BRA" in t else None
        if mm:
            tgt = int(mm.group(1), 16)
            if tgt < a and a - tgt >= 16 * 40:
                res.append((tgt, a, [x for (aa, x) in ins if tgt <= aa <= a]))
    return res, len(ins)
def norm(x): return re.sub(r"\bP\d", "P", re.sub(r"UR\d+", "UR", re.sub(r"0x[0-9a-f]+", "X", re.sub(r"R\d+", "R", re.sub(r"\s+", " ", x)))))
sel = {}
for k, v in funcs.items():
    for flt in sys.argv[2:]:
        if flt in k: sel[k] = v
allloops = {}
for k, v in sorted(sel.items()):
    ls, n = loops(v)
    short = re.sub(r"_ZN\d+_GLOBAL__N__[0-9a-f]+_\d*", "", k)[:110]
    print(f"{short}  total {n} instr")
    for (a, b, body) in ls:
        ops = collections.Counter(re.split(r"[ .]", re.sub(r"^@!?U?P\w+\s+", "", x.strip()))[0] for x in body)
        top = " ".join(f"{o}:{c}" for o, c in ops.most_common(14))
        print(f"   loop {a:#x}-{b:#x}: {len(body)} instr | {top}")
        allloops[(short, a)] = [norm(x) for x in body]
