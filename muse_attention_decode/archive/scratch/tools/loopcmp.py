# Compare the innermost-loop SASS schedules of every kernel instance between two built modules.
# usage (inside the okc container): python loopcmp.py BASE_MODULE_NAME CAND_MODULE_NAME [name-substring-filter]
# prints per instance: loop length base/cand and difflib similarity of the normalized instruction sequences (1.000 = same schedule)
import sys, re, subprocess, difflib, os
def sass(mod):
    so = f"/root/.cache/torch_extensions/py312_cu130/{mod}/{mod}.so"
    return subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout.split("\n")
def funcs(lines):
    out, cur, name = {}, None, None
    for l in lines:
        m = re.search(r"Function : (\S+)", l)
        if m:
            if name: out[name] = cur
            name, cur = m.group(1), []
        elif cur is not None:
            cur.append(l)
    if name: out[name] = cur
    return out
def norm_name(n):   # drop the anonymous-namespace hash so names match across modules
    return re.sub(r"_GLOBAL__N__[0-9a-f]+_", "_GLOBAL__N__", n)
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
            if tgt < a and a - tgt >= 16 * 40:   # backward branches over >= 40 instructions
                body = [x for (aa, x) in ins if tgt <= aa <= a]
                res.append([re.sub(r"\bP\d", "P", re.sub(r"UR\d+", "UR", re.sub(r"0x[0-9a-f]+", "X", re.sub(r"R\d+", "R", re.sub(r"\s+", " ", x))))) for x in body])
    return res
b, c = funcs(sass(sys.argv[1])), funcs(sass(sys.argv[2]))
flt = sys.argv[3] if len(sys.argv) > 3 else ""
bn = {norm_name(k): v for k, v in b.items()}
def match(n):   # the candidate may carry one extra trailing template argument (a new flag): try with it dropped
    if n in bn: return n, ""
    m = re.match(r"(.*)(E(?:Lb[01]|Li\d+))(EEEv.*)", n)
    if m and m.group(1) + m.group(3) in bn: return m.group(1) + m.group(3), m.group(2)
    return None, ""
for k, v in sorted(c.items()):
    n = norm_name(k)
    if flt not in n: continue
    nb, extra = match(n)
    if nb is None: continue
    lb, lc = loops(bn[nb]), loops(v)
    if not lb and not lc: continue
    sims = []
    for x in lc:
        best = max((difflib.SequenceMatcher(None, y, x).ratio() for y in lb), default=0.0)
        sims.append((len(x), best))
    worst = min((s for _, s in sims), default=1.0)
    short = re.sub(r"_ZN\d+_GLOBAL__N__\d*", "", n)[:90]
    print(f"{worst:.3f}  loops base {len(lb)} cand {len(lc)}  {short} {('(+' + extra + ')') if extra else ''}")
