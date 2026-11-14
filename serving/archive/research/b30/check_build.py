"""Batch 30: checks of the o1 CPU builds (run after compile/build.sh, inside okc-serve, GPU hidden):
LOCAL / REG per build, ptxas warnings (wgmma serialization, spills), full / rows8 / rows32 SASS against wt-b, code
size, and per wide NV the registers of the overlap stages (the HGMMA cluster with epilogue stores between groups)."""
import re
import subprocess
import sys

C = "/work/serving/research/b30/compile"
V = sys.argv[1] if len(sys.argv) > 1 else "o2"
B29 = "/work/serving/research/b29/compile/base"
OBJ = "/usr/local/cuda/bin/cuobjdump"


def sass(path):
    return subprocess.run([OBJ, "-sass", path], capture_output=True, text=True).stdout


def norm(text):
    out = []
    for l in text.splitlines():
        if re.match(r"\s+/\*[0-9a-f]{4,6}\*/", l):
            out.append(re.sub(r"\s+/\*.*\*/", "", re.sub(r"/\*[0-9a-f]{4,6}\*/", "", l, count=1)).rstrip())
    return out


def kernel_ins(text):
    lines = text.splitlines()
    s = next(i for i, l in enumerate(lines) if "Function" in l and "moe_kernel" in l)
    e = next((i for i in range(s + 1, len(lines)) if lines[i].lstrip().startswith("Function")), len(lines))
    return [l for l in lines[s:e] if re.match(r"\s+/\*[0-9a-f]{4,6}\*/", l)]


def res(path):
    r = subprocess.run([OBJ, "-res-usage", path], capture_output=True, text=True).stdout
    m = re.search(r"moe_kernel.*?\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", r, re.S)
    return m.group(1) if m else "?"


ok = True
for b in ("route_rows", "full", "rows8", "rows32"):
    log = open(f"{C}/{V}/{b}.log").read()
    warns = [l.strip() for l in log.splitlines() if re.search(r"warning|C75\d\d|serializ", l, re.I)]
    spill = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    print(f"{V} {b}: {res(f'{C}/{V}/{b}.o')}; spills {sorted(set(spill))}; ptxas warnings {len(warns)}")
    for w in warns[:6]:
        print("    ", w[:200])
    if b != "route_rows":
        base = f"{B29}/{b}.o" if b == "full" else f"{C}/base/{b}.o"
        same = norm(sass(base)) == norm(sass(f"{C}/{V}/{b}.o"))
        ok &= same
        print(f"    SASS identical to wt-b: {same}")
ins_b = kernel_ins(sass(f"{B29}/route_rows.o"))
ins_o = kernel_ins(sass(f"{C}/{V}/route_rows.o"))
print(f"route_rows moe_kernel: {len(ins_b)} -> {len(ins_o)} instructions (+{(len(ins_o) - len(ins_b)) * 16 / 1024:.1f} KB)")
mx = max(int(r) for l in ins_o for r in re.findall(r"\bR(\d+)\b", l))
print(f"route_rows max register index {mx} (consumer budget 224 via setmaxnreg; wt-b: "
      f"{max(int(r) for l in ins_b for r in re.findall(r'R(\d+)', l))})")
for nv in (80, 96, 112, 128):
    idx = [i for i, l in enumerate(ins_o) if f"HGMMA.64x{nv}x16" in l]
    # clusters: runs of HGMMAs at most 400 instructions apart
    clusters, cur = [], [idx[0]]
    for i in idx[1:]:
        if i - cur[-1] > 400:
            clusters.append(cur)
            cur = [i]
        else:
            cur.append(i)
    clusters.append(cur)
    desc = []
    for cl in clusters:
        seg = ins_o[cl[0]: cl[-1] + 1]
        st = sum(1 for l in seg if re.search(r"\b(STS|STG|ST)\.", l) or " STS" in l or " STG" in l)
        regs = {int(r) for l in seg for r in re.findall(r"\bR(\d+)\b", l)}
        desc.append(f"{len(cl)} HGMMA over {cl[-1] - cl[0] + 1} instrs, {st} stores between, {len(regs)} distinct regs "
                    f"(max R{max(regs)})")
    print(f"NV {nv}: " + " | ".join(desc))
print("RESULT:", "token builds identical" if ok else "TOKEN BUILD SASS CHANGED")
sys.exit(0 if ok else 1)
