#!/usr/bin/env python3
"""evalbuild.py NVDISASM_FILE PTXAS_LOG [TAG]
Per build: the ptxas report of every function (registers, stack, spill bytes), the LDL/STL count of every
function, and every HGMMA stage loop (innermost backward-branch loop holding HGMMA, < 2000 instructions) with its
HGMMA shape, stages per iteration (two m-tiles x 8 k-steps = 16 HGMMA per stage for run_w), LDL+STL per stage,
highest register and instructions per stage. Functions are named by a short form of their mangled name."""
import re
import sys

dis, log = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else ""


def short(name):
    if "10moe_kernel" in name:
        return "moe_kernel"
    m = re.search(r"(run_w_ni[^E]*|route_\w+?_kernel|cta_range)", name)
    if not m:
        return name[:40]
    s = m.group(1)
    t = re.search(r"run_w_niILi(\d+)E", name)
    return f"run_w_ni<{t.group(1)}>" if t else s


funcs = {}
cur = None
ins_re = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;")
lab_re = re.compile(r"^(\.L_x_\d+):")
for line in open(dis):
    if line.lstrip().startswith(".section") and ".text." in line:
        cur = short(line.split(".text.", 1)[1].split(",", 1)[0])
        funcs[cur] = []
        continue
    if cur is None:
        continue
    m = lab_re.match(line.strip())
    if m:
        funcs[cur].append(("L", m.group(1)))
        continue
    m = ins_re.match(line)
    if m:
        funcs[cur].append(("I", int(m.group(1), 16), m.group(2)))

# ptxas report
rep = {}
fn = None
for line in open(log):
    m = re.search(r"Function properties for (\S+)", line)
    if m:
        fn = short(m.group(1))
        rep.setdefault(fn, {})
        continue
    m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
    if m and fn:
        rep[fn].update(stack=int(m.group(1)), sst=int(m.group(2)), sld=int(m.group(3)))
    m = re.search(r"Used (\d+) registers", line)
    if m and fn:
        rep[fn]["regs"] = int(m.group(1))
print(f"#### {tag}")
for f, r in rep.items():
    if f in funcs or f.startswith("run_w_ni") or f == "moe_kernel":
        print(f"ptxas {f}: regs {r.get('regs')}, stack {r.get('stack')}, spill stores {r.get('sst')}, loads {r.get('sld')}")
for f, items in funcs.items():
    ins = [x for x in items if x[0] == "I"]
    nl = sum(1 for x in ins if re.match(r"(@\S+ )?(LDL|STL)", x[2]))
    if f.startswith(("moe_kernel", "run_w_ni")):
        print(f"func {f}: {len(ins)} instructions, LDL+STL {nl}")
    lab = {}
    k = 0
    for x in items:
        if x[0] == "L":
            lab[x[1]] = k
        else:
            k += 1
    for i, x in enumerate(ins):
        m = re.search(r"BRA\s+`\((\.L_x_\d+)\)", x[2])
        if not (m and m.group(1) in lab and lab[m.group(1)] <= i):
            continue
        t = lab[m.group(1)]
        body = ins[t : i + 1]
        h = [b for b in body if "HGMMA" in b[2]]
        if not h or len(body) > 2000:
            continue
        shape = sorted(set(re.search(r"HGMMA\.(\d+x\d+)x16", b[2]).group(1) for b in h))
        nst = len(h) / (8 if len(h) == 8 else 16)  # run_wide: 8 HGMMA per stage (one m-tile), run_w: 16
        ls = sum(1 for b in body if re.match(r"(@\S+ )?(LDL|STL)", b[2]))
        mr = max(int(r) for b in body for r in re.findall(r"\bR(\d+)\b", b[2]))
        print(
            f"  loop {f} {body[0][1]:x}..{x[1]:x} {shape} HGMMA {len(h)} = {nst:g} stage(s)/iter: "
            f"LDL+STL/stage {ls / nst:.1f}, maxR R{mr}, instr/stage {len(body) / nst:.1f}"
        )
