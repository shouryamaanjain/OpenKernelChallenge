#!/usr/bin/env python3
"""li_extract.py NVDISASM_GI_FILE FUNC_SUBSTR OUT
Parse `nvdisasm -gi -c` output: keep one function, write one line per instruction:
  ADDR<TAB>INSTRUCTION<TAB>LOCATION-CHAIN
where the chain is innermost-first `file:line<file:line<...` with short file names
(E = nvfp4_experts.cuh, P = nvfp4_experts_ptx.cuh, L = _launch, R = _routes, other basenames as is).
Labels (.L_x_N:) are kept as their own lines."""
import re
import sys

SHORT = {
    "nvfp4_experts.cuh": "E",
    "nvfp4_experts_ptx.cuh": "P",
    "nvfp4_experts_launch.cuh": "L",
    "nvfp4_experts_routes.cuh": "R",
}
loc_re = re.compile(r'File "([^"]+)", line (\d+)')
ins_re = re.compile(r"^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;?\s*(/\*.*)?$")
lab_re = re.compile(r"^(\.L_x_\d+):")


def short(path):
    b = path.rsplit("/", 1)[-1]
    return SHORT.get(b, b)


def main():
    src, fsub, out = sys.argv[1:4]
    inside = False
    loc = ""
    chain = []
    in_block = False
    rows = []
    for line in open(src):
        if line.lstrip().startswith(".section") and ".text." in line:
            inside = fsub in line
            continue
        if not inside:
            continue
        if "//##" in line:
            # consecutive //## lines: innermost first, each line's first location is the next level out
            locs = loc_re.findall(line)
            if not in_block:
                chain = []
                in_block = True
            if locs:
                chain.append(f"{short(locs[0][0])}:{locs[0][1]}")
            loc = "<".join(chain)
            continue
        in_block = False
        m = lab_re.match(line.strip())
        if m:
            rows.append(f"{m.group(1)}:")
            continue
        m = ins_re.match(line)
        if m:
            ins = m.group(2).strip().rstrip(";").strip()
            rows.append(f"{m.group(1)}\t{ins}\t{loc}")
    with open(out, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(out, len(rows))


main()
