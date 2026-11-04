# Per-shape mean(variant columns) - mean(reference columns) from an A/B log:
#   python3 abcmp.py <log> <variant cols, e.g. 2,4,6,8> <reference cols, e.g. 1,3,5,7>   (1-based)
import sys, re, json, statistics as st
src = open(sys.argv[1]).read()
var = [int(x) for x in sys.argv[2].split(",")]; ref = [int(x) for x in sys.argv[3].split(",")]
names, rows = None, []
for line in src.splitlines():
    m = re.search(r"AB (NVIDIA [^|]*?) (A:.*)$", line)
    if m: names = [x.strip() for x in m.group(2).split(" | ")]; continue
    m = re.match(r"\s*(decode|verify)\s*(\d+)\s+(sliding|full)\s+(FIXED )?(.*)$", line)
    if m and names:
        vals = [float(x) for x in re.findall(r":\s+(-?\d+\.\d+)", m.group(5))]
        if len(vals) == len(names): rows.append((f"{m.group(1)[0]}{m.group(2)}{m.group(3)[0]}{'F' if m.group(4) else ''}", vals))
lev = {"d1s": 2.10, "v1s": 1.72, "d1f": 0.73, "v1f": 0.60, "d16s": 0.45, "v16s": 0.39, "d32s": 0.25, "v32s": 0.22, "d16f": 0.156, "v16f": 0.135, "d32f": 0.087, "v32f": 0.078}
tot = 0.0
print("var cols", [names[c - 1] for c in var][:2], "... ref cols", [names[c - 1] for c in ref][:2], "...")
for sh, v in rows:
    a = [v[c - 1] for c in var]; b = [v[c - 1] for c in ref]
    d = st.mean(a) - st.mean(b)
    spread = (max(b) - min(b)) if len(b) > 1 else 0.0
    est = -d * lev.get(sh, 0.0)
    if sh in lev: tot += est
    print(f"{sh:6s} var {st.mean(a):8.2f} ref {st.mean(b):8.2f}  diff {d:+6.2f}  (ref spread {spread:.2f}, var spread {max(a) - min(a):.2f})  est score {est:+.3f}%")
print(f"estimated score change (sum over scored shapes): {tot:+.3f}%")
