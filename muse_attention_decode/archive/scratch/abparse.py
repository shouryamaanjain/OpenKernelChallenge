# Parse the import-time A/B table from an okc check log / profile txt / json and print per-shape deltas vs column A.
# usage: python3 abparse.py <file> [dupcol]   (dupcol: 1-based column index of the duplicate of A, for the noise band)
import sys, re, json
src = open(sys.argv[1]).read()
if sys.argv[1].endswith(".json"):
    try:
        j = json.loads(src); src = json.dumps(j)
        src = src.encode().decode("unicode_escape")
    except Exception:
        pass
dup = int(sys.argv[2]) if len(sys.argv) > 2 else None
names = None
rows = []
for line in src.splitlines():
    m = re.search(r"AB (NVIDIA [^|]*?) (A:.*)$", line)
    if m:
        names = [x.strip() for x in m.group(2).split(" | ")]
        print("GPU", m.group(1)); continue
    m = re.match(r"\s*(decode|verify)\s*(\d+)\s+(sliding|full)\s+(.*)$", line)
    if m and names:
        vals = [float(x) for x in re.findall(r":\s+(-?\d+\.\d+)", m.group(4))]
        if len(vals) == len(names): rows.append((f"{m.group(1)[0]}{m.group(2)}{m.group(3)[0]}", vals))
if not rows: print("no AB table found"); sys.exit(0)
for k, n in enumerate(names): print(f"  col {k + 1}: {n}")
hdr = "shape     A      " + " ".join(f"{'c' + str(k + 1):>7s}" for k in range(1, len(names)))
print(hdr)
for sh, v in rows:
    print(f"{sh:6s} {v[0]:8.2f} " + " ".join(f"{x - v[0]:+7.2f}" for x in v[1:]) + (f"   dup {v[dup - 1] - v[0]:+.2f}" if dup else ""))
