# Per-shape official times of several result JSONs (profiles/*.json): python offcmp.py file1.json file2.json ...
import json, sys, math
names = ["d1s", "d1f", "d16s", "d16f", "d32s", "d32f", "v1s", "v1f", "v16s", "v16f", "v32s", "v32f"]
rows = []
for f in sys.argv[1:]:
    d = json.load(open(f))
    b = d["benchmarks"]
    t = [x["median_ns"] / 1000 for x in b]
    base = [x["baseline_ns"] / 1000 for x in b]
    sp = d.get("summary", {}).get("speedup")
    rows.append((f.split("/")[-1][:28], sp, t, base))
print(f"{'file':28s} {'score':>7s} " + " ".join(f"{n:>7s}" for n in names))
for n, sp, t, base in rows:
    print(f"{n:28s} {sp if sp else 0:7.4f} " + " ".join(f"{v:7.2f}" for v in t))
