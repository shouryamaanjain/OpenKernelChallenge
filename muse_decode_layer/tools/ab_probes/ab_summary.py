"""Summarize H200 A/B probe logs: per-variant load speedups and geomean vs A (and vs B), from the 'AB speedup' lines.
python ab_summary.py profiles/sub_ab20.<job>.log [...]"""
import sys, re, math
for f in sys.argv[1:]:
    txt = open(f).read()
    print("==", f)
    rows = re.findall(r"AB speedup (\S+) over A: (.*?) \| geomean ([\d.]+)", txt)
    base = None
    for name, loads, gm in rows:
        d = dict(re.findall(r"(decode \d+|verify \d+) ([\d.]+)", loads))
        d = {k: float(v) for k, v in d.items()}
        if name == "B":
            base = d
        rel = ""
        if base and name != "B":
            g = math.exp(sum(math.log(d[k] / base[k]) for k in d) / len(d))
            rel = f" | vs B {g:.4f} (" + " ".join(f"{k.split()[0][0]}{k.split()[1]} {d[k] / base[k]:.3f}" for k in d) + ")"
        print(f"  {name:6s} gm {float(gm):.4f}  " + " ".join(f"{k.split()[0][0]}{k.split()[1]} {v:.3f}" for k, v in d.items()) + rel)
    shp = re.findall(r"AB (decode \d+|verify \d+)\s+(sliding|full)\s*: A\s+([\d.]+)\s+B\s+([\d.]+)", txt)
    if shp:
        print("  per shape A -> B (us): " + ", ".join(f"{l.split()[0][0]}{l.split()[1]}{s[0]} {a}->{b}" for l, s, a, b in shp))
