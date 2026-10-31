"""Side-by-side judge profiles of two runs (okc status --json files or saved profiles/*.json):
per scored case, each run's kernels by GPU time (summed per kernel name), totals, and the per-shape times.
usage: python dev/cmp_profiles.py A.json B.json [--names NAME_A NAME_B]"""
import json, re, sys


def load(path):
    d = json.load(open(path))
    profs = d.get("profiles") or [r for r in ((d.get("result") or {}).get("records") or []) if r.get("event") == "profile"]
    benches = d.get("benchmarks") or [r for r in ((d.get("result") or {}).get("records") or []) if r.get("event") == "benchmark"]
    out = {}
    for p in profs:
        c = p.get("case") or {}
        key = (c.get("load"), c.get("layer"))
        ks = []
        for line in (p.get("report") or "").split("\n")[1:]:
            m = re.match(r"(.*?)\s+([0-9.]+) µs\s+([0-9.]+)%\s+(\d+)\s*$", line)
            if m and not line.startswith("total"):
                ks.append((m.group(1).strip()[:58], float(m.group(2)), int(m.group(4))))
        out[key] = ks
    times = {}
    for b in benches:
        c = b.get("case") or {}
        times[(c.get("load"), c.get("layer"))] = (b.get("median_ns") or 0) / 1e3
    return out, times


a, ta = load(sys.argv[1])
b, tb = load(sys.argv[2])
na, nb = (sys.argv[4], sys.argv[5]) if "--names" in sys.argv else ("A", "B")
for key in a:
    if key not in b:
        continue
    print(f"== {key[0]} {key[1]}: shape time {na} {ta.get(key, 0):.1f} us | {nb} {tb.get(key, 0):.1f} us")
    ka = sorted(a[key], key=lambda r: -r[1]); kb = sorted(b[key], key=lambda r: -r[1])
    for i in range(max(len(ka), len(kb))):
        l = f"{ka[i][1]:6.1f} {ka[i][0]:58s}" if i < len(ka) else " " * 65
        r = f"{kb[i][1]:6.1f} {kb[i][0]:58s}" if i < len(kb) else ""
        print(f"   {l} | {r}")
    print(f"   {sum(x[1] for x in ka):6.1f} {'(sum of kernel GPU time)':58s} | {sum(x[1] for x in kb):6.1f}")
