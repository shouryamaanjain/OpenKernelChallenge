"""Per-shape comparison of scored runs (profiles/<sub>.<job>.json, the judge's result JSON) against a reference run.
Prints each run's speedup per shape (the judge's paired ratio), its ratio to the reference, the run's geomean, and
per-shape medians (median_ns) for a timing view.
usage: python tools/runcmp.py ref.json other.json [other2.json ...]   (globs fine; 'latest:sub_v285' picks the newest)"""
import glob, json, math, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["d1", "d16", "d32", "v1", "v16", "v32"]


def resolve(arg):
    if arg.startswith("latest:"):
        fs = sorted(glob.glob(os.path.join(ROOT, "profiles", arg[7:] + ".*.json")), key=os.path.getmtime)
        if not fs:
            sys.exit(f"no result for {arg}")
        return fs[-1]
    return arg


def load(path):
    d = json.load(open(path))
    b = sorted(d["benchmarks"], key=lambda x: x["index"])
    return {"sp": [x["speedup"] for x in b], "ns": [x["median_ns"] / 1e3 for x in b], "geo": d["summary"]["speedup"],
            "ci": d["summary"].get("speedup_ci")}


ref_path = resolve(sys.argv[1])
ref = load(ref_path)
print(f"{'run':38s} {'geo':>7s} " + " ".join(f"{n:>13s}" for n in NAMES))
print(f"{os.path.basename(ref_path)[:38]:38s} {ref['geo']:7.4f} " + " ".join(f"{s:6.3f} {t:6.1f}" for s, t in zip(ref["sp"], ref["ns"])))
for a in sys.argv[2:]:
    p = resolve(a)
    r = load(p)
    rel = [s / s0 for s, s0 in zip(r["sp"], ref["sp"])]
    print(f"{os.path.basename(p)[:38]:38s} {r['geo']:7.4f} " + " ".join(f"{s:6.3f} {t:6.1f}" for s, t in zip(r["sp"], r["ns"])))
    print(f"{'   vs ref':38s} {r['geo'] / ref['geo']:7.4f} " + " ".join(f"{x:13.4f}" for x in rel))
