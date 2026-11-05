# Aggregate tonight's knob A/B checks (sub_ab163..191 + resubmits): per knob setting, per shape, mean delta vs the
# reference columns of the same check (column A and the duplicate column), pooled over checks.
# usage: python3 agg.py jobs.txt [jobs2.txt ...]
import sys, re, json, subprocess, statistics as st, collections

LEV = {"d1s": 1.86, "v1s": 1.62, "d1f": 0.65, "v1f": 0.56, "d16s": 0.455, "v16s": 0.41, "d32s": 0.26, "v32s": 0.24,
       "d16f": 0.16, "v16f": 0.14, "d32f": 0.09, "v32f": 0.08}   # % score per us (judge time)
DUPS = {"Q_QPD=5", "D1F_DT=False", "HS_DT=True"}                   # settings equal to the base (reference columns)
jobs = []
for f in sys.argv[1:]:
    for line in open(f):
        m = re.match(r"(ab\d+)\s+([0-9a-f]{16})\s*$", line.strip())
        if m: jobs.append(m.groups())
# the resubmitted ids replace the refunded ones (later file wins)
byab = {}
for ab, j in jobs: byab[ab] = j
deltas = collections.defaultdict(lambda: collections.defaultdict(list))
official = []
ndone = 0
for ab, j in sorted(byab.items()):
    out = subprocess.run(["okc", "status", j, "--json"], capture_output=True, text=True).stdout
    try: d = json.loads(out)
    except Exception: continue
    r = d.get("result") or {}
    if d.get("status") != "done" or r.get("status") != "ok": continue
    ndone += 1
    official.append((ab, r.get("speedup"), (r.get("machine") or {}).get("node")))
    src = r.get("log_tail") or ""
    names, rows = None, []
    for line in src.splitlines():
        m = re.search(r"AB (NVIDIA [^|]*?) (A:.*)$", line)
        if m: names = [x.strip() for x in m.group(2).split(" | ")]; continue
        m = re.match(r"\s*(decode|verify)\s*(\d+)\s+(sliding|full)\s+(.*)$", line)
        if m and names:
            vals = [float(x) for x in re.findall(r":\s+(-?\d+\.\d+)", m.group(4))]
            if len(vals) == len(names): rows.append((f"{m.group(1)[0]}{m.group(2)}{m.group(3)[0]}", vals))
    if not rows: continue
    labels = [n.split(":", 1)[1] if ":" in n else n for n in names]
    ref = [k for k, lab in enumerate(labels) if k == 0 or lab in DUPS]
    for sh, v in rows:
        base = st.mean(v[k] for k in ref)
        for k, lab in enumerate(labels):
            if k in ref: continue
            deltas[lab][sh].append(v[k] - base)
        if len(ref) > 1: deltas["(dup - A)"][sh].append(v[ref[1]] - v[ref[0]])
print(f"checks parsed: {ndone}")
print("official speedups of the checks (variant A = v596 config):", ", ".join(f"{a} {s:.4f}" for a, s, _ in official if s))
shapes = list(LEV)
print(f"{'setting':34s} n  " + " ".join(f"{s:>6s}" for s in shapes) + "   est%")
for lab in sorted(deltas):
    row = deltas[lab]
    n = max(len(x) for x in row.values())
    means = {s: (st.mean(row[s]) if row.get(s) else float("nan")) for s in shapes}
    est = -sum(LEV[s] * means[s] for s in shapes if row.get(s))
    print(f"{lab[:34]:34s} {n:2d} " + " ".join(f"{means[s]:+6.2f}" for s in shapes) + f"  {est:+.2f}")
