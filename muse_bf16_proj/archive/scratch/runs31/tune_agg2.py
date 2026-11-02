# Per (layer, m) and candidate over H200 logs: mean round-1 delta to the run's best listed candidate, appearances, picks.
# Prune hint: candidates that appeared >= 4 times, were never picked, and average >= THR us behind.
#   python3 scratch/runs31/tune_agg2.py <base.py> <logs...>
import ast, re, sys, collections, os
THR = float(os.environ.get('THR', '0.25'))
src = open(sys.argv[1]).read()
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
st = collections.defaultdict(lambda: collections.defaultdict(list)); picks = collections.defaultdict(collections.Counter)
for f in sys.argv[2:]:
    for line in open(f, errors='ignore'):
        g = re.match(r"\[tune\] (\w+) m=(\d+): (.*) -> (\(.*\))\s*$", line.strip())
        if not g: continue
        key = (g.group(1), int(g.group(2))); body = g.group(3).split(' | 2nd:')[0]
        t = []
        for c, v in re.findall(r"(\('[a-z0-9]+', [^|]*?\)) ([0-9.]+)(?: \||$)", body):
            try: t.append((ast.literal_eval(c), float(v)))
            except Exception: pass
        if not t: continue
        best = min(v for _, v in t)
        for c, v in t: st[key][c].append(v - best)
        picks[key][ast.literal_eval(g.group(4))] += 1
for key in sorted(st):
    if key not in cd: continue
    rows = []
    for c in cd[key]:
        d = st[key].get(c, [])
        rows.append((c, len(d), sum(d) / len(d) if d else float('nan'), picks[key][c]))
    prune = [r for r in rows if r[1] >= 4 and r[3] == 0 and r[2] >= THR]
    print(f"{key}: {len(cd[key])} cands; prune {len(prune)}")
    for c, n, mu, p in sorted(rows, key=lambda r: (r[2] != r[2], r[2])):
        tag = ' PRUNE' if (n >= 4 and p == 0 and mu >= THR) else ''
        print(f"    {str(c)[:60]:60s} n {n:2d} mean +{mu:.2f} picks {p}{tag}")
