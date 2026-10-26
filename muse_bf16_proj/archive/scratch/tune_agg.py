# aggregate [tune] lines over judge logs: per (layer, m) and candidate, mean delta to the run's best and win count
import re, sys, glob, collections
runs = sys.argv[1:]
stats = collections.defaultdict(lambda: collections.defaultdict(list))
for f in runs:
    for line in open(f):
        if not line.startswith('[tune]') or '->' not in line: continue
        mm = re.match(r'\[tune\] (\S+) m=(\d+): (.*) -> (.*)$', line.strip())
        if not mm: continue
        layer, m, body = mm.group(1), int(mm.group(2)), mm.group(3)
        parts = [p.strip() for p in body.split(' | ')]
        vals = []
        for p in parts:
            k = p.rfind(' ')
            vals.append((p[:k], float(p[k + 1:])))
        best = min(v for _, v in vals)
        for c, v in vals: stats[(layer, m)][c].append(v - best)
for key in sorted(stats, key=lambda k: (k[1], k[0])):
    rows = sorted(stats[key].items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
    print(f"{key[0]:9s} m={key[1]:<3d} " + " | ".join(f"{c} +{sum(d)/len(d):.2f} (n{len(d)}, wins {sum(1 for x in d if x == 0)})" for c, d in rows[:4]))
