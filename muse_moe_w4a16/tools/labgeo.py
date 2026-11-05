"""Summarize a lab log: per variant, % change vs base per shape and a geomean over the judge's six cases
(d1 = mean of d1x2/d1/d1x4, d16 = d16/d16n, d32 = d32/d32n, v1, v16, v32). usage: python tools/labgeo.py lab.log"""
import sys, re, math
rows = {}
for line in open(sys.argv[1]):
    m = re.match(r'sum (\S+)\s*:\s*(.*)', line)
    if not m:
        continue
    shape = m.group(1)
    for part in m.group(2).split('|'):
        mm = re.match(r'\s*(\S+)\s+([\d.]+)', part)
        if mm:
            rows.setdefault(mm.group(1), {})[shape] = float(mm.group(2))
base = rows.get('base', {})
groups = {'d1': ['d1x2', 'd1', 'd1x4'], 'd16': ['d16', 'd16n'], 'd32': ['d32', 'd32n'], 'v1': ['v1'], 'v16': ['v16'], 'v32': ['v32']}
print('variant  ' + ' '.join(f'{s:>7s}' for s in base) + '  | geo6')
for v, r in rows.items():
    if v == 'base':
        continue
    ch = {s: (r[s] / base[s] - 1) * 100 for s in base if s in r}
    logs = []
    for g, ss in groups.items():
        vals = [math.log(r[s] / base[s]) for s in ss if s in r and s in base]
        if vals:
            logs.append(sum(vals) / len(vals))
    geo = (math.exp(sum(logs) / len(logs)) - 1) * 100 if logs else float('nan')
    print(f'{v:8s} ' + ' '.join(f'{ch.get(s, float("nan")):+7.1f}' for s in base) + f'  | {geo:+.2f}%')
