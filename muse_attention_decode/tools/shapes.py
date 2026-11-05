# Per-shape times (us) from okc check/submit JSON files: baseline / speedup, side by side.
import json, sys
cols = []
for f in sys.argv[1:]:
    d = json.load(open(f))
    r = d.get('result', d)
    t = {}
    for x in r.get('records', []):
        if 'baseline_ns' in x and 'speedup' in x:
            c = x['case']
            t[(c['load'], c['layer'])] = x['baseline_ns'] / 1000 / x['speedup']
    cols.append((f.split('/')[-1].replace('check_', '').replace('.json', ''), r.get('speedup'), t))
keys = list(cols[0][2].keys())
print(f"{'shape':22s}" + "".join(f"{n[:14]:>15s}" for n, _, _ in cols))
for k in keys:
    print(f"{k[0] + ' ' + k[1]:22s}" + "".join(f"{c[2].get(k, float('nan')):15.2f}" for c in cols))
print(f"{'speedup':22s}" + "".join(f"{(s or 0):15.4f}" for _, s, _ in cols))
