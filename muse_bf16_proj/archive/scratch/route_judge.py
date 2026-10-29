# Judge evidence per (shape, route) over every saved judged run: speedup = SGLang / ours on that run (node-normalized).
# usage: python3 scratch/route_judge.py [min_version]
import json, re, glob, sys, collections, statistics as stt, os
minv = int(sys.argv[1]) if len(sys.argv) > 1 else 80
rows = collections.defaultdict(list)
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs29/v1*.json')
seen = set()
for f in sorted(files):
    try: d = json.load(open(f))
    except Exception: continue
    r = d.get('result', d) if isinstance(d, dict) else {}
    if not isinstance(r, dict): continue
    bs = r.get('benchmarks') or [x for x in r.get('records', []) if isinstance(x, dict) and x.get('event') == 'benchmark']
    if not bs: continue
    m = re.search(r'v(\d+)', os.path.basename(f)); ver = int(m.group(1)) if m else 0
    if ver < minv: continue
    log = r.get('log_tail') or ''
    lf = f.replace('.json', '.log')
    if not log and os.path.exists(lf): log = open(lf, errors='ignore').read()
    picks = dict(re.findall(r'\[tune\] (\w+ m=\d+):.*-> (\(.*\))', log))
    key = tuple(round(b['median_ns']) for b in bs)
    if key in seen: continue
    seen.add(key)
    for b in bs:
        c = b['case']; k = f"{c['layer']} m={c['m']}"
        p = picks.get(k)
        if p: rows[(k, p)].append((b['baseline_ns'] / b['median_ns'], os.path.basename(f)[:22]))
byshape = collections.defaultdict(list)
for (k, p), v in rows.items(): byshape[k].append((stt.mean(s for s, _ in v), len(v), p))
for k in sorted(byshape, key=lambda s: (int(s.split('=')[1]), s)):
    l = sorted(byshape[k], reverse=True)
    print(k, ' || '.join(f"{s:.3f} x{n} {p[:46]}" for s, n, p in l[:4]))
