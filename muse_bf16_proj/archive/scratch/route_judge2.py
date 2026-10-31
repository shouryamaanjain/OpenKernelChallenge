# Judge evidence per (shape, route) over every saved judged run (profiles/, scratch/runs29/, scratch/runs31/):
# per route the mean / std / count of SGLang / ours on that run's node (paired median per shape). usage: [--min N]
import json, re, glob, sys, collections, statistics as stt, os
minn = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--min" else 1
rows = collections.defaultdict(list)
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs29/*.json') + glob.glob('scratch/runs31/*.json')
seen = set()
for f in sorted(files):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    r = d.get('result', d) if isinstance(d, dict) else {}
    if not isinstance(r, dict): continue
    bs = r.get('benchmarks') or [x for x in r.get('records', []) if isinstance(x, dict) and x.get('event') == 'benchmark']
    if not bs: continue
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
        if p: rows[(k, p)].append(b['baseline_ns'] / b['median_ns'])
byshape = collections.defaultdict(list)
for (k, p), v in rows.items():
    if len(v) >= minn:
        byshape[k].append((stt.mean(v), stt.pstdev(v) / max(1, len(v) - 1) ** 0.5 if len(v) > 1 else 0.0, len(v), p))
for k in sorted(byshape, key=lambda s: (int(s.split('=')[1]), s)):
    l = sorted(byshape[k], reverse=True)
    print(f"{k:16s} " + ' || '.join(f"{s:.3f}+-{e:.3f} x{n} {p[:48]}" for s, e, n, p in l[:5]))
