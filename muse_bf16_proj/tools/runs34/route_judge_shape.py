# judge evidence per route for one shape: n runs where the route was the pick, mean ratio (SGLang / ours, same node),
# implied us at the shape's median SGLang time.   python3 scratch/runs34/route_judge_shape.py <layer> <m> [route substrings...]
import json, re, glob, sys, collections, statistics as stt, os, ast
layer, m = sys.argv[1], int(sys.argv[2])
rows = collections.defaultdict(list); base = []
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs*/*.json') + glob.glob('scratch/runs34/profiles/*.json')
seen = set()
for f in sorted(set(files)):
    if f.endswith('.submit.json'): continue
    try: d = json.load(open(f))
    except Exception: continue
    r = d.get('result', d) if isinstance(d, dict) else {}
    if not isinstance(r, dict): continue
    bs = r.get('benchmarks') or [x for x in r.get('records', []) if isinstance(x, dict) and x.get('event') == 'benchmark']
    if not bs: continue
    log = r.get('log_tail') or ''
    picks = dict(re.findall(r'\[tune\] (\w+ m=\d+):.*-> (\(.*\))', log))
    key = tuple(round(b['median_ns']) for b in bs)
    if key in seen: continue
    seen.add(key)
    for b in bs:
        c = b['case']
        if c['layer'] != layer or c['m'] != m: continue
        base.append(b['baseline_ns'] / 1e3)
        p = picks.get(f"{layer} m={m}")
        if p: rows[p].append(b['baseline_ns'] / b['median_ns'])
mb = stt.median(base)
print(f"{layer} m={m}: median SGLang {mb:.2f} us over {len(base)} runs")
for p, v in sorted(rows.items(), key=lambda kv: -stt.mean(kv[1])):
    if len(sys.argv) > 3 and not any(s in p for s in sys.argv[3:]) and len(v) < 4: continue
    print(f"  n={len(v):3d} ratio {stt.mean(v):.3f} (med {stt.median(v):.3f}) -> {mb / stt.mean(v):5.2f} us  {p}")
