# per shape: the build's incumbent route vs the best judge-evidence routes (n >= NMIN): mean ratio and implied us
import json, re, glob, sys, collections, statistics as stt, ast
NMIN = int(sys.argv[2]) if len(sys.argv) > 2 else 3
files = glob.glob('profiles/*.json') + glob.glob('scratch/runs*/*.json') + glob.glob('scratch/runs34/profiles/*.json')
seen = set(); ev = collections.defaultdict(list); base = collections.defaultdict(list)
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
        c = b['case']; k = (c['layer'], c['m'])
        base[k].append(b['baseline_ns'] / 1e3)
        p = picks.get(f"{c['layer']} m={c['m']}")
        if p: ev[(k, p)].append(b['baseline_ns'] / b['median_ns'])
s = open(sys.argv[1]).read()
i0 = s.index("\nINCUMBENT = "); i1 = s.index("\n", i0 + 1)
inc = ast.literal_eval(s[i0 + len("\nINCUMBENT = "):i1])
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for k in sorted(base):
    sgm = stt.median(base[k])
    pi = repr(inc.get(k))
    vi = ev.get((k, pi), [])
    routes = sorted(((stt.mean(v), len(v), p) for (kk, p), v in ev.items() if kk == k and len(v) >= NMIN), reverse=True)
    best = routes[0] if routes else None
    flag = ''
    if best and vi and best[0] > stt.mean(vi) * 1.005 and best[2] != pi: flag = '  <-- better route (in CANDS: %s)' % (ast.literal_eval(best[2]) in cd.get(k, []))
    print(f"{k[0]:8s} m={k[1]:3d}: inc {sgm / stt.mean(vi) if vi else float('nan'):6.2f} us (n={len(vi)}) | best {sgm / best[0]:6.2f} us (n={best[1]}) {best[2][:60]}{flag}" if best else f"{k}: no evidence")
