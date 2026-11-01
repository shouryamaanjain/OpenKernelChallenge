# Compare one judged run's per-shape times against our per-shape history (median / min over all saved judged runs),
# normalized by each run's SGLang time for the same shape (paired ratio, removes most node-to-node speed differences).
# usage: python3 scratch/runs31/vshist.py scratch/runs31/<run>.json
import json, glob, os, sys, statistics as stt
runf = sys.argv[1]
def bench(f):
    try: d = json.load(open(f))
    except Exception: return None
    r = d.get('result') or {}
    b = [x for x in (r.get('records') or []) if x.get('event') == 'benchmark']
    return (b, r.get('log_tail') or '') if len(b) >= 30 else None
hist = {}
for f in glob.glob('scratch/runs31/*.json') + glob.glob('scratch/runs29/*.json') + glob.glob('scratch/runs30/*.json'):
    if f.endswith('submit.json') or os.path.abspath(f) == os.path.abspath(runf): continue
    v = bench(f)
    if not v: continue
    for x in v[0]:
        c = x['case']; k = (c['load'], c['layer'], c['m'])
        hist.setdefault(k, []).append(x['baseline_ns'] / x['median_ns'])
cur, log = bench(runf)
picks = {}
for line in log.splitlines():
    if line.startswith('[tune] ') and '->' in line:
        head = line[7:].split(':')[0]
        picks[head] = line.split('->')[-1].strip()[:60]
loads = {}
print(f"{'shape':30s} {'ours us':>8s} {'ratio':>6s} {'hist med':>8s} {'hist max':>8s}  delta%  pick")
for x in cur:
    c = x['case']; k = (c['load'], c['layer'], c['m'])
    rr = x['baseline_ns'] / x['median_ns']
    h = hist.get(k, [])
    med = stt.median(h) if h else float('nan'); mx = max(h) if h else float('nan')
    loads.setdefault(c['load'], [0.0, 0.0]); loads[c['load']][0] += x['median_ns'] / 1e3; loads[c['load']][1] += x['baseline_ns'] / 1e3
    flag = ' <-- better' if rr > med * 1.01 else (' <-- worse' if rr < med * 0.99 else '')
    print(f"{c['load']+' '+c['layer']+' m='+str(c['m']):30s} {x['median_ns']/1e3:8.2f} {rr:6.3f} {med:8.3f} {mx:8.3f} {100*(rr/med-1):+6.1f}  {picks.get(c['layer']+' m='+str(c['m']), '')}{flag}")
g = 1.0
for kk, (u, b) in loads.items():
    print(f"LOAD {kk:10s} ours {u:7.2f} sglang {b:7.2f} x{b / u:.4f}"); g *= b / u
print(f"geomean {g ** (1 / len(loads)):.4f}")
