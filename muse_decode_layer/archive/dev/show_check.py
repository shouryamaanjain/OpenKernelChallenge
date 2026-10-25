import json, sys
d = json.load(open(sys.argv[1]))
r = d['result']
print(r.get('passed'), r.get('speedup'), r.get('speedup_ci'), d.get('id'))
if not r.get('passed'): print(r.get('log_tail', '')[-1500:])
for x in r['records']:
    if x.get('event') == 'benchmark':
        c = x['case']
        sp = x.get('speedup')
        print(f"{c['load']:10s} {c['layer']:8s} base {x.get('baseline_ns', 0)/1e3:8.1f}  sub {x.get('median_ns', x.get('event_median_ns', 0))/1e3:8.1f}  {sp if sp is None else round(sp, 4)}  {x.get('error') or ''}")
