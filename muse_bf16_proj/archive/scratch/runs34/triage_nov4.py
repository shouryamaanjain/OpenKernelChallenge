# triage of today's runs: python3 scratch/runs34/triage_nov4.py v172_s v175_s ...   (reads scratch/runs31/<name>.json)
import json, sys, re, math, collections
SH = [('router', 128), ('router', 256), ('o', 128), ('o', 32), ('o', 256), ('qkv_gate', 1), ('qkv_gate', 128)]
for name in sys.argv[1:]:
    try: d = json.load(open(f'scratch/runs31/{name}.json'))
    except Exception as e: print(name, 'no result yet', e); continue
    r = d.get('result') or {}
    bs = r.get('benchmarks') or [x for x in r.get('records', []) if isinstance(x, dict) and x.get('event') == 'benchmark']
    log = r.get('log_tail') or ''
    picks = dict(re.findall(r'\[tune\] (\w+ m=\d+):.*-> (\(.*\))', log))
    loads = collections.defaultdict(lambda: [0.0, 0.0])
    for b in bs:
        c = b['case']; L = f"{c.get('workload', '?')}"
        loads[(c['m'])][0] += b['baseline_ns']; loads[c['m']][1] += b['median_ns']
    lr = {m: v[0] / v[1] for m, v in loads.items()}
    print(f"== {name} {d.get('id')} status {d.get('status')} speedup {r.get('speedup')}  prepare {r.get('prepare_s', '?')}")
    if lr: print('   loads ' + ' '.join(f"m{m}:{lr[m]:.3f}" for m in sorted(lr)))
    for (layer, m) in SH:
        b = next((b for b in bs if b['case']['layer'] == layer and b['case']['m'] == m), None)
        t = f"{b['median_ns'] / 1e3:6.2f} (sg {b['baseline_ns'] / 1e3:6.2f})" if b else '   -  '
        print(f"   {layer:8} m={m:3}: judge {t}  pick {picks.get(f'{layer} m={m}', '?')}")
    for line in log.splitlines():
        if re.search(r"\[tune\] (router m=(128|256)|o m=(32|128)):", line): print('   ' + line[:400])
    for line in log.splitlines():
        if '[diag]' in line: print('   ' + line[:300])
