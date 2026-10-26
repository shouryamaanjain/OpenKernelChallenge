# per (layer, m): every judged run's chosen candidate and its judge time -> best-known route
import json, re, ast, sys, collections
R = '/tmp/claude-1000/-home-ubuntu-okc-work-muse-bf16-proj/ef5f949b-25fd-4acd-af37-1d748425c415/scratchpad/runs/'
runs = sys.argv[1:]
stats = collections.defaultdict(list)
for name in runs:
    d = json.load(open(R + name + '.json'))
    res = d['result']
    tail = res.get('log_tail') or ''
    choice = {}
    for line in tail.splitlines():
        mm = re.match(r'\[tune\] (\w+) m=(\d+): .* -> (.*)$', line)
        if mm:
            choice[(mm.group(1), int(mm.group(2)))] = mm.group(3).strip()
    for r in res['records']:
        if r.get('event') != 'benchmark': continue
        c = r['case']
        layer, m = c['layer'], c['m']
        b = {1: 1, 8: 8, 16: 16, 32: 32, 128: 128, 256: 256}[m]
        stats[(layer, b)].append((r['median_ns'] / 1000, r['baseline_ns'] / 1000, choice.get((layer, b), '?'), name))
for k in sorted(stats):
    rows = sorted(stats[k])
    print(k, " | ".join(f"{t:.2f} ({b:.1f}) {ch} [{nm}]" for t, b, ch, nm in rows))
