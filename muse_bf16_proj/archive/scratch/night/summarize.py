# summarize an okc result JSON (okc status <job> --json): per-load / per-shape table + tuner picks + probe lines
import json, sys, re, math
d = json.load(open(sys.argv[1]))
res = d.get('result') or d
summ = res.get('summary') or res
print('status', d.get('status'), 'passed', summ.get('passed'), 'speedup', summ.get('speedup'), 'ci', summ.get('speedup_ci'), 'error', str(summ.get('error'))[:200])
bench = res.get('benchmarks') or [r for r in (res.get('records') or []) if r.get('event') == 'benchmark']
loads = {}
for r in bench:
    c = r['case']; b = r['baseline_ns'] / 1e3; o = r['median_ns'] / 1e3
    print(f"{c['load']:10s} {c['layer']:9s} m={c['m']:4d} sglang={b:6.2f} ours={o:6.2f} sp={r['speedup']:.3f}")
    L = loads.setdefault(c['load'], [0, 0]); L[0] += b; L[1] += o
g = 0
for k, (b, o) in loads.items():
    print(f"LOAD {k:10s} sglang {b:7.2f} ours {o:7.2f} sp {b / o:.4f}"); g += math.log(b / o)
if loads: print('geo', math.exp(g / len(loads)))
log = res.get('log_tail') or ''
for line in log.split('\n'):
    if line.startswith('[tune]') and '->' in line: print(line[:700])
for line in log.split('\n'):
    if re.match(r'^(SP|RP|TL|AB|P45|P41S?|SYS)\S*\s', line): print(line[:300])
